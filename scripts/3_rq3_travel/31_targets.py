"""31  Three targets x three inputs: what does a model carry to fields that it never saw?

RQ: a head that learns the difference from the village mean (target "c"): does it put the fields
of a village in a better order than a head that learns tonnes? Is it the target, or the
foundation model? Does it beat every model that sees no picture?

The targets (what a head learns). Each one is made from the train rows only:
    (no letter)  the yield in tonnes per hectare
    z            the z-score inside each data set: (yield - its mean) / its spread
    c            the yield minus the mean of its village-season ("cell"). Only cells with 3 or more
                 train fields train. The inputs of a "c" head are centred in the cells too.
The picture inputs: A1 (10 season numbers), M (monthly bands and indices), GL (the Galileo-tiny vector).
So there are 9 heads: A1 A1z A1c, M Mz Mc, GL GLz GLc. Each head is a Ridge model.

The 14 controls see no picture:
    TR terrain, SO soil, W weather, FL the facts of the pictures (which months have one, the day,
    the cloud, ...) and the "missing" flags, GEO the place of a field inside its village,
    NP all of these in one table (Ridge), NPG the same table with boosted trees,
    TRc SOc Wc FLc NPc NPGc the same on target "c", and ZERO: it says 0 for each field (no order).

Two settings:
    country   hold out one country (KEN MWI ZWE TZA ZMB RWA): train on all fields of the other
              countries (Burundi and Uganda always train); predict all fields of that country
    village   inside one data set: test = the fields of fold k (1..4),
              train = the other folds of that data set minus the 2 km gap

The score is the rank inside villages (cropyield.scores.rank_inside) over the test fields of all folds
(or of the country) together, with a 95 % interval from 2,000 re-draws of villages.

Steps:
    1. inputs:    A1, M, GL (as they are, and centred in the cells), and the 13 tables of the controls
    2. fit:       the 23 models in each setting; then all again with shuffled yields (the leak test)
    3. ranks:     the rank of each model, for each setting and data set
    4. families:  8 paired rank differences (GLc - GL is the main test), Holm over the 9 data sets
    5. controls:  GLc against each of the 14 controls
    6. boxes:     the rank inside 2 km boxes in place of villages (a side check, point values only)
    7. leak test: with shuffled yields, is a score farther from 0 than chance allows?

Robustness run (country setting only): CROPYIELD_COUNTRY_INNER=country chooses each Ridge penalty
abroad by holding out one training country at a time (splits.country_inner_folds) instead of
village folds. It writes to results/31_targets/country_inner/ and leaves the main run untouched.
Both runs write alphas.csv: the penalty chosen for each setting, fold and Ridge model.

Writes results/31_targets/: predictions.parquet, ranks.csv, families.csv, controls.csv, boxes.csv,
shuffle_flags.csv, alphas.csv  (pieces 32, 33, 34, 35, 36 and 41 read predictions.parquet)
Run from the repository folder:   python scripts/3_rq3_travel/31_targets.py      (about 45 minutes)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from cropyield import data, extra, features, models, scores, splits

INNER = os.environ.get("CROPYIELD_COUNTRY_INNER", "village")   # "village" (main run) or "country" (robustness)
assert INNER in ("village", "country"), INNER
OUT = Path("results/31_targets") / ("country_inner" if INNER == "country" else "")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # Burundi and Uganda only train
PICTURES = ["A1", "M", "GL"]
TARGETS = ["", "z", "c"]
HEADS = [name + kind for name in PICTURES for kind in TARGETS]
CONTROLS = ["TR", "SO", "W", "FL", "GEO", "NP", "NPG", "TRc", "SOc", "Wc", "FLc", "NPc", "NPGc", "ZERO"]
TREES = ["NPG", "NPGc"]                                     # the controls with boosted trees; the others are Ridge
PAIRS = [("GLc", "GL"),                                     # the main test
         ("Mc", "M"), ("A1c", "A1"),                        # is it the target?
         ("GLc", "Mc"), ("GLc", "A1c"),                     # is it the foundation model?
         ("GLz", "GL"), ("Mz", "M"), ("A1z", "A1")]         # does a z-score help?
BOX_ARMS = ["GL", "GLc", "Mc", "A1c"]
SEASON_MONTHS = list(range(1, 10))                          # the longest season has 9 months
FACTS = ["day", "cloud", "baseline", "collection"]


# ---------------------------------------------------------------- 1. inputs

def centre_in_cells(X, cell):
    """Each column minus its mean in the cell (over the values that are there). An empty value stays
    empty. Rounded to 9 decimals, so a column that is constant in a cell gives exactly 0.
    (The sums are plain sums in row order. A pandas group mean adds in another way: then a last
    digit can move, and after the rounding a value can be 1e-9 off.)"""
    code, names = pd.factorize(cell)
    there = np.isfinite(X)
    total, count = np.zeros((len(names), X.shape[1])), np.zeros((len(names), X.shape[1]))
    np.add.at(total, code, np.where(there, X, 0.0))       # the sum of each cell and column
    np.add.at(count, code, there)                          # how many values each cell and column has
    with np.errstate(invalid="ignore"):                    # a column with no value in a cell: 0 / 0 = empty
        return np.round(X - (total / count)[code], 9)


def picture_inputs(df):
    """A1, M and GL, one row per field of df: as they are, and centred in the cells (for the "c" heads)."""
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)
    ids = df.field_season_id
    inputs = {"A1": A1.reindex(ids).to_numpy(), "M": M.reindex(ids).to_numpy(), "GL": data.load_vectors("GL", ids)}
    centred = {name: centre_in_cells(X, df.cell.to_numpy()) for name, X in inputs.items()}
    return inputs, centred


def clear_months(ids):
    """(n, 9 months): 1 when the data file has a clear picture of that season month, else 0."""
    pictures = data.load_data_file_pictures("this_season")
    pictures = pictures[pictures.field_season_id.isin(set(ids))]
    pictures["seen"] = np.isfinite(pictures[features.BANDS].to_numpy(dtype=float)).any(axis=1).astype(float)
    seen = pictures.pivot(index="field_season_id", columns="season_month", values="seen")
    return seen.reindex(index=ids, columns=SEASON_MONTHS).fillna(0.0).to_numpy()


def picture_facts(ids):
    """(n, 9 months x 4): the day, the scene cloud, the processing baseline and the collection
    (a number, in name order) of the clear picture of each season month. Facts, no pixel."""
    clear = data.query("""
        select field_season_id, season_month, sensing_time_utc, scene_cloud, processing_baseline, collection
        from monthly_clearest where which_year = 'this_season' and status = 'clear'""")
    clear = clear[clear.field_season_id.isin(set(ids))]
    collections = sorted(clear.collection.dropna().astype(str).unique())
    clear["day"] = pd.to_datetime(clear.sensing_time_utc).dt.day.astype(float)
    clear["cloud"] = clear.scene_cloud.astype(float)
    clear["baseline"] = pd.to_numeric(clear.processing_baseline.astype("string").str.lstrip("Nn"),  # "N0509" -> 509
                                      errors="coerce").astype(float)
    clear["collection"] = clear.collection.map({name: i for i, name in enumerate(collections)}).astype(float)
    wide = clear.pivot(index="field_season_id", columns="season_month", values=FACTS)
    month_after_month = pd.MultiIndex.from_tuples([(fact, month) for month in SEASON_MONTHS for fact in FACTS])
    return wide.reindex(index=ids, columns=month_after_month).to_numpy(dtype=float)


def cell_geometry(df):
    """(n, 8): where a field lies inside its village-season, and nothing about where the village lies:
    east and north from the centre of the cell (km), their sizes, the distance to the centre and to
    the nearest other field, and the number of other fields within 250 m and within 1 km."""
    out = np.full((len(df), 8), np.nan)
    latitude, longitude = df.latitude.to_numpy(dtype=float), df.longitude.to_numpy(dtype=float)
    for cell, members in df.groupby("cell").indices.items():
        lat, lon = latitude[members], longitude[members]
        xy = np.column_stack([lon * 111.32 * np.cos(np.radians(lat.mean())), lat * 110.574])    # km
        xy = np.round(xy - xy.mean(axis=0), 6)
        tree = cKDTree(xy)
        nearest = tree.query(xy, k=2)[0][:, 1] if len(members) > 1 else np.full(1, np.nan)
        within = [tree.query_ball_point(xy, r=km, return_length=True) - 1.0 for km in (0.25, 1.0)]
        out[members] = np.column_stack([xy, np.abs(xy), np.hypot(xy[:, 0], xy[:, 1]), nearest, *within])
    return out


def control_tables(df):
    """The inputs of the 13 controls that are fitted, one row per field of df (ZERO needs none)."""
    ids = df.field_season_id
    terrain, soil = extra.load_terrain(ids), extra.load_soil(ids)              # (n, 3), (n, 14)
    weather = extra.load_weather(ids).reshape(len(df), -1)                     # (n, 9 months x 3)
    months = clear_months(ids)
    flags = np.column_stack([months, months.sum(axis=1), np.isnan(terrain), np.isnan(soil), np.isnan(weather),
                             picture_facts(ids)])                              # (n, 90)
    geo = cell_geometry(df)
    everything = np.column_stack([terrain, soil, weather, flags, geo])        # (n, 142)
    tables = {"NP": everything, "NPG": everything, "TR": extra.with_flags(terrain), "SO": extra.with_flags(soil),
              "W": extra.with_flags(weather), "FL": flags, "GEO": geo}
    for name in ["NP", "TR", "SO", "W", "FL"]:
        tables[name + "c"] = centre_in_cells(tables[name], df.cell.to_numpy())
    tables["NPGc"] = tables["NPc"]
    return tables


# ---------------------------------------------------------------- 2. fit

def make_targets(df, y, train):
    """The three targets of one fit, from the yields of the train rows only.
    Gives {kind: (the rows that train, the target of each row)}; the target is empty outside these rows."""
    tonnes = np.full(len(y), np.nan)
    tonnes[train] = y[train]
    z = np.full(len(y), np.nan)
    data_set = df.data_set.to_numpy()
    for name in np.unique(data_set[train]):                    # each data set on its own scale
        rows = train[data_set[train] == name]
        z[rows] = (y[rows] - y[rows].mean()) / (y[rows].std() or 1.0)
    cell = df.cell.to_numpy()
    large = train[scores.cell_size(cell[train]) >= scores.MIN_CELL]    # cells with 3 or more train fields
    centred = np.full(len(y), np.nan)
    centred[large] = scores.centred(y[large], cell[large])
    return {"": (train, tonnes), "z": (train, z), "c": (large, centred)}


def fit_all(df, y, inputs, centred, controls, train, test, inner_rule=splits.inner_folds, log=None):
    """Fit the 9 heads and the 14 controls on the rows `train`; predict the rows `test`. Gives {arm: p}."""
    targets = make_targets(df, y, train)
    preds = {}
    for name in PICTURES:
        for kind in TARGETS:
            rows, target = targets[kind]
            X = centred[name] if kind == "c" else inputs[name]
            preds[name + kind], alpha = models.ridge(X, target, rows, test, inner_rule(df, rows), return_alpha=True)
            if log is not None:
                log.append({"arm": name + kind, "alpha": alpha})
    for name, X in controls.items():
        rows, target = targets["c" if name.endswith("c") else ""]
        if name in TREES:
            preds[name] = models.trees(X[rows], target[rows], X[test])
        else:
            preds[name], alpha = models.ridge(X, target, rows, test, inner_rule(df, rows), return_alpha=True)
            if log is not None:
                log.append({"arm": name, "alpha": alpha})
    preds["ZERO"] = np.zeros(len(test))
    return preds


def long_table(df, y, test, preds, setting, fold):
    """One row per test field and model."""
    fields = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].reset_index(drop=True)
    return pd.concat([fields.assign(setting=setting, fold=str(fold), arm=arm, y=y[test], p=p)
                      for arm, p in preds.items()], ignore_index=True)


def country_setting(df, y, inputs, centred, controls, countries, log=None):
    """Hold out one country at a time: train on all fields of the other countries.
    With INNER = "country" the penalty is chosen by holding out one training country at a time."""
    tables = []
    if INNER == "country":
        inner_rule = lambda frame, rows: splits.country_inner_folds(frame, rows, countries=HELD)
    else:
        inner_rule = splits.inner_folds
    for country in countries:
        train, test = splits.country_split(df, country)
        found = []
        preds = fit_all(df, y, inputs, centred, controls, train, test, inner_rule, found)
        if log is not None:
            log += [{"setting": "country", "fold": country, **line} for line in found]
        print(f"  {country} held out: {len(train):,} train, {len(test):,} test")
        tables.append(long_table(df, y, test, preds, "country", country))
    return tables


def village_setting(df, y, inputs, centred, controls, data_sets, log=None):
    """Inside one data set: test = village fold k; train = the other folds of that data set minus the 2 km gap."""
    tables = []
    for data_set in data_sets:
        here = (df.data_set == data_set).to_numpy()
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            train, test = train[here[train]], test[here[test]]          # the fields of this data set only
            found = []
            preds = fit_all(df, y, inputs, centred, controls, train, test, log=found)
            if log is not None:
                log += [{"setting": "village", "data_set": data_set, "fold": k, **line} for line in found]
            tables.append(long_table(df, y, test, preds, "village", k))
        print(f"  {data_set}: village folds 1-4 done")
    return tables


def shuffled(df, y):
    """The leak test: the yields dealt at random to the fields of the same data set
    (data set number i, in name order, gets the random seed [SEED, 1, i])."""
    out = y.copy()
    for i, name in enumerate(sorted(df.data_set.unique())):
        rows = np.flatnonzero(df.data_set == name)
        out[rows] = np.random.default_rng([models.SEED, 1, i]).permutation(y[rows])
    return out


# ---------------------------------------------------------------- 3-7. scores

def families(new):
    """The 8 paired rank differences in each setting. p_holm = Holm over the 9 data sets of one pair."""
    return pd.concat([scores.paired_rank(part, PAIRS, family=len(data.SCORED)).assign(setting=setting)
                      for setting, part in new.groupby("setting", sort=False)], ignore_index=True)


def against_controls(new):
    """GLc against each of the 14 controls. GLc beats every control when each difference is above 0
    and the largest p is below 0.05. p_holm = Holm of that largest p over the 9 data sets."""
    lines = []
    for setting, part in new.groupby("setting", sort=False):
        pairs = scores.paired_rank(part, [("GLc", control) for control in CONTROLS])
        for data_set, rows in pairs.groupby("data_set", sort=False):
            strongest = rows.loc[rows.rank_b.idxmax()]                 # the control with the best rank
            lines.append({"setting": setting, "data_set": data_set, "rank_GLc": rows.rank_a.iloc[0],
                          "strongest_control": strongest.b, "its_rank": strongest.rank_b,
                          "difference_to_it": strongest.difference, "largest_p": rows.p.max(),
                          "beats_every_control": (rows.difference > 0).all() and rows.p.max() < 0.05})
    table = pd.DataFrame(lines)
    table["p_holm"] = table.groupby("setting").largest_p.transform(lambda p: scores.holm(p, len(data.SCORED)))
    return table


def box_labels(df, km=2.0):
    """A box of 2 km x 2 km (per data set, year and season) for each field: it takes the place of the village-season."""
    labels = pd.Series(index=df.field_season_id.to_numpy(), dtype=object)
    for data_set, part in df.groupby("data_set"):
        east = part.longitude * 111.32 * np.cos(np.radians(part.latitude.mean()))
        north = part.latitude * 110.574
        labels.loc[part.field_season_id.to_numpy()] = (
            data_set + "|" + np.floor(east / km).astype(int).astype(str) + "|" + np.floor(north / km).astype(int)
            .astype(str) + "|" + part.season_year.astype(str) + "|" + part.season).to_numpy()
    return labels


def boxes(new, df):
    """Side check: the rank inside 2 km boxes in place of villages (point values only)."""
    label = box_labels(df)
    lines = []
    for (setting, data_set, arm), part in new[new.arm.isin(BOX_ARMS)].groupby(["setting", "data_set", "arm"],
                                                                               sort=False):
        part = part.sort_values("field_season_id")
        box = label.loc[part.field_season_id].to_numpy()
        lines.append({"setting": setting, "data_set": data_set, "arm": arm,
                      "rank_inside_boxes": scores.rank_inside(part.y.to_numpy(), part.p.to_numpy(), box),
                      "fields_in_boxes_of_3": int((scores.cell_size(box) >= scores.MIN_CELL).sum())})
    return pd.DataFrame(lines)


def shuffle_flags(shuffled_pred):
    """The leak test. With shuffled yields no model can have skill (20 re-draws are enough here).
    A flag: |rank inside| above 4 * sqrt(1.5 / fields in cells of 3+), or a head on tonnes with R2 above 16 / fields."""
    table = scores.rank_table(shuffled_pred, by=("setting", "data_set", "arm"), draws=20)
    table["rank_limit"] = 4.0 * np.sqrt(1.5 / table.n_in_large_cells.clip(lower=1))
    tonnes = table.arm.isin(PICTURES)
    table["flag"] = (table.rank_inside.abs() > table.rank_limit) | (tonnes & (table.r2 > 16.0 / table.n_fields))
    return table


if __name__ == "__main__":
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 else data.SCORED
    fields = data.load_fields()                       # all open fields: the country setting trains on all of them
    in_use = set(fields.country_iso3[fields.data_set.isin(data_sets)])
    countries = [country for country in HELD if country in in_use]

    tables, alphas = [], []
    with threadpool_limits(4):
        inputs, centred = picture_inputs(fields)
        controls = control_tables(fields)
        for run in ["new", "shuffled"]:
            y = fields.yield_t_ha.to_numpy()
            if run == "shuffled":
                y = shuffled(fields, y)
            print(run)
            log = alphas if run == "new" else None
            found = (country_setting(fields, y, inputs, centred, controls, countries, log)
                     + village_setting(fields, y, inputs, centred, controls, data_sets, log))
            tables += [table.assign(run=run) for table in found]
    pred = pd.concat(tables, ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    pd.DataFrame(alphas).to_csv(OUT / "alphas.csv", index=False)
    new = pred[pred.run == "new"]
    ranks = scores.rank_table(new, by=("setting", "data_set", "arm"))
    ranks.to_csv(OUT / "ranks.csv", index=False)
    pairs = families(new)
    pairs.to_csv(OUT / "families.csv", index=False)
    against_controls(new).to_csv(OUT / "controls.csv", index=False)
    boxes(new, fields).to_csv(OUT / "boxes.csv", index=False)
    flags = shuffle_flags(pred[pred.run == "shuffled"])
    flags.to_csv(OUT / "shuffle_flags.csv", index=False)

    main = pairs[(pairs.setting == "country") & (pairs.a == "GLc") & (pairs.b == "GL")]
    print(f"main test, held-out country: GLc above GL in {int((main.difference > 0).sum())} of {len(main)} "
          f"data sets, after Holm in {int(((main.difference > 0) & (main.p_holm < 0.05)).sum())}")
    print(f"leak test: {int(flags.flag.sum())} of {len(flags)} scores beyond chance")
    print(ranks[ranks.setting == "country"].pivot(index="data_set", columns="arm", values="rank_inside")[HEADS].round(3))
