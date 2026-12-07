"""31  Three targets x eight inputs, and their stack: what does a model carry to fields that it never saw?

RQ3: a model that learns the difference from the village mean (target "c"): does it put the fields
of a village in a better order than a model that learns tonnes? The unit is the STACK of the eight
linear heads (the same kind of model as RQ2). The math (Appendix G) holds for any one linear head, so
each of the eight heads is a test of it on its own; Galileo-tiny (GL) is the example in the paper.

The targets (what a head learns). Each one is made from the train rows only:
    (no letter)  the yield in tonnes per hectare, NOTE: They are very different across the datasets.
    z            the z-score inside each data set: (yield - its mean) / its spread
    c            the yield minus the mean of its village-season ("cell"). Only cells with 3 or more
                 outer train fields train. The inputs of a "c" head are centred in the cells too.
The 8 picture inputs: A1 (10 season numbers), M (monthly bands and indices), and the stored vectors of
six foundation models: P (Presto), GL (Galileo-tiny), GB (Galileo-base), OE (OlmoEarth), AE (AlphaEarth),
TS (Tessera). So there are 24 heads (A1 A1z A1c ... TS TSz TSc). Each head is a Ridge model.
NOTE: We try everything with everything in order to compare if different embeddings lead to different results.

The stacks S, Sz, Sc: one per target, over the 8 heads of that target. The same code as the stacks of RQ1
and RQ2 (cropyield.ladder.single_models and add_stacks): weights 0 or more plus a constant (non-negative
least squares), learned on predictions of the train rows by fits that did not see them (the inner folds
of the train rows, cropyield.splits.inner_folds). Each fit makes its own target from the yields in
its training rows (target_values). Eligibility for "c" is fixed at the outer split. An inner gap
can leave fewer than 3 fields from an eligible cell. We centre their yields on the remaining fields.
The stack regresses the outer training target on the out-of-fold predictions. No test yield.

For a sensitivity run, set CROPYIELD_COUNTRY_INNER=country. Abroad, the Ridge penalties in all
fits are then tuned by holding out each of the other five scored countries once, with a 2 km
border gap. Burundi and Uganda are training sources in those penalty folds. The folds that
generate predictions for the stack weights stay spatial and cover all source countries.
The local setting is unchanged. This run writes to results/31_targets/country_inner/.

The 14 controls see no picture (Appendix G.2 tests the centred stack against them; they are not heads of RQ3):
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
    1. inputs:    the 8 inputs (as they are, and centred in the cells), and the 13 tables of the controls
    2. fit:       the 24 heads, the 3 stacks and the 14 controls in each setting; then all again with
                  shuffled yields (the leak test). One job = one held-out country or the 4 folds of one data set.
    3. ranks:     the rank of each model, for each setting and data set
    4. families:  paired rank differences (Sc - S is the main test), Holm over the 9 data sets
    5. controls:  Sc (and GLc) against each of the 14 controls
    6. boxes:     the rank inside 2 km boxes in place of villages (a side check, point values only)
    7. leak test: with shuffled yields, is a score farther from 0 than chance allows?

Writes results/31_targets/: predictions.parquet, weights.csv, ranks.csv, families.csv, controls.csv, boxes.csv,
shuffle_flags.csv, alphas.csv  (pieces 32, 33 and 41 read predictions.parquet)
Run from the repository folder:   python scripts/3_rq3_travel/31_targets.py      (about 1 hour, 4 processes)
"""
import argparse
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from cropyield import data, extra, features, ladder, models, scores, splits

INNER = os.environ.get("CROPYIELD_COUNTRY_INNER", "village")   # "village" (main run) or "country" (robustness)
if INNER not in ("village", "country"):
    raise ValueError("CROPYIELD_COUNTRY_INNER must be 'village' or 'country'")
OUT = Path("results/31_targets") / ("country_inner" if INNER == "country" else "")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # Burundi and Uganda only train
PICTURES = ["A1", "M", "P", "GL", "GB", "OE", "AE", "TS"]   # the 8 inputs, in the order of the paper
VECTORS = ["P", "GL", "GB", "OE", "AE", "TS"]               # the stored foundation-model vectors
TARGETS = ["", "z", "c"]
HEADS = [name + kind for name in PICTURES for kind in TARGETS]
STACKS = {"S" + kind: [name + kind for name in PICTURES] for kind in TARGETS}   # S, Sz, Sc and their 8 heads
CONTROLS_OF = {"": ["TR", "SO", "W", "FL", "GEO", "NP", "NPG"], "z": [], "c": ["TRc", "SOc", "Wc", "FLc", "NPc", "NPGc"]}
CONTROLS = CONTROLS_OF[""] + CONTROLS_OF["c"] + ["ZERO"]
TREES = ["NPG", "NPGc"]                                     # the controls with boosted trees; the others are Ridge
PAIRS = ([("Sc", "S"), ("Sz", "S")]                         # the main test: does the stack gain from the target?
         + [(name + "c", name) for name in PICTURES]        # the same for each head on its own (the math)
         + [(name + "z", name) for name in PICTURES])       # does a z-score help?
BOX_ARMS = ["S", "Sc", "GL", "GLc"]
SEASON_MONTHS = list(range(1, 10))                          # the longest season has 9 months
FACTS = ["day", "cloud", "baseline", "collection"]
WORKERS = 4                                                 # processes; each uses 4 threads, as the one process before
STATE = {}                                                  # what each process loads once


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
    """The 8 inputs, one row per field of df: as they are, and centred in the cells (for the "c" heads).
    A field with no vector gets an empty row; at fit time it gets the training median (models.prepare)."""
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)
    ids = df.field_season_id
    inputs = {"A1": A1.reindex(ids).to_numpy(), "M": M.reindex(ids).to_numpy()} # normal metric tons
    for name in VECTORS:
        inputs[name] = data.load_vectors(name, ids)
    centred = {name: centre_in_cells(X, df.cell.to_numpy()) for name, X in inputs.items()} # centred values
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

def target_values(df, y, kind, rows, reference=None):
    """Build a target for just these rows. If reference is given, rows form a validation batch.
    For z, use the fitting survey's moments when available. A survey held out in its entirety
    supplies its own moments only for scoring. For c, centre each cell within its own batch."""
    if kind == "":
        return y[rows]
    if kind == "c":
        return scores.centred(y[rows], df.cell.to_numpy()[rows])
    data_set = df.data_set.to_numpy()
    reference = rows if reference is None else reference
    z = np.empty(len(rows))
    for name in np.unique(data_set[rows]):                    # each data set on its own scale
        here = data_set[rows] == name
        base = reference[data_set[reference] == name]
        if not len(base):                                    # held-out source survey, used only in validation loss
            base = rows[here]
        z[here] = (y[rows[here]] - y[base].mean()) / (y[base].std() or 1.0)
    return z


def make_targets(df, y, train):
    """The three targets of one fit, from the yields of the train rows only. -> Ground truth or the real labels here
    Gives {kind: (the rows that train, the target of each row)}; the target is empty outside these rows."""
    tonnes = np.full(len(y), np.nan)
    tonnes[train] = y[train]
    z = np.full(len(y), np.nan)
    z[train] = target_values(df, y, "z", train)
    cell = df.cell.to_numpy()
    large = train[scores.cell_size(cell[train]) >= scores.MIN_CELL]    # cells with 3 or more train fields
    centred = np.full(len(y), np.nan)
    centred[large] = scores.centred(y[large], cell[large])
    return {"": (train, tonnes), "z": (train, z), "c": (large, centred)}


def fit_all(df, y, inputs, centred, controls, train, test, inner_rule=splits.inner_folds, log=None):
    """Fit on the rows `train`, predict the rows `test`. For each target: its 8 heads, its controls and its
    stack, with the same code as RQ1 and RQ2 (cropyield.ladder). Gives ({arm: p}, {stack: {input: weight}})."""
    preds, weights = {}, {}
    for kind, (rows, target) in make_targets(df, y, train).items():
        heads = {name + kind: (centred if kind == "c" else inputs)[name] for name in PICTURES}
        mine = [name for name in CONTROLS_OF[kind] if name in controls]
        ridge_inputs = heads | {name: controls[name] for name in mine if name not in TREES}
        tree_inputs = {name: controls[name] for name in mine if name in TREES}
        target_rule = partial(target_values, df, y, kind)    # reconstruct after each inner split and its gap
        # NOTE: We reuse the functions for RQ2!!!
        found = ladder.single_models(df, target, ridge_inputs, tree_inputs, rows, test, inner_rule,
                                     target_rule=target_rule, log=log, place=False)
        # NOTE: Here the same. The weight folds remain spatial, even with country penalty folds.
        found, w = ladder.add_stacks(df, target, heads, {}, rows, found, {"S" + kind: list(heads)},
                                     penalty_rule=inner_rule, target_rule=target_rule, place=False)
        assert "S" + kind in found                            # every train row had a prediction that did not see it
        preds |= {arm: found[arm] for arm in [*heads, *mine, "S" + kind]}    # not the place models of RQ2
        weights["S" + kind] = dict(zip(PICTURES, w["S" + kind].values()))
    preds["ZERO"] = np.zeros(len(test))
    return preds, weights


def long_table(df, y, test, preds, setting, fold):
    """One row per test field and model."""
    fields = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].reset_index(drop=True)
    return pd.concat([fields.assign(setting=setting, fold=str(fold), arm=arm, y=y[test], p=p)
                      for arm, p in preds.items()], ignore_index=True)


def weight_table(weights, setting, fold):
    """One row per stack and input: its weight in this fit."""
    return pd.DataFrame([{"setting": setting, "fold": str(fold), "stack": stack, "input": name, "weight": w}
                         for stack, members in weights.items() for name, w in members.items()])


def country_penalty_folds(df, rows):
    return splits.country_inner_folds(df, rows, countries=HELD)


def country_setting(df, y, inputs, centred, controls, countries, log=None):
    """Hold out one country at a time: train on all fields of the other countries.
    With INNER = "country" the penalty is chosen by holding out one scored training country at a time."""
    tables, weights = [], []
    inner_rule = country_penalty_folds if INNER == "country" else splits.inner_folds
    for country in countries:
        train, test = splits.country_split(df, country) # NOTE: Burundi and Uganda are used as well for training.
        found = []
        preds, w = fit_all(df, y, inputs, centred, controls, train, test, inner_rule, found)
        if log is not None:
            log += [{"setting": "country", "data_set": "", "fold": country, **line} for line in found]
        tables.append(long_table(df, y, test, preds, "country", country))
        weights.append(weight_table(w, "country", country).assign(data_set=""))
    return tables, weights


def village_setting(df, y, inputs, centred, controls, data_sets, log=None):
    """Inside one data set: test = village fold k; train = the other folds of that data set minus the 2 km gap."""
    tables, weights = [], []
    for data_set in data_sets:
        here = (df.data_set == data_set).to_numpy()
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            train, test = train[here[train]], test[here[test]]          # the fields of this data set only
            found = []
            preds, w = fit_all(df, y, inputs, centred, controls, train, test, log=found)
            if log is not None:
                log += [{"setting": "village", "data_set": data_set, "fold": str(k), **line} for line in found]
            tables.append(long_table(df, y, test, preds, "village", k))
            weights.append(weight_table(w, "village", k).assign(data_set=data_set))
    return tables, weights


def shuffled(df, y): # as a placebo test
    """The leak test: the yields dealt at random to the fields of the same data set
    (data set number i, in name order, gets the random seed [SEED, 1, i])."""
    out = y.copy()
    for i, name in enumerate(sorted(df.data_set.unique())):
        rows = np.flatnonzero(df.data_set == name)
        out[rows] = np.random.default_rng([models.SEED, 1, i]).permutation(y[rows])
    return out


def start_worker():
    """Each process loads the fields, the 8 inputs and the control tables once, and uses 4 threads."""
    STATE["limit"] = threadpool_limits(4) # parallelization for faster execution
    fields = data.load_fields()          # all open fields: the country setting trains on all of them only fold 1-4 (NOTE: Fold 0 is hold out)
    inputs, centred = picture_inputs(fields) # First output: normal metric tons, Second output: Values just centered
    STATE.update(fields=fields, inputs=inputs, centred=centred, controls=control_tables(fields)) # control variables


def run_job(run, setting, unit):
    """One job: one held-out country, or the 4 village folds of one data set; true or shuffled yields."""
    started = time.time()
    fields = STATE["fields"]
    y = fields.yield_t_ha.to_numpy()
    if run == "shuffled":                # placebo test
        y = shuffled(fields, y) # mix yields randomly
    fit = country_setting if setting == "country" else village_setting
    log = []
    tables, weights = fit(fields, y, STATE["inputs"], STATE["centred"], STATE["controls"], [unit], log)
    return ([t.assign(run=run) for t in tables], [w.assign(run=run) for w in weights], log, run, setting, unit,
            time.time() - started)


def fit_everything(countries, data_sets, walkthrough=False):
    """Every job in WORKERS processes, the largest first. Gives predictions, stack weights and chosen penalties."""
    jobs = [(run, "country", country) for run in ["new", "shuffled"] for country in countries]
    jobs += [(run, "village", data_set) for run in ["new", "shuffled"]
             for data_set in sorted(data_sets, key=lambda name: name != "kenya_oaf")]
    if walkthrough:
        with threadpool_limits(1):
            start_worker()
            try:
                return collect(run_job(*job) for job in jobs)
            finally:
                STATE.clear()
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=start_worker) as pool:
        futures = [pool.submit(run_job, *job) for job in jobs] # concurrency not needed but lets experiment faster
        return collect(future.result() for future in as_completed(futures))


def collect(results):
    tables, weights, alphas = [], [], []
    for found, w, log, run, setting, unit, seconds in results:
        tables += found
        weights += w
        if run == "new":
            alphas += log
        print(f"  {run} {setting} {unit}: {seconds / 60:.1f} min", flush=True)
    return pd.concat(tables, ignore_index=True), pd.concat(weights, ignore_index=True), pd.DataFrame(alphas)


# ---------------------------------------------------------------- 3-7. scores

def families(new):
    """The paired rank differences of PAIRS in each setting. p_holm = Holm over the 9 data sets of one pair."""
    return pd.concat([scores.paired_rank(part, PAIRS, family=len(data.SCORED)).assign(setting=setting)
                      for setting, part in new.groupby("setting", sort=False)], ignore_index=True)


def against_controls(new, head):
    """`head` against each of the 14 controls. It beats every control when each difference is above 0
    and the largest p is below 0.05. p_holm = Holm of that largest p over the 9 data sets."""
    lines = []
    for setting, part in new.groupby("setting", sort=False):
        pairs = scores.paired_rank(part, [(head, control) for control in CONTROLS])
        for data_set, rows in pairs.groupby("data_set", sort=False):
            strongest = rows.loc[rows.rank_b.idxmax()]                 # the control with the best rank
            lines.append({"head": head, "setting": setting, "data_set": data_set, "rank_head": rows.rank_a.iloc[0],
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
    A flag: |rank inside| above 4 * sqrt(1.5 / fields in cells of 3+), or a model on tonnes with R2 above 16 / fields."""
    table = scores.rank_table(shuffled_pred, by=("setting", "data_set", "arm"), draws=20)
    table["rank_limit"] = 4.0 * np.sqrt(1.5 / table.n_in_large_cells.clip(lower=1))
    tonnes = table.arm.isin(PICTURES + ["S"])
    table["flag"] = (table.rank_inside.abs() > table.rank_limit) | (tonnes & (table.r2 > 16.0 / table.n_fields))
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit the RQ3 heads and stacks.", allow_abbrev=False)
    parser.add_argument("surveys", nargs="?", help="comma-separated scored surveys (default: all)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect-start", action="store_true", help="show the selected surveys and exit")
    mode.add_argument("--walkthrough", action="store_true", help="run in one process and write a fresh temp folder")
    args = parser.parse_args(argv)
    data_sets = args.surveys.split(",") if args.surveys else data.SCORED # access all the datasets besides  Burundi & Uganda for scoring
    if set(data_sets) - set(data.SCORED) or len(set(data_sets)) != len(data_sets):
        parser.error("use distinct scored survey names")
    if args.inspect_start:
        print(f"data_sets ({len(data_sets)} surveys) = {data_sets}")
        return
    out = OUT
    if args.walkthrough:
        out = Path(tempfile.mkdtemp(prefix="cropyield-rq3-"))
        print(f"Walkthrough outputs: {out}")
    print(data_sets)
    fields = data.load_fields()
    in_use = set(fields.country_iso3[fields.data_set.isin(data_sets)])
    countries = [country for country in HELD if country in in_use] # countries in use

    pred, weights, alphas = fit_everything(countries, data_sets, args.walkthrough)
    write_results(out, fields, pred, weights, alphas)


def write_results(out, fields, pred, weights, alphas):
    out.mkdir(parents=True, exist_ok=True) # output dir
    pred.to_parquet(out / "predictions.parquet", index=False) # parquet
    weights.to_csv(out / "weights.csv", index=False)
    alphas.to_csv(out / "alphas.csv", index=False)
    new = pred[pred.run == "new"] # we keep only the unshuffled one
    ranks = scores.rank_table(new, by=("setting", "data_set", "arm"))
    ranks.to_csv(out / "ranks.csv", index=False)
    pairs = families(new)
    pairs.to_csv(out / "families.csv", index=False)
    pd.concat([against_controls(new, head) for head in ["Sc", "GLc"]]).to_csv(out / "controls.csv", index=False)
    boxes(new, fields).to_csv(out / "boxes.csv", index=False)
    flags = shuffle_flags(pred[pred.run == "shuffled"]) # placebo test
    flags.to_csv(out / "shuffle_flags.csv", index=False)

    main = pairs[(pairs.setting == "country") & (pairs.a == "Sc") & (pairs.b == "S")]
    print(f"main test, held-out country: Sc above S in {int((main.difference > 0).sum())} of {len(main)} "
          f"data sets, after Holm in {int(((main.difference > 0) & (main.p_holm < 0.05)).sum())}")
    print(f"leak test: {int(flags.flag.sum())} of {len(flags)} scores beyond chance")
    print(ranks[ranks.setting == "country"].pivot(index="data_set", columns="arm", values="rank_inside")
          [list(STACKS) + ["GL", "GLz", "GLc"]].round(3))


if __name__ == "__main__":
    raise SystemExit(main())
