"""21  Why is the skill inside villages small? Two tests for RQ2.

A. THE WRONG YEAR. Does a model need THIS season's pictures? Or do the pictures of the same months
   one year earlier rank the fields of a village just as well? Skill from the year before may
   reflect persistent traits such as soil, slope or management. The difference measures the
   gain in rank from season-aligned imagery.

   The pictures: the data file's clearest pass of each season month (12 bands), this season and one
   year earlier. The team pictures in pieces 11-14 contain ten bands for each calendar month
   of the harvest year only. The two versions of M therefore use different input tables.

   For each data set:
     1. fields: a field takes part when one season month is clear in both years.
        Kenya 2016 and Rwanda 2016 are left out. Each field has at most one matched month in 2015.
     2. X_true and X_wrong: 12 bands + 5 indices of each month that is used. A value stays only
        where both years have it, so the two tables have the same empty places.
   For each test fold k = 1, 2, 3, 4:
     3. split: test = the fields of fold k; train = the other development folds, at least 2 km apart
     4. fit M (Ridge) and G (boosted trees) on the train rows, once on X_true and once on X_wrong;
        predict the test rows
     5. shuffle: the true predictions dealt at random inside each village-season of the test rows,
        20 times. The mean rank of these 20 shuffles gives the zero line.
   Score: the rank inside villages, on the test rows of the 4 folds together, with 95 % intervals
   from 2000 re-draws of villages. Pairs on the same re-draws:
        true - wrong      does the model need this season's pictures?
        wrong - shuffle   do last season's pictures say anything?
        true - shuffle
   The same run with shuffled yields is the leak test: then every rank must be near 0.

B. TWO CUTS OF ONE FIELD. Zimbabwe 2024 and Malawi 2023 measured fields twice (two crop cuts).
   r = the correlation of the two cuts. reliability = the share of the spread of the label that a
   second measurement would give again: 2r / (1 + r) when the label is the mean of both cuts
   (Zimbabwe 2024), r when the label is the first cut alone (Malawi 2023).
   Under independent measurement errors with equal variance, reliability estimates a ceiling on R2.
   The share R2 / reliability measures how much of it S1+ (piece 11) and S6+ (piece 12) explain.
   "all" = all fields; "inside" = village-seasons of 3 or more fields, with their means taken out.

The paper uses these wrong-year results in tab_wrongyear. Its tab_ceiling uses L2 and L4 from piece 22.
Reads both years of imagery and repeated crop-cut measurements for development fields from the shared team database.
Writes results/21_why/: predictions.parquet, wrong_year.csv, pairs.csv, shuffle_flags.csv, ceiling.csv
Reads the stack predictions of results/11_first_ladder/ and results/12_foundation_models/.
Run from the repository folder:   python scripts/2_rq2_where/21_why.py      (about 15 minutes)
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cropyield import data, features, models, scores, splits

OUT = Path("results/21_why")
STACK_FILES = {"S1+": Path("results/11_first_ladder/predictions.parquet"),             # place + pictures
               "S6+": Path("results/12_foundation_models/predictions.parquet")}  # + foundation models

BANDS = ["b01", "b02", "b03", "b04", "b05", "b06", "b07", "b08", "b8a", "b09", "b11", "b12"]   # of the data file
FEATURES = sorted(BANDS + features.INDICES)       # the column order: b01 ... b12, b8a, gcvi, mtci, ndmi, ndre, ndvi
MONTHS = list(range(1, 10))                       # season months: month 1 = the first month of the season
# The original exclusion used the following shorthand.
# the year before is before Sentinel-2: no pictures
# The archive contains one clear acquisition date in 2015 per survey, giving at most one matched month.
LEFT_OUT = {"kenya_oaf": 2016, "rwanda_oaf": 2016}
SHUFFLES = [f"p_shuffle_{d:02d}" for d in range(1, 21)]
PAIRS = [("true", "wrong"), ("wrong", "shuffle"), ("true", "shuffle")]
TWO_CUTS = {"zimbabwe_2024": ("box1_into_mt_ha", "box2_into_mt_ha", "mean of both measures"),
            "malawi_2023": ("cc_ey_t", "subc_ey_t", "the first measure alone")}


# ---------------------------------------------------------------- A. the wrong year: the inputs

def with_indices(pictures):
    """The pictures (one row per field and month) with the 5 vegetation indices added."""
    return pictures.assign(**features.indices(pictures))


def clear_months(pictures, ids):
    """(fields, 9 months): True where the field has a clear picture in that month."""
    count = pd.crosstab(pictures.field_season_id, pictures.season_month)
    return count.reindex(index=ids, columns=MONTHS, fill_value=0).to_numpy() > 0


def month_cube(pictures, ids):
    """(fields, 9 months, 17 features): the bands and indices of each month; empty where not clear."""
    wide = pictures.pivot(index="field_season_id", columns="season_month", values=FEATURES)
    wide = wide.reindex(index=ids, columns=pd.MultiIndex.from_product([FEATURES, MONTHS]))
    return wide.to_numpy(dtype=float).reshape(len(ids), len(FEATURES), len(MONTHS)).transpose(0, 2, 1)


def feature_by_feature(cube):
    """(fields, months, features) as a table (fields, columns): b01 of each month, then b02, ..."""
    return cube.transpose(0, 2, 1).reshape(len(cube), -1)


def matched_inputs(df, this_season, year_before):
    """Which fields of one data set take part (keep), and their inputs X_true and X_wrong.

    The months used = the months that are clear in both years for one field or more.
    A value stays only where both years have it; every other place is empty in both tables."""
    ids = df.field_season_id.to_numpy()
    this_season = this_season[this_season.field_season_id.isin(ids)]
    year_before = year_before[year_before.field_season_id.isin(ids)]
    clear = clear_months(this_season, ids) & clear_months(year_before, ids)     # clear in both years
    keep = clear.any(axis=1) & (df.season_year != LEFT_OUT.get(df.data_set.iloc[0], -1)).to_numpy()
    used = clear[keep].any(axis=0)
    true = month_cube(this_season, ids[keep])[:, used]
    wrong = month_cube(year_before, ids[keep])[:, used]
    both = clear[keep][:, used, None] & np.isfinite(true) & np.isfinite(wrong)
    X_true = feature_by_feature(np.where(both, true, np.nan))
    X_wrong = feature_by_feature(np.where(both, wrong, np.nan))
    return keep, X_true, X_wrong


# ---------------------------------------------------------------- A. the wrong year: the fits

def shuffle_deals(cells, seed):
    """20 deals of the test rows: row i takes the place of row deals[d, i], a row of its own village-season."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(cells == cell) for cell in np.unique(cells)]
    deals = np.tile(np.arange(len(cells)), (len(SHUFFLES), 1))
    for deal in deals:
        for rows in groups:
            deal[rows] = rng.permutation(rows)
    return deals


def wrong_year_folds(df, y, X_true, X_wrong):
    """One row per test field and model: the prediction from this season's pictures (p_true),
    from last season's pictures (p_wrong), and the 20 shuffles of p_true."""
    tables = []
    for k in splits.OPEN_FOLDS:
        train, test = splits.village_split(df, k)
        deals = shuffle_deals(df.cell.to_numpy(dtype=str)[test], seed=models.SEED + 1000 * k)
        inner = splits.inner_folds(df, train)                   # to choose the Ridge penalty
        for model in ["M", "G"]:
            if model == "M":
                p_true = models.ridge(X_true, y, train, test, inner)
                p_wrong = models.ridge(X_wrong, y, train, test, inner)
            else:
                y_train = y[train]
                p_true = models.trees(X_true[train], y_train, X_true[test])
                p_wrong = models.trees(X_wrong[train], y_train, X_wrong[test])
            table = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].reset_index(drop=True)
            table = table.assign(model=model, fold=k, y=y[test], p_true=p_true, p_wrong=p_wrong)
            # zero line: order inside each village-season destroyed
            for column, deal in zip(SHUFFLES, deals):
                table[column] = p_true[deal]
            tables.append(table)
        print(f"  {df.data_set.iloc[0]} fold {k}: {len(train):,} train, {len(test):,} test")
    return pd.concat(tables, ignore_index=True)


def shuffled_yields(y):
    """The leak test: the yields of one data set dealt at random to its fields."""
    return np.random.default_rng([models.SEED, 8]).permutation(y)


# ---------------------------------------------------------------- A. the wrong year: the scores

def three_ranks(part, draws):
    """The rank inside villages of true, wrong and shuffle in each re-draw of villages (row 0 = the data as
    it is). The shuffle = the mean of its 20 deals, in each re-draw."""
    y, cells = part.y.to_numpy(), part.cell.to_numpy(dtype=object)
    W = scores.village_draws(part.village.to_numpy(dtype=object), draws)
    ranks = {column: scores.rank_inside_in_draws(y, part[column].to_numpy(), cells, W)
             for column in ["p_true", "p_wrong", *SHUFFLES]}
    return {"true": ranks["p_true"], "wrong": ranks["p_wrong"],
            "shuffle": np.mean([ranks[column] for column in SHUFFLES], axis=0)}


def rank_scores(pred, draws):
    """Per data set and model: the three ranks with 95 % intervals (table 1), and the paired
    differences true - wrong, wrong - shuffle, true - shuffle with p and Holm's p (table 2)."""
    lines, pairs = [], []
    for (data_set, model), part in pred.groupby(["data_set", "model"], sort=False):
        part = part.sort_values("field_season_id")                 # the 4 test folds together
        found = three_ranks(part, draws)
        large = scores.cell_size(part.cell.to_numpy(dtype=object)) >= scores.MIN_CELL
        line = {"data_set": data_set, "model": model, "fields": len(part), "fields_in_cells_of_3": int(large.sum())}
        for name, values in found.items():
            line[name] = float(values[0])
            line[f"{name}_low"], line[f"{name}_high"] = scores.interval(values)
        lines.append(line)
        for a, b in PAIRS:
            difference = found[a] - found[b]
            low, high = scores.interval(difference)
            pairs.append({"data_set": data_set, "model": model, "a": a, "b": b, "difference": float(difference[0]),
                          "low": low, "high": high, "p": scores.p_value(difference)})
    pairs = pd.DataFrame(pairs)
    for index in pairs.groupby(["model", "a", "b"]).groups.values():      # Holm over the 9 data sets
        pairs.loc[index, "p_holm"] = scores.holm(pairs.loc[index, "p"].to_numpy(), family=len(data.SCORED))
    return pd.DataFrame(lines), pairs


# ---------------------------------------------------------------- B. two cuts of one field

def read_stacks(fields):
    """The out-of-fold predictions of the stacks S1+ (experiment 11) and S6+ (experiment 12), by field id."""
    stacks = {}
    keys = ["field_season_id", "data_set", "fold"]
    expected = pd.MultiIndex.from_frame(fields.loc[fields.data_set.isin(data.SCORED), keys])
    for arm, path in STACK_FILES.items():
        saved = pd.read_parquet(path, columns=[*keys, "p"], filters=[("run", "==", "new"), ("arm", "==", arm)])
        observed = pd.MultiIndex.from_frame(saved[keys])
        if not observed.is_unique or not expected.symmetric_difference(observed).empty:
            raise ValueError(f"{path} has field or fold assignments from a different development run.")
        stacks[arm] = saved.set_index("field_season_id").p
    return stacks


def two_cuts(fields, data_set):
    """The fields of one data set with two cuts: village, cell, y (the label), first, second."""
    first, second, label = TWO_CUTS[data_set]
    df = fields[fields.data_set == data_set].set_index("field_season_id")
    cuts = data.load_measurements(df.index, [first, second])
    cuts = cuts.pivot(index="field_season_id", columns="measurement", values="value").reindex(df.index)
    table = df[["village", "cell"]].assign(y=df.yield_t_ha, first=cuts[first], second=cuts[second])
    return table.dropna(subset=["first", "second"])


def in_scope(table, scope, columns):
    """"all": the rows as they are. "inside": the village-seasons of 3 or more fields, with the mean of
    each village-season taken out of each column."""
    if scope == "all":
        return table
    part = table[scores.cell_size(table.cell.to_numpy(dtype=object)) >= scores.MIN_CELL]
    cells = part.cell.to_numpy(dtype=object)
    return part.assign(**{name: scores.centred(part[name].to_numpy(dtype=float), cells) for name in columns})


def weighted_corr(a, b, w):
    """The correlation of a and b when row i counts w[i] times."""
    da, db = a - (w @ a) / w.sum(), b - (w @ b) / w.sum()
    return (w @ (da * db)) / np.sqrt((w @ (da * da)) * (w @ (db * db)))


def weighted_r2(y, p, w):
    """The R2 of the predictions p when row i counts w[i] times."""
    spread = w @ ((y - (w @ y) / w.sum()) ** 2)
    return 1 - (w @ ((y - p) ** 2)) / spread


def ceiling_lines(part, label, arms, draws):
    """For one data set and scope: r and the reliability, then for each stack its R2 and share, with 95 %
    intervals. In re-draw i, row j counts W[i, j] times (the re-draws of villages)."""
    W = scores.village_draws(part.village.to_numpy(dtype=object), draws)
    r = np.array([weighted_corr(part["first"].to_numpy(), part["second"].to_numpy(), w) for w in W])
    reliability = 2 * r / (1 + r) if label == "mean of both measures" else r    # Spearman-Brown for a mean
    line = {"fields": len(part), "villages": part.village.nunique(), "label": label,
            "r": float(r[0]), "reliability": float(reliability[0])}
    line["r_low"], line["r_high"] = scores.interval(r)
    line["reliability_low"], line["reliability_high"] = scores.interval(reliability)
    lines = []
    for arm in arms:
        r2 = np.array([weighted_r2(part.y.to_numpy(), part[arm].to_numpy(), w) for w in W])
        share = r2 / reliability
        r2_low, r2_high = scores.interval(r2)
        share_low, share_high = scores.interval(share)
        lines.append({**line, "arm": arm, "r2": float(r2[0]), "share": float(share[0]), "r2_low": r2_low,
                      "r2_high": r2_high, "share_low": share_low, "share_high": share_high})
    return lines


def ceiling(fields, stacks, draws=scores.DRAWS):
    """The two-cuts table: one line per data set, scope and stack."""
    lines = []
    for data_set, (first, second, label) in TWO_CUTS.items():
        table = two_cuts(fields, data_set)
        for arm, p in stacks.items():
            table[arm] = p.reindex(table.index)
        for scope in ["all", "inside"]:
            part = in_scope(table, scope, ["y", "first", "second", *stacks])
            lines += [{"data_set": data_set, "scope": scope, **line}
                      for line in ceiling_lines(part, label, list(stacks), draws)]
    return pd.DataFrame(lines)


def fit_wrong_year(fields, data_sets):
    """Fit both image years and all shuffled controls without requiring a completed foundation-model ladder."""
    this_season = with_indices(data.load_data_file_pictures("this_season"))
    year_before = with_indices(data.load_data_file_pictures("previous_year"))

    tables = []
    with threadpool_limits(4):
        for run in ["new", "shuffled"]:
            for data_set in data_sets:
                df = fields[fields.data_set == data_set].reset_index(drop=True)
                # keep fields with at least one month clear in both years
                keep, X_true, X_wrong = matched_inputs(df, this_season, year_before)
                df = df[keep].reset_index(drop=True)
                y = df.yield_t_ha.to_numpy()
                if run == "shuffled":
                    y = shuffled_yields(y)
                tables.append(wrong_year_folds(df, y, X_true, X_wrong).assign(run=run))
    pred = pd.concat(tables, ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    ranks, pairs = rank_scores(pred[pred.run == "new"], draws=scores.DRAWS)
    ranks.to_csv(OUT / "wrong_year.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    flags, _ = rank_scores(pred[pred.run == "shuffled"], draws=20)      # the leak test: 20 re-draws
    flags["rank_limit"] = 4 * np.sqrt(1.5 / flags.fields_in_cells_of_3.clip(lower=1))    # 4 sigma of chance
    flags["flag"] = (flags.true.abs() > flags.rank_limit) | (flags.wrong.abs() > flags.rank_limit)
    flags.to_csv(OUT / "shuffle_flags.csv", index=False)
    print(ranks.set_index(["data_set", "model"])[["true", "wrong", "shuffle"]].round(3))
    print(pairs[pairs.a == "true"].pivot(index="data_set", columns=["model", "b"], values="difference").round(3))
    print(f"leak test: {int(flags.flag.sum())} of {len(flags)} flagged")


WRONG_FILES = ("predictions.parquet", "wrong_year.csv", "pairs.csv", "shuffle_flags.csv")


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def wrong_year_source(data_sets):
    """Bind a completed independent control to the frozen data, assignments, analysis and survey list."""
    code = {Path(path).name: sha(path) for path in [__file__, features.__file__, models.__file__, scores.__file__,
                                                    splits.__file__, data.__file__]}
    return {"fold_protocol": data.FOLD_PROTOCOL, "fold_sha256": data.FOLD_SHA256,
            "database_sha256": data.SOURCE_SHA256, "surveys": sorted(data_sets), "code": code}


def complete_wrong_year(source):
    receipt = OUT / "wrong_year_source.json"
    if not receipt.is_file() or not all((OUT / name).is_file() for name in WRONG_FILES):
        return False
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    return saved.get("source") == source and saved.get("outputs") == {name: sha(OUT / name) for name in WRONG_FILES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("surveys", nargs="?", help="comma-separated surveys (default: all scored surveys)")
    parser.add_argument("--wrong-year-only", action="store_true", help="build the matched control before the ladder is ready")
    args = parser.parse_args()
    data_sets = args.surveys.split(",") if args.surveys else data.SCORED
    fields = data.load_fields()
    source = wrong_year_source(data_sets)
    if not complete_wrong_year(source):
        fit_wrong_year(fields, data_sets)
        receipt = {"source": source, "outputs": {name: sha(OUT / name) for name in WRONG_FILES}}
        interim = OUT / "wrong_year_source.tmp"
        interim.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        interim.replace(OUT / "wrong_year_source.json")
    if not args.wrong_year_only:
        # S1+/S6+ here. The paper's tab_ceiling comes from piece 22 (L2/L4).
        table = ceiling(fields, read_stacks(fields))
        table.to_csv(OUT / "ceiling.csv", index=False)
        print(table[["data_set", "scope", "arm", "reliability", "r2", "share"]].round(3))
