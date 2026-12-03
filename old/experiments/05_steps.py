"""05  The steps of RQ1: the same models, while the training fields move farther away.

RQ1: do pictures add to a place model that knows the year?  (stack S1+ against stack S0+)
Here we ask it in four steps, from near to far:

    random    5 random folds per data set, no gap. A neighbour of each test field is a training
              field. A diagnostic: too easy on purpose.
    village   the main split of 04: unseen villages, with the 2 km gap. Not fitted here: read from 04.
    region    whole regions are held out (frozen column region_fold), with the 2 km gap.
    country   a whole country is held out. Not fitted here: the picture models A1, M, GL come from 06.
              The model with no picture is R0 = the mean yield of the fields of all other countries.

The steps of this script:
    1. random and region: for each data set and each test fold, the ladder of 04 (single models,
       then the stacks). The inner folds are the frozen village folds of the train rows, with the
       2 km gap, as in 04.
    2. score S0, S0+, S1, S1+ and M of each step on the test rows of all folds together
    3. S1+ against S0+ in each step (the same re-draws of villages; Holm over the 9 data sets)
    4. the country step: A1, M and GL against R0
    5. the leak test: step 1 again with shuffled yields; then every score must be near 0

Reads   results/04_ladder/predictions.parquet, results/06_targets/predictions.parquet,
        results/02_folds/split_audit.csv
Writes  results/05_steps/: predictions.parquet, metrics.csv, paired.csv, ladder.csv,
        country_step.csv, country_metrics.csv, shuffle_flags.csv
Run from the repository folder:   python experiments/05_steps.py      (about 1 hour)
"""
import sys
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from crop import data, features, ladder, scores, splits

OUT = Path("results/05_steps")
VILLAGE_FILE = Path("results/04_ladder/predictions.parquet")         # the village step (run new and shuffled)
COUNTRY_FILE = Path("results/06_targets/predictions.parquet")        # the picture models of the country step
KM_FILE = Path("results/02_folds/split_audit.csv")                   # km from a test field to the train fields

STEPS = ["random", "village", "region"]
ARMS = ["S0+", "S1+", "S0", "S1", "M"]       # the models we score in each step
HEADS = ["A1", "M", "GL"]                    # the picture models of the country step
WITH_PLACE = ["S0", "S0+", "S1", "S1+"]      # the stacks that hold a place model (see leak_flags)


def step_folds(df, step):
    """(fold name, train rows, test rows) for the 5 folds of the random or the region split."""
    if step == "random":
        return [(j, *splits.random_split(df, j)) for j in range(5)]
    return [(r, *splits.region_split(df, r)) for r in range(5)]      # a fold with no test field is skipped


def fit_step(fields, M, A1, data_set, step, run):
    """The ladder of 04 on the random or the region split of one data set."""
    df = fields[fields.data_set == data_set].reset_index(drop=True)
    y = df.yield_t_ha.to_numpy()
    if run == "shuffled":
        y = ladder.shuffled(y)
    X_A1 = A1.reindex(df.field_season_id).to_numpy()
    X_M = M.reindex(df.field_season_id).to_numpy()
    pred = ladder.run_folds(df, y, ridge_inputs={"A1": X_A1, "M": X_M}, tree_inputs={"G": X_M},
                            folds=step_folds(df, step))
    return pred.assign(split_type=step, run=run)


def ladder_table(paired, metrics, data_sets):
    """One line per data set and step: S1+ against S0+, the R2 of both, and the km to the train fields."""
    table = paired[["split_type", "data_set", "rmse_change_percent", "rmse_change_percent_low",
                    "rmse_change_percent_high", "rmse_p_holm", "r2_difference", "rank_inside_difference"]]
    for arm, name in [("S0+", "r2_place"), ("S1+", "r2_pictures")]:
        r2 = metrics[metrics.arm == arm][["split_type", "data_set", "r2"]].rename(columns={"r2": name})
        table = table.merge(r2, on=["split_type", "data_set"])
    km = pd.read_csv(KM_FILE).rename(columns={"split": "split_type"})
    table = table.merge(km[["split_type", "data_set", "median_km_to_train"]], on=["split_type", "data_set"], how="left")
    place = {name: i for i, name in enumerate(data_sets + STEPS)}     # sort as in SCORED, then as in STEPS
    return table.sort_values(["data_set", "split_type"], key=lambda column: column.map(place))


def country_predictions(fields, data_sets):
    """The country step: the picture models of 06, and R0 = the mean yield of all other countries."""
    heads = pd.read_parquet(COUNTRY_FILE, filters=[("run", "==", "new"), ("setting", "==", "country"),
                                                   ("arm", "in", HEADS)])
    heads = heads[heads.data_set.isin(data_sets)]
    y = fields.yield_t_ha.to_numpy()
    mean_of = {}
    for country in sorted(set(fields.country_iso3[fields.data_set.isin(data_sets)])):
        train, test = splits.country_split(fields, country)
        mean_of[country] = y[train].mean()           # all other countries, also Burundi and Uganda
    country_of = fields.set_index("field_season_id").country_iso3
    R0 = heads[heads.arm == "A1"].copy()             # the same fields, yields, villages and cells
    R0["arm"] = "R0"
    R0["p"] = R0.field_season_id.map(country_of).map(mean_of).to_numpy(dtype=float)
    columns = ["field_season_id", "data_set", "arm", "y", "p", "village", "cell"]
    return pd.concat([heads, R0], ignore_index=True)[columns]


def leak_flags(shuffled_pred):
    """The leak test: the scores with shuffled yields that are farther from 0 than chance allows."""
    found = scores.score_table(shuffled_pred, by=("split_type", "data_set", "arm"), draws=20)
    flags = scores.shuffle_flags(found)
    flags.insert(0, "split_type", found.split_type.to_numpy())
    # In the random split a place model predicts a field from the OTHER fields of its own village.
    # With shuffled yields this gives a NEGATIVE rank inside villages: the mean of the others is low
    # when the field itself is high. That is no leak (a leak gives a positive rank). So in the random
    # split, a stack with a place model is no flag for a rank below the negative limit, while its R2
    # stays below the limit. For all other models and steps both sides stay flags.
    below = flags.rank_inside < -flags.rank_limit
    let_off = (flags.split_type == "random") & flags.arm.isin(WITH_PLACE) & below & (flags.r2 <= flags.r2_limit)
    flags["flag"] = flags.flag & ~let_off
    flags["below_the_negative_limit"] = below
    return flags


if __name__ == "__main__":
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 else data.SCORED
    fields = data.load_fields()
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)

    # 1. the village step comes from 04; fit the random and the region step here
    village = pd.read_parquet(VILLAGE_FILE)
    tables = [village[village.data_set.isin(data_sets)].assign(split_type="village")]
    with threadpool_limits(4):
        for run in ["new", "shuffled"]:
            for step in ["random", "region"]:
                for data_set in data_sets:
                    tables.append(fit_step(fields, M, A1, data_set, step, run))
    pred = pd.concat(tables, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)

    # 2. the scores of each step
    pred = pred[pred.arm.isin(ARMS)]
    new = pred[pred.run == "new"]
    metrics = scores.score_table(new, by=("split_type", "data_set", "arm"))
    metrics.to_csv(OUT / "metrics.csv", index=False)

    # 3. S1+ against S0+ in each step
    paired = []
    for step in STEPS:
        found = scores.paired_table(new[new.split_type == step], [("S1+", "S0+")], family=len(data.SCORED))
        paired.append(found.assign(split_type=step))
    paired = pd.concat(paired, ignore_index=True)
    paired.to_csv(OUT / "paired.csv", index=False)
    steps = ladder_table(paired, metrics, data_sets)
    steps.to_csv(OUT / "ladder.csv", index=False)

    # 4. the country step
    country = country_predictions(fields, data_sets)
    country_metrics = scores.score_table(country, by=("data_set", "arm"))
    country_metrics.to_csv(OUT / "country_metrics.csv", index=False)
    country_paired = scores.paired_table(country, [(head, "R0") for head in HEADS], family=len(data.SCORED))
    country_paired.assign(split_type="country").to_csv(OUT / "country_step.csv", index=False)

    # 5. the leak test
    flags = leak_flags(pred[pred.run == "shuffled"])
    flags.to_csv(OUT / "shuffle_flags.csv", index=False)

    print(steps[["data_set", "split_type", "median_km_to_train", "r2_place", "r2_pictures", "rmse_change_percent",
                 "rmse_p_holm"]].round(3).to_string(index=False))
    print(country_metrics.pivot(index="data_set", columns="arm", values="r2").round(3))
    print(f"leak test: {int(flags.flag.sum())} of {len(flags)} scores beyond the limit of chance")
