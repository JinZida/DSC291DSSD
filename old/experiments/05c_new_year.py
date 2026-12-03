"""05c  A new year: how good are the models in Kenya for a season year that no fit saw?

RQ1, a step in time. Only Kenya has enough years (2016 to 2020): a test year, a stack year and a
penalty year each leave the fit, and two years must be left to fit on. No other data set has more
than three years.

For each year t = 2016, ..., 2020:
    1. split:  test = the Kenya fields of year t; train = the Kenya fields of all other years.
               No gap in space: the place is known (the same spots in other years), the year is not.
    2. fit each single model of 04 on the train rows; predict the test rows
    3. the inner folds also hold out one whole year at a time, for the Ridge penalty AND for the
       stack weights. So both are chosen for a year that the inner fit did not see.
Then score the test rows of the 5 years together, and each year alone (by_year.csv).
The same run with shuffled yields is the leak test: then every score must be near 0.

Writes results/05c_new_year/: predictions.parquet, metrics.csv, paired.csv, by_year.csv, shuffle_flags.csv
Run from the repository folder:   python experiments/05c_new_year.py      (about 15 minutes)
"""
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from crop import data, features, ladder, scores, splits

OUT = Path("results/05c_new_year")
DATA_SET = "kenya_oaf"
ARMS = ["S0+", "S1+", "S0", "S1", "A1", "M", "G", "R1", "SY"]     # the models we keep
PAIRS = [("S1+", "S0+"), ("S1", "S0"), ("M", "S0+")]


def year_split(df, year):
    """Test = the fields of one season year. Train = the fields of all other years."""
    years = df.season_year.to_numpy()
    return splits.rows(years != year), splits.rows(years == year)


def year_inner_folds(df, train):
    """The inner folds: each year of the train rows is held out in turn. Gives (inner_train, inner_test)."""
    years = df.season_year.to_numpy()[train]
    return [(train[years != year], train[years == year]) for year in sorted(set(years))]


def fit_years(df, X_A1, X_M):
    """The models of 04 on the year folds, with the year inner folds, for runs new and shuffled."""
    folds = [(int(year), *year_split(df, year)) for year in sorted(set(df.season_year))]
    tables = []
    for run in ["new", "shuffled"]:
        y = df.yield_t_ha.to_numpy()
        if run == "shuffled":
            y = ladder.shuffled(y)
        pred = ladder.run_folds(df, y, ridge_inputs={"A1": X_A1, "M": X_M}, tree_inputs={"G": X_M}, folds=folds,
                                inner_rule=year_inner_folds)
        tables.append(pred[pred.arm.isin(ARMS)].assign(run=run))
    return pd.concat(tables, ignore_index=True)


def by_year_table(pred):
    """Point scores of each held-out year (the fold name is the year), for S0+, S1+ and M. No interval."""
    lines = []
    for (year, arm), part in pred[pred.arm.isin(["S0+", "S1+", "M"])].groupby(["fold", "arm"]):
        y, p = part.y.to_numpy(), part.p.to_numpy()
        lines.append({"year": int(year), "arm": arm, "fields": len(part), "r2": scores.r2(y, p),
                      "bias": scores.bias(y, p), "rmse": scores.rmse(y, p),
                      "rank_inside": scores.rank_inside(y, p, part.cell.to_numpy())})
    return pd.DataFrame(lines)


if __name__ == "__main__":
    fields = data.load_fields()
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)
    df = fields[fields.data_set == DATA_SET].reset_index(drop=True)
    X_A1 = A1.reindex(df.field_season_id).to_numpy()
    X_M = M.reindex(df.field_season_id).to_numpy()
    with threadpool_limits(4):
        pred = fit_years(df, X_A1, X_M)

    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    new = pred[pred.run == "new"].drop(columns="run")
    metrics = scores.score_table(new, by=("data_set", "arm"))
    metrics.to_csv(OUT / "metrics.csv", index=False)
    scores.paired_table(new, PAIRS).to_csv(OUT / "paired.csv", index=False)       # one data set: p_holm = p
    by_year = by_year_table(new)
    by_year.to_csv(OUT / "by_year.csv", index=False)
    shuffled = scores.score_table(pred[pred.run == "shuffled"], by=("data_set", "arm"), draws=20)
    scores.shuffle_flags(shuffled).to_csv(OUT / "shuffle_flags.csv", index=False)
    print(metrics[["arm", "r2", "r2_low", "r2_high", "rank_inside"]].round(3).to_string(index=False))
    print(by_year.pivot(index="year", columns="arm", values="r2").round(3))
