"""12 - Frozen foundation models (RQ1): do stored embeddings add to S1+?

Each stored vector (P, GL, GB, OE, AE, TS, MK) gets the same Ridge head as M.
New stacks: S5+ = S1+ + P, GL, GB, MK;  S6+ = S5+ + AE (main);  S7+ = S6+ + OE, TS.
Main test: S6+ vs S1+, per data set and pooled over the data sets.

Caveat: AE and TS start in 2017. Fields without a vector get the training
median, so a head can learn a "2016 level". with_a_vector.csv re-scores
AE and TS on the fields that have a vector.

In:  data file (fields, stored vectors), team pictures
Out: results/12_foundation_models/ - predictions, coverage, metrics, paired,
     pooled, with_a_vector, paired_with_a_vector, shuffle_flags
Run: python scripts/1_rq1_value/12_foundation_models.py   (~50 min)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cropyield import data, features, ladder, scores, splits

OUT = Path("results/12_foundation_models")
CALENDAR_YEAR = ["AE", "TS"]                               # no vector before 2017
S5 = [*ladder.STACKS["S1+"], "P", "GL", "GB", "MK"]
STACKS = {**ladder.STACKS, "S5+": S5, "S6+": [*S5, "AE"], "S7+": [*S5, "AE", "OE", "TS"]}
PAIRS = [("S6+", "S1+"), ("S5+", "S1+"), ("S7+", "S6+"), ("S6+", "S0+")]
NEWER = ["tanzania_oaf", "zambia_oaf", "rwanda_oaf"]       # the other six are "the six older" data sets


def counts(name, has, season_year):
    """Does a model count in this data set? `has` says which fields have its vector."""
    if name in CALENDAR_YEAR:
        # AE/TS count only if 95 % of the 2017+ fields have a vector
        late = season_year >= 2017
        return bool(late.any() and has[late].mean() >= 0.95)
    return bool(has.any())


def vector_inputs(vectors, here, df):
    """The vectors of the models that count in this data set, and one coverage line per model."""
    inputs, coverage = {}, []
    for name, X in vectors.items():
        has = np.isfinite(X[here]).all(axis=1)
        ok = counts(name, has, df.season_year.to_numpy())
        coverage.append({"data_set": df.data_set.iloc[0], "arm": name, "fields": len(df),
                         "with_a_vector": int(has.sum()), "counts": ok})
        if ok:
            inputs[name] = X[here]
    return inputs, coverage


def pooled(new):
    """One number over the data sets: the mean RMSE change of S6+ against S1+ (in %)."""
    six = scores.pooled_effect(new[~new.data_set.isin(NEWER)], "S6+", "S1+")
    every = scores.pooled_effect(new, "S6+", "S1+")
    return pd.DataFrame([{"which": "six older", **six}, {"which": "all", **every}])


def on_fields_with_a_vector(new, have):
    """AE and TS once more, on only the fields that have their vector (`have` = {model: ids})."""
    # Why: all fields with no vector get the same input (the training median), and they are the
    # fields of 2016. So a head can learn a level for them, and that level is a part of the year.
    parts = [new[(new.arm == name) & new.field_season_id.isin(have[name])] for name in CALENDAR_YEAR]
    singles = pd.concat([scores.score_table(part) for part in parts], ignore_index=True)
    lines = []                      # side check: S6+ against S1+ on the fields with an AE vector
    for data_set, part in new[new.field_season_id.isin(have["AE"])].groupby("data_set", sort=False):
        all_fields = new[(new.data_set == data_set) & (new.arm == "S6+")].field_season_id.nunique()
        with_a_vector = part.field_season_id.nunique()
        if with_a_vector < all_fields:
            found = scores.paired_table(part, [("S6+", "S1+")])
            lines.append({**found.iloc[0].to_dict(), "fields_with_a_vector": with_a_vector, "fields": all_fields})
    return singles, pd.DataFrame(lines)


if __name__ == "__main__":
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 else data.SCORED
    fields = data.load_fields()
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)
    vectors = {name: data.load_vectors(name, fields.field_season_id) for name in data.VECTOR_TABLES}

    tables, coverage = [], []
    with threadpool_limits(4):
        for run in ["new", "shuffled"]:
            for data_set in data_sets:
                here = (fields.data_set == data_set).to_numpy()
                df = fields[here].reset_index(drop=True)
                y = df.yield_t_ha.to_numpy()
                if run == "shuffled":
                    y = ladder.shuffled(y)
                X_A1 = A1.reindex(df.field_season_id).to_numpy()
                X_M = M.reindex(df.field_season_id).to_numpy()
                X_vectors, lines = vector_inputs(vectors, here, df)
                if run == "new":
                    coverage += lines
                folds = [(k, *splits.village_split(df, k)) for k in splits.OPEN_FOLDS]
                pred = ladder.run_folds(df, y, ridge_inputs={"A1": X_A1, "M": X_M, **X_vectors},
                                        tree_inputs={"G": X_M}, folds=folds, stacks=STACKS)
                tables.append(pred.assign(run=run))
    pred = pd.concat(tables, ignore_index=True)
    new = pred[pred.run == "new"]

    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "coverage.csv", index=False)
    # the shuffled run needs its point scores only: 20 re-draws are enough there
    metrics = pd.concat([scores.score_table(new, by=("run", "data_set", "arm")),
                         scores.score_table(pred[pred.run == "shuffled"], by=("run", "data_set", "arm"), draws=20)],
                        ignore_index=True)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    scores.paired_table(new, PAIRS, family=len(data.SCORED)).to_csv(OUT / "paired.csv", index=False)
    # mean relative RMSE change of S6+ vs S1+ (six older data sets, and all nine)
    pooled(new).to_csv(OUT / "pooled.csv", index=False)
    have = {name: set(fields.field_season_id[np.isfinite(vectors[name]).all(axis=1)]) for name in CALENDAR_YEAR}
    singles, stacks = on_fields_with_a_vector(new, have)
    singles.to_csv(OUT / "with_a_vector.csv", index=False)
    stacks.to_csv(OUT / "paired_with_a_vector.csv", index=False)
    scores.shuffle_flags(metrics[metrics.run == "shuffled"]).to_csv(OUT / "shuffle_flags.csv", index=False)
    r2 = metrics[metrics.run == "new"].pivot(index="data_set", columns="arm", values="r2")
    print(r2[["S0+", "S1+", "S5+", "S6+", "S7+"]].round(3))
