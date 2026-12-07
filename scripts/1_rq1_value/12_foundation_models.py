"""12  Frozen foundation models: do their stored vectors add to place and simple pictures?

RQ1: do the foundation models add to the stack of place and simple pictures?  (stack S6+ against S1+)

A foundation model turned the pictures of each field into one vector. The vectors were made once
and stored in the data file. We never train these models ("frozen"). Each vector gets a Ridge
head, the same Ridge as the monthly table M:

    P   Presto (128 numbers)       GL  Galileo-tiny (192)       GB  Galileo-base (768)
    OE  OlmoEarth (192)            AE  AlphaEarth (64) *        TS  TESSERA (128) *
    MK  MOSAIKS random features (1,024; only the six older data sets have them)
    * a product of a calendar year, made by another group: there is no vector before 2017

A field with no vector gets an empty row. At fit time it gets the column-wise medians of the
training rows, without an explicit missing-vector flag. All such fields get the same prediction
from this head within a fit. In the scored surveys missing AE vectors identify 2016 exactly.
TS is also missing for a few later fields.

For each data set:
    1. a model counts when some field has its vector. AE and TS must also have a vector for
       95 % of the fields of 2017 and later.
    2. the ladder of piece 11 (all-year spatial folds 1 to 4, the same fold IDs for tuning), with one
       more Ridge head for each model that counts, and three more stacks:
           S5+ = S1+ and P, GL, GB, MK     S6+ = S5+ and AE (the main stack)     S7+ = S6+ and OE, TS
Then score the test rows of the 4 folds together, and test the stacks in pairs on the same fields.
pooled.csv: one number over the data sets: the mean RMSE change of S6+ against S1+.
with_a_vector.csv scores the fitted AE and TS predictions on fields with an observed vector.
paired_with_a_vector.csv compares S6+ and S1+ on fields with AE in surveys with partial coverage.
The same run with shuffled yields is the leak test. It flags a suspiciously high R2 or
an inside-village rank far from zero.

Reads the development rows of the shared release, the fixed spatial folds, stored vectors and calendar-month pictures.
Writes results/12_foundation_models/: predictions.parquet, coverage.csv, metrics.csv, paired.csv,
    pooled.csv, with_a_vector.csv, paired_with_a_vector.csv, shuffle_flags.csv
Run from the repository folder:   python scripts/1_rq1_value/12_foundation_models.py      (about 50 minutes)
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
    # For AE in the scored surveys, the missing vectors identify a single year.
    # Why: all fields with no vector get the same input (the training median), and they are the
    # fields of 2016. So a head can learn a level for them, and that level is a part of the year.
    # TS also has missing vectors from later years. Each fitted head gives its own common
    # prediction at its training medians to every missing vector.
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
