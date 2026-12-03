"""19  The shift curve: does the gain of a harmonised target grow as the test moves away from the training fields?

Question (links RQ1 and RQ4): the target "difference from the village mean" (c) and the z-score (z) help in a
country that never trained, but hardly inside a country. Is that a curve? We test the same 9 heads
(inputs A1, M, GL x targets tonnes, z, c) on four splits, from near to far:

    random     a random fifth of the fields of one data set (neighbours train: too easy)
    village    unseen villages, 2 km gap                 (stored in results/06_targets)
    region     unseen regions, 2 km gap                  (fitted here)
    country    a country that never trained              (stored in results/06_targets)

For each split, input and target: the rank inside villages, and the "lift" = rank(target) - rank(tonnes).
All four splits score the same fields, so the same 2,000 village re-draws give paired lifts. The trend
= the slope of the lift over the four steps (0, 1, 2, 3). Theory: the lift is near 0 near the training
fields and grows with the distance.

The heads are fitted exactly as in experiments/06_targets.py: Ridge with the penalty chosen on inner
village folds; z = yield scaled per data set on the train rows; c = yield minus its cell mean, trained
on cells with 3 or more train fields, with inputs centred in the cells.

Writes results/19_shift_curve/: predictions.parquet (random, region), ranks.csv, lifts.csv, trend.csv, pooled.csv
Run from the repository folder:   python run_all.py 19      (about 20 minutes)
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from crop import data, models, scores, splits

OUT = Path("results/19_shift_curve")
STORED = Path("results/06_targets/predictions.parquet")       # village and country setting of piece 06
STEPS = ["random", "village", "region", "country"]           # near to far
INPUTS = ["A1", "M", "GL"]
TARGETS = {"z": "z-score per data set", "c": "difference from the village mean"}
HEADS = [name + kind for name in INPUTS for kind in ["", "z", "c"]]

# the input and target rules of piece 06, used as they are (no copy that could drift)
spec = importlib.util.spec_from_file_location("piece06", "experiments/06_targets.py")
piece06 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(piece06)


def fit_heads(df, y, inputs, centred, train, test):
    """The 9 heads of piece 06, fitted on `train`, predicting `test`."""
    targets = piece06.make_targets(df, y, train)
    preds = {}
    for name in INPUTS:
        for kind in ["", "z", "c"]:
            rows, target = targets[kind]
            X = centred[name] if kind == "c" else inputs[name]
            preds[name + kind] = models.ridge(X, target, rows, test, splits.inner_folds(df, rows))
    return preds


def near_steps(fields):
    """The random and the region split, inside each data set. One row per test field and head."""
    tables = []
    for data_set in data.SCORED:
        df = fields[fields.data_set == data_set].reset_index(drop=True)
        y = df.yield_t_ha.to_numpy()
        inputs, centred = piece06.picture_inputs(df)
        for step, split in [("random", splits.random_split), ("region", splits.region_split)]:
            for fold in sorted(set(df.region_fold)) if step == "region" else range(5):
                train, test = split(df, fold)
                if len(train) == 0 or len(test) == 0:
                    continue
                preds = fit_heads(df, y, inputs, centred, train, test)
                tables.append(piece06.long_table(df, y, test, preds, step, fold))
        print(f"  {data_set}: random and region done")
    return pd.concat(tables, ignore_index=True)


def lifts_in_draws(part, draws=scores.DRAWS, seed=scores.SEED):
    """For one data set: the rank of each head in each step and each re-draw (the same draws for all)."""
    wide = part.pivot_table(index="field_season_id", columns=["setting", "arm"], values="p").sort_index()
    meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
    y, cells = meta.y.to_numpy(), meta.cell.to_numpy()
    W = scores.village_draws(meta.village.to_numpy(), draws, seed)
    return {(step, arm): np.nan_to_num(scores.rank_inside_in_draws(y, wide[(step, arm)].to_numpy(), cells, W), nan=0.0)
            for step in STEPS for arm in HEADS}


def summarise(pred):
    """lifts.csv (each step), trend.csv (slope over the steps) and pooled.csv (mean over the data sets)."""
    lifts, trends, pooled_draws = [], [], {}
    for index, data_set in enumerate(sorted(data.SCORED)):
        part = pred[pred.data_set == data_set]
        ranks = lifts_in_draws(part)
        pooled = lifts_in_draws(part, seed=[scores.SEED, index])      # independent draws per data set, for the mean
        for name in INPUTS:
            for kind in TARGETS:
                lift = np.array([ranks[(step, name + kind)] - ranks[(step, name)] for step in STEPS])   # (4, draws+1)
                for step, values in zip(STEPS, lift):
                    low, high = scores.interval(values)
                    lifts.append({"data_set": data_set, "input": name, "target": kind, "step": step,
                                  "lift": values[0], "low": low, "high": high, "p": scores.p_value(values)})
                trend = np.polyfit(np.arange(4), lift, 1)[0]                 # slope of the lift per step, per draw
                low, high = scores.interval(trend)
                trends.append({"data_set": data_set, "input": name, "target": kind, "trend": trend[0],
                               "low": low, "high": high, "p": scores.p_value(trend),
                               "far_minus_near": lift[3, 0] - lift[1, 0]})
                lift_pooled = np.array([pooled[(step, name + kind)] - pooled[(step, name)] for step in STEPS])
                pooled_draws.setdefault((name, kind), []).append(lift_pooled)
    lifts, trends = pd.DataFrame(lifts), pd.DataFrame(trends)
    for table in (lifts, trends):
        keys = ["input", "target", "step"] if "step" in table else ["input", "target"]
        table["p_holm"] = table.groupby(keys).p.transform(lambda p: scores.holm(p, len(data.SCORED)))
    rows = []
    for (name, kind), arrays in pooled_draws.items():
        mean = np.mean(arrays, axis=0)                                        # (4 steps, draws+1)
        for step, values in zip(STEPS, mean):
            low, high = scores.interval(values)
            rows.append({"input": name, "target": kind, "step": step, "mean_lift": values[0], "low": low,
                         "high": high, "p": scores.p_value(values)})
        trend = np.polyfit(np.arange(4), mean, 1)[0]
        low, high = scores.interval(trend)
        rows.append({"input": name, "target": kind, "step": "trend", "mean_lift": trend[0], "low": low, "high": high,
                     "p": scores.p_value(trend)})
    return lifts, trends, pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fields = data.load_fields()
    with threadpool_limits(4):
        near = near_steps(fields)
    near.to_parquet(OUT / "predictions.parquet", index=False)
    stored = pd.read_parquet(STORED)
    stored = stored[(stored.run == "new") & stored.arm.isin(HEADS)] if "run" in stored else stored[stored.arm.isin(HEADS)]
    pred = pd.concat([near, stored[near.columns]], ignore_index=True)
    counts = pred.groupby(["data_set", "setting", "arm"]).field_season_id.nunique().unstack(["setting", "arm"])
    assert (counts.nunique(axis=1) == 1).all(), "the four steps must score the same fields"
    scores.rank_table(pred, by=("setting", "data_set", "arm")).to_csv(OUT / "ranks.csv", index=False)
    lifts, trends, pooled = summarise(pred)
    lifts.to_csv(OUT / "lifts.csv", index=False)
    trends.to_csv(OUT / "trend.csv", index=False)
    pooled.to_csv(OUT / "pooled.csv", index=False)
    print(pooled.pivot_table(index=["input", "target"], columns="step", values="mean_lift")[STEPS + ["trend"]].round(3))
