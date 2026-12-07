"""35  Do the transfer and visit results hold when an entire spatial cluster stays in one fold?

Zida's five folds join fields by 2 km links across years and surveys. We attach the assignments
to the original open fields. All five new fold numbers are development folds here, including
cluster_fold 0. The original fold 0 and its buffer remain excluded before this join.

At home, hold out each new cluster fold within a survey. Abroad, hold out the same countries as
in 31. In both cases use the cluster folds inside the training set for the penalties and for the
predictions that determine stack weights. This procedure changes the size of the local training
sets as well as the grouping. The inputs, response definitions and scored fields stay the same.
For comparison, read the spatial predictions of 31 on the identical fields. No retuning by test score.

Run after 31 with python run_all.py 35. Writes predictions.parquet (excluded from Git) and
comparison.csv and fold_counts.csv in results/35_cluster_check/. Changes from the main procedure use the same draws.
"""
import argparse
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cropyield import data, scores, splits, spatial_cluster_folds as clusters

spec = importlib.util.spec_from_file_location("checks", "scripts/3_rq3_travel/34_tuning_checks.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
rq3 = checks.rq3
OUT = Path("results/35_cluster_check")
TARGETS = {"T": "", "Z": "z", "C": "c"}
SETTINGS = ["abroad", "home"]


def fold_counts(manifest, open_fields):
    """Coverage by survey and cluster fold, retaining a separate count of the historical lock."""
    table = manifest.rename(columns={"fold": "cluster_fold"}).copy()
    table["open"] = table.field_season_id.isin(open_fields.field_season_id)
    return (table.groupby(["data_set", "cluster_fold"], as_index=False)
            .agg(retained=("field_season_id", "size"), original_open=("open", "sum"),
                 clusters=("spatial_cluster", "nunique"), minimum_separation_km=("nearest_any_survey_km", "min"))
            .assign(original_locked=lambda s: s.retained - s.original_open))


def predict_unit(df, raw, centred, unit):
    y = df.yield_t_ha.to_numpy()
    if unit in rq3.HELD:
        folds = [splits.country_split(df, unit)]
    else:
        survey = np.flatnonzero(df.data_set == unit)
        folds = clusters.inner_folds(df, survey)
    tables = []
    for train, test in folds:
        table = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].copy()
        table["y"] = y[test]
        targets = rq3.make_targets(df, y, train)
        for arm, kind in TARGETS.items():
            rows, target = targets[kind]
            x = centred if kind == "c" else raw
            rule = partial(rq3.target_values, df, y, kind)
            table[arm] = checks.stack_prediction(df, x, rows, test, target, clusters.inner_folds,
                                                 clusters.inner_folds, rule)
        tables.append(table)
    print(f"finished {unit}", flush=True)
    return pd.concat(tables).set_index("field_season_id")


def fit(df, raw, centred, workers=2):
    predict = partial(predict_unit, df, raw, centred)
    with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
        abroad = pd.concat(pool.map(predict, rq3.HELD)).sort_index()
        home = pd.concat(pool.map(predict, data.SCORED)).sort_index()
    cols = list(TARGETS)
    table = abroad.rename(columns={k: "clusters_abroad_" + k for k in cols})
    return checks.add_predictions(table, home[cols].add_prefix("clusters_home_"))


def add_primary(table, file=checks.MAIN):
    arms = {"S" + v: k for k, v in TARGETS.items()}
    old = pd.read_parquet(file, filters=[("run", "==", "new"), ("arm", "in", list(arms))])
    fields = ["field_season_id", "data_set", "village", "cell", "y"]
    meta = old[fields].drop_duplicates().set_index(fields[0]).sort_index()
    if not meta.equals(table[fields[1:]].sort_index()):
        raise ValueError("The two procedures must use identical fields, labels and village-seasons.")
    setting = old.setting.map({"country": "abroad", "village": "home"})
    old["name"] = "spatial_" + setting + "_" + old.arm.map(arms)
    return checks.add_predictions(table, old.pivot(index=fields[0], columns="name", values="p"))


def estimates(arms, procedure):
    values = {}
    for setting in SETTINGS:
        key = f"{procedure}_{setting}"
        values[setting] = checks.estimates(arms, key)
        values[setting]["Z"] = arms[key + "_Z"]
        values[setting]["C-Z"] = arms[key + "_C"] - arms[key + "_Z"]
    values["abroad - home"] = {k: values["abroad"][k] - values["home"][k] for k in ["T", "C", "C-T"]}
    return values


def score(table):
    columns = [f"{proc}_{s}_{a}" for proc in ["spatial", "clusters"] for s in SETTINGS for a in TARGETS]
    rows = []
    for survey, metrics in checks.score_by_survey(table, columns).items():
        for metric, arms in metrics.items():
            original = estimates(arms, "spatial")
            for setting, effects in estimates(arms, "clusters").items():
                for arm, values in effects.items():
                    ref = original[setting][arm]
                    delta = values - ref
                    low, high = scores.interval(values)
                    dlo, dhi = scores.interval(delta)
                    rows.append(dict(setting=setting, metric=metric, data_set=survey, arm=arm,
                                     value=values[0], low=low, high=high, primary=ref[0],
                                     change_from_primary=delta[0], change_low=dlo, change_high=dhi))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "predictions.parquet"
    if not args.score_only:
        if not checks.MAIN.is_file():
            parser.error("run piece 31 before the cluster check")
        df = clusters.attach(data.load_fields())
        fold_counts(clusters.load_manifest(), df).to_csv(OUT / "fold_counts.csv", index=False)
        raw, centred = rq3.picture_inputs(df)
        add_primary(fit(df, raw, centred)).to_parquet(path)
    with threadpool_limits(1):
        score(pd.read_parquet(path)).to_csv(OUT / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
