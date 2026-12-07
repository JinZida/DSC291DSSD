"""34  Does the choice of Ridge penalty or of folds explain the transfer result?

Keep the six test countries, eight inputs, eligible fields and both scores of pieces 31 and 41.
Each change below is compared with the spatial procedure in 31 on the same fields.
    original         build the centred yield once in the outer training set (the earlier draft)
    felix            tune the penalties by leaving out each of the five other scored countries
    country_weights  generate predictions for the stack weights by leaving out each of the seven
                     source countries, including Burundi and Uganda. Penalty folds stay spatial.
Each fit of a head, including those used to train a stack, tunes its own penalty. The held-out
country contributes no training or tuning labels. The country inner folds have a 2 km border gap.
We also repeat the comparison at each fixed common penalty from the original 17-point grid.
At each penalty we relearn the stack weights, using either spatial or country folds.
No outer score selects a penalty or a procedure. The checks are exploratory.

Writes results/34_tuning_checks/ with field predictions (excluded from Git), protocols.csv and
fixed_lambda.csv. Intervals are pointwise, paired, conditional on the fits and the nine surveys.
For the tuned procedures we also report the paired change from the primary procedure.
As in piece 32, a constant prediction has undefined correlation. We do not drop any survey
from the mean. The procedure intervals are compared on identical draws within a survey.

Run after 31 with python run_all.py 34. Use --score-only on this script to rescore saved predictions.
"""
import argparse
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cropyield import data, ladder, models, scores, splits


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rq3 = load("targets", "scripts/3_rq3_travel/31_targets.py")
visits = load("visits", "scripts/4_rq4_use/41_visit_lists.py")
OUT = Path("results/34_tuning_checks")
MAIN = Path("results/31_targets/predictions.parquet")
PROTOCOLS = ["original", "felix", "country_weights"]
WEIGHT_FOLDS = {"spatial": splits.inner_folds, "country": splits.country_inner_folds}
ARMS = {"T": "", "C": "c"}


def alternative(df, y, X, rows, test, kind, target, protocol):
    """Same stack as in 31. Change one of label construction, penalty folds or weight folds."""
    penalty = rq3.country_penalty_folds if protocol == "felix" else splits.inner_folds
    weights = WEIGHT_FOLDS["country" if protocol == "country_weights" else "spatial"]
    rule = None if protocol == "original" else partial(rq3.target_values, df, y, kind)
    return stack_prediction(df, X, rows, test, target, penalty, weights, rule)


def stack_prediction(df, X, rows, test, target, penalty, weights, rule):
    heads = ladder.single_models(df, target, X, {}, rows, test, penalty, target_rule=rule, place=False)
    stack, _ = ladder.add_stacks(df, target, X, {}, rows, heads, {"S": list(X)}, weights,
                                 penalty_rule=penalty, target_rule=rule, place=False)
    return stack["S"]


def fixed_grid(df, y, X, rows, test, kind, target, alphas=models.ALPHAS):
    """Each head predicts with all penalties from one fit. Fit a stack at every penalty."""
    def predict(train, valid):
        labels = rq3.target_values(df, y, kind, train)
        return np.stack([models.ridge_predict(x[train], labels, x[valid], alphas)
                         for x in X.values()], axis=-1)             # penalty x field x head

    outside = predict(rows, test)
    for name, folds in WEIGHT_FOLDS.items():
        inside = np.full((len(alphas), len(df), len(X)), np.nan)
        for train, valid in folds(df, rows):
            inside[:, valid, :] = predict(train, valid)
        for j in range(len(alphas)):
            stack, _ = models.stack(inside[j, rows], target[rows], outside[j])
            yield f"{name}_{j}", stack


def predict_country(df, inputs, centred, country, protocols=PROTOCOLS, grid=True):
    train, test = splits.country_split(df, country)
    y = df.yield_t_ha.to_numpy()
    targets = rq3.make_targets(df, y, train)
    table = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].copy()
    table["y"] = y[test]
    for arm, kind in ARMS.items():
        rows, target = targets[kind]
        args = df, y, centred if kind else inputs, rows, test, kind, target
        if grid:
            for key, predicted in fixed_grid(*args):
                table[f"{key}_{arm}"] = predicted
        for key in protocols:
            table[f"{key}_{arm}"] = alternative(*args, key)
    print(f"finished {country}", flush=True)
    return table


def fit(protocols=PROTOCOLS, grid=True, workers=2):
    df = data.load_fields()
    inputs, centred = rq3.picture_inputs(df)
    predict = partial(predict_country, df, inputs, centred, protocols=protocols, grid=grid)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.concat(pool.map(predict, rq3.HELD)).set_index("field_season_id").sort_index()


def read_main(file=MAIN, protocol="spatial", fields=None):
    table = pd.read_parquet(file, filters=[("run", "==", "new"), ("setting", "==", "country"),
                                            ("arm", "in", ["S", "Sc"])])
    if fields is not None:
        keys = ["field_season_id", "data_set", "cell", "village", "y"]
        observed = table[keys].drop_duplicates().set_index("field_season_id").sort_index()
        if not observed.equals(fields[keys[1:]].sort_index()):
            raise ValueError("Piece 31 must use the same survey, village-season and yield for each field.")
    pred = table.pivot(index="field_season_id", columns="arm", values="p")
    return pred.rename(columns={"S": f"{protocol}_T", "Sc": f"{protocol}_C"})


def add_predictions(table, preds):
    if (not table.index.is_unique or not preds.index.is_unique or len(table) != len(preds)
            or not table.index.isin(preds.index).all() or not np.isfinite(preds.to_numpy()).all()):
        raise ValueError("The procedures must predict the same fields, once per field and arm.")
    return table.join(preds)


def specifications():
    for key in ["spatial", *PROTOCOLS]:
        yield key, {"protocol": key}
    for rule in WEIGHT_FOLDS:
        for j, alpha in enumerate(models.ALPHAS):
            yield f"{rule}_{j}", {"weight_rule": rule, "alpha": alpha}


def survey_scores(part, seed, columns):
    cell = part.cell.to_numpy()
    big = scores.cell_size(cell) >= scores.MIN_CELL
    cells = cell[big]
    y = scores.centred(part.y.to_numpy()[big], cells)
    W = scores.village_draws(part.village.to_numpy(), seed=seed)[:, big]
    ranks = {}
    for col in columns:
        p = scores.centred(part[col].to_numpy()[big], cells)
        ranks[col] = scores.spearman_in_draws(y, p, W)
    lists = part[scores.cell_size(cell) >= visits.LIST_SIZE]
    return {"rank_inside": ranks, "recall": visits.recall(lists, seed, lists=columns)}


def estimates(arms, key):
    t, c = arms[key + "_T"], arms[key + "_C"]
    values = {"T": t, "C": c, "C-T": c - t}
    if "chance" in arms:
        values["C-chance"] = c - arms["chance"]
    return values


def score_by_survey(table, columns):
    if (set(table.data_set) != set(data.SCORED) or not table.index.is_unique
            or not np.isfinite(table[columns].to_numpy()).all()):
        raise ValueError("Expected predictions for every procedure in the nine scored surveys.")
    by_survey = {}
    for i, (name, part) in enumerate(table.groupby("data_set", sort=True)):
        by_survey[name] = survey_scores(part, [scores.SEED, i], columns)
        print(f"scored {name}", flush=True)
    pooled = {}
    for metric, arms in next(iter(by_survey.values())).items():
        pooled[metric] = {col: np.mean([d[metric][col] for d in by_survey.values()], axis=0)
                          for col in arms}
    by_survey["pooled"] = pooled
    return by_survey


def score(table):
    columns = [f"{key}_{arm}" for key, _ in specifications() for arm in ARMS]
    by_survey = score_by_survey(table, columns)
    protocols, grid = [], []
    for name, measures in by_survey.items():
        for metric, arms in measures.items():
            primary = estimates(arms, "spatial")
            for key, info in specifications():
                for arm, values in estimates(arms, key).items():
                    low, high = scores.interval(values)
                    row = {**info, "data_set": name, "metric": metric, "arm": arm,
                           "value": values[0], "low": low, "high": high}
                    if "protocol" in info:
                        delta = values - primary[arm]
                        row["change_from_primary"] = delta[0]
                        row["change_low"], row["change_high"] = scores.interval(delta)
                        if "-" in arm:
                            row["p"] = scores.p_value(values)
                        protocols.append(row)
                    else:
                        grid.append(row)
    protocols = pd.DataFrame(protocols)
    tests = protocols[(protocols.data_set != "pooled") & protocols.p.notna()]
    for _, index in tests.groupby(["protocol", "metric", "arm"]).groups.items():
        protocols.loc[index, "p_holm"] = scores.holm(protocols.loc[index, "p"], len(data.SCORED))
    return protocols, pd.DataFrame(grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / "predictions.parquet"
    if not args.score_only:
        if not MAIN.is_file():
            parser.error("run piece 31 before the tuning checks")
        fields = fit()
        add_predictions(fields, read_main(fields=fields)).to_parquet(file)
    with threadpool_limits(limits=1):
        protocols, grid = score(pd.read_parquet(file))
    protocols.to_csv(OUT / "protocols.csv", index=False)
    grid.to_csv(OUT / "fixed_lambda.csv", index=False)


if __name__ == "__main__":
    main()
