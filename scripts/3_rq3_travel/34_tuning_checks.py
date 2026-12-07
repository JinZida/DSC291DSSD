"""34  Does the Ridge penalty or timing of target construction explain the transfer result?

Keep the six test countries, eight inputs, eligible fields and both scores of pieces 31 and 41.
Each change below is compared with the spatial procedure in 31 on the same fields.
    original         build the centred yield once in the outer training set (the earlier draft)
Each fit of a head, including those used to train a stack, tunes its own penalty. The held-out
country contributes no training or tuning labels. The primary penalty and weight folds use
the same development components, which keep village-seasons intact. The frozen and rebuilt centred
targets should therefore agree (the tonne target is already unchanged).
We also repeat the comparison at each fixed common penalty from the original 17-point grid.
At each penalty we relearn the stack weights on predictions from those spatial folds.
In a separate check only the predictions used to learn the stack weights hold out a whole
source country. Ridge penalties still use the spatial folds of the remaining source rows.
No outer score selects a penalty or a procedure. The checks are exploratory.

Writes results/34_tuning_checks/ with field predictions (excluded from Git), protocols.csv,
fixed_lambda.csv and country_weights.csv. The source-country check also saves the fitted stack
weights and the training countries and penalty of every pair-excluded head. Intervals are
pointwise, paired, conditional on the fits and the nine surveys.
For the tuned procedures we also report the paired change from the primary procedure.
As in piece 32, a constant prediction has undefined correlation. We do not drop any survey
from the mean. The procedure intervals are compared on identical draws within a survey.

Run after 31 with python run_all.py 34. Use --country-weights-only for the source-country
check alone, or --score-only to rescore saved predictions.
"""
import argparse
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cropyield import data, ladder, models, scores, splits, transfer


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rq3 = load("targets", "scripts/3_rq3_travel/31_targets.py")
visits = load("visits", "scripts/4_rq4_use/41_visit_lists.py")
OUT = Path("results/34_tuning_checks")
MAIN = Path("results/31_targets/predictions.parquet")
ARMS = {"T": "", "C": "c"}


def frozen_target(df, X, rows, test, target):
    """Fit the stack exactly as in 31, retaining the outer training labels through its inner folds."""
    heads = ladder.single_models(df, target, X, {}, rows, test, place=False)
    stack, _ = ladder.add_stacks(df, target, X, {}, rows, heads, {"S": list(X)}, place=False)
    return stack["S"]


def fixed_grid(df, y, X, rows, test, kind, target, alphas=models.ALPHAS):
    """Each head predicts with all penalties from one fit. Fit a stack at every penalty."""
    def predict(train, valid):
        labels = rq3.target_values(df, y, kind, train)
        return np.stack([models.ridge_predict(x[train], labels, x[valid], alphas)
                         for x in X.values()], axis=-1)             # penalty x field x head

    outside = predict(rows, test)
    inside = np.full((len(alphas), len(df), len(X)), np.nan)
    for train, valid in splits.inner_folds(df, rows):
        inside[:, valid, :] = predict(train, valid)
    for j in range(len(alphas)):
        stack, _ = models.stack(inside[j, rows], target[rows], outside[j])
        yield f"spatial_{j}", stack


def predict_country(df, inputs, centred, country):
    train, test = splits.country_split(df, country)
    y = df.yield_t_ha.to_numpy()
    targets = rq3.make_targets(df, y, train)
    table = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].copy()
    table["y"] = y[test]
    for arm, kind in ARMS.items():
        rows, target = targets[kind]
        X = centred if kind else inputs
        for key, predicted in fixed_grid(df, y, X, rows, test, kind, target):
            table[f"{key}_{arm}"] = predicted
        table[f"original_{arm}"] = frozen_target(df, X, rows, test, target)
    print(f"finished {country}", flush=True)
    return table


def fit(workers=2):
    df = data.load_fields()
    inputs, centred = rq3.picture_inputs(df)
    predict = partial(predict_country, df, inputs, centred)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        return pd.concat(pool.map(predict, rq3.HELD)).set_index("field_season_id").sort_index()


def read_main(file=MAIN, protocol="spatial", fields=None):
    table = transfer.read_predictions(file, filters=[("run", "==", "new"), ("setting", "==", "country"),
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


def predict_source_pair(df, inputs, centred, pair):
    """Source OOF heads. Swapping the destination and held-out source uses the same head fit."""
    if not df.fold.isin(splits.OPEN_FOLDS).all():
        raise ValueError("Source-country fits may only use development folds 1–4")
    countries = df.country_iso3.to_numpy()
    held = np.isin(countries, pair)
    train, valid = np.flatnonzero(~held), np.flatnonzero(held)
    if len(set(pair)) != 2 or set(countries[valid]) != set(pair):
        raise ValueError("A source head requires two distinct excluded countries")
    y = df.yield_t_ha.to_numpy()
    targets = rq3.make_targets(df, y, train)
    predictions = {}
    audit = []
    for arm, kind in ARMS.items():
        rows, target = targets[kind]
        chosen = []
        heads = ladder.single_models(
            df, target, centred if kind else inputs, {}, rows, valid, splits.inner_folds,
            target_rule=partial(rq3.target_values, df, y, kind), log=chosen, place=False)
        predictions[arm] = np.column_stack([heads[name] for name in inputs])
        for head in chosen:
            audit.append({"excluded_1": pair[0], "excluded_2": pair[1], "target": arm,
                          "head": head["arm"], "alpha": head["alpha"], "training_fields": len(rows),
                          "training_countries": ",".join(sorted(set(countries[rows]))),
                          "ridge_folds": ",".join(map(str, sorted(df.fold.iloc[rows].unique())))})
    print(f"source-country heads finished for {' + '.join(pair)}", flush=True)
    return valid, predictions, audit


def country_weight_stacks(df, pair_predictions, outer_heads, head_names, destinations):
    """Learn the two sets of NNLS weights for each destination on its seven source countries."""
    y = df.yield_t_ha.to_numpy()
    countries = df.country_iso3.to_numpy()
    tables, weights = [], []
    for dest in destinations:
        train, test = splits.country_split(df, dest)
        targets = rq3.make_targets(df, y, train)
        table = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].copy()
        table["y"] = y[test]
        for arm, kind in ARMS.items():
            rows, target = targets[kind]
            inside = np.full((len(df), len(head_names)), np.nan)
            for source in sorted(set(countries[train])):
                valid, preds, _ = pair_predictions[tuple(sorted((source, dest)))]
                take = countries[valid] == source
                inside[valid[take]] = preds[arm][take]
            if not np.isfinite(inside[rows]).all() or np.isfinite(inside[test]).any():
                raise ValueError("Incomplete or overlapping source-country stack folds")
            outside = outer_heads.loc[table.field_season_id, [name + kind for name in head_names]]
            if not np.isfinite(outside.to_numpy()).all():
                raise ValueError("Missing piece 31 head prediction for the destination")
            pred, w = models.stack(inside[rows], target[rows], outside.to_numpy())
            table[f"country_weights_{arm}"] = pred
            weights.extend({"destination": dest, "target": arm, "head": name, "weight": weight}
                           for name, weight in zip(head_names, w))
        tables.append(table)
    return pd.concat(tables).set_index("field_season_id").sort_index(), pd.DataFrame(weights)


def fit_country_weights(workers):
    df = data.load_fields()
    # A pair fit is reusable in both directions because the eligible village-seasons
    # and their feature means are nested inside countries.
    if (df.groupby("cell").country_iso3.nunique().max() != 1 or
            df.groupby("spatial_cluster").country_iso3.nunique().max() != 1):
        raise ValueError("A village-season or spatial component crosses a country boundary")
    inputs, centred = rq3.picture_inputs(df)
    names = list(inputs)
    arms = [name + kind for name in names for kind in ARMS.values()]
    final = transfer.read_predictions(MAIN, columns=["field_season_id", "fold", "arm", "p"],
                                      filters=[("run", "==", "new"), ("setting", "==", "country"),
                                               ("arm", "in", arms)])
    country = df.set_index("field_season_id").country_iso3
    if not final.fold.eq(final.field_season_id.map(country)).all():
        raise ValueError("A piece 31 head came from a different destination holdout")
    final = final.pivot(index="field_season_id", columns="arm", values="p")
    pairs = [pair for pair in combinations(sorted(df.country_iso3.unique()), 2)
             if any(c in rq3.HELD for c in pair)]
    predict = partial(predict_source_pair, df, inputs, centred)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(pairs, pool.map(predict, pairs)))
    fields, weights = country_weight_stacks(df, results, final, names, rq3.HELD)
    audit = pd.DataFrame([row for _, _, group in results.values() for row in group])
    return add_predictions(fields, read_main(fields=fields)), weights, audit


def specifications():
    for key in ["spatial", "original"]:
        yield key, {"protocol": key}
    for j, alpha in enumerate(models.ALPHAS):
        yield f"spatial_{j}", {"weight_rule": "spatial", "alpha": alpha}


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


def score(table, procedures=None):
    procedures = list(specifications() if procedures is None else procedures)
    columns = [f"{key}_{arm}" for key, _ in procedures for arm in ARMS]
    by_survey = score_by_survey(table, columns)
    protocols, grid = [], []
    for name, measures in by_survey.items():
        for metric, arms in measures.items():
            primary = estimates(arms, "spatial")
            for key, info in procedures:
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
    parser.add_argument("--country-weights-only", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / "predictions.parquet"
    alternate = OUT / "country_weight_predictions.parquet"
    if not args.score_only and not MAIN.is_file():
        parser.error("run piece 31 before the tuning checks")
    if args.score_only and not alternate.is_file():
        parser.error("run this script with --country-weights-only to generate the source-country predictions first")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.country_weights_only:
        if not args.score_only:
            fields = fit(args.workers)
            add_predictions(fields, read_main(fields=fields)).to_parquet(file)
        with threadpool_limits(limits=1):
            protocols, grid = score(transfer.read_predictions(file))
        protocols.to_csv(OUT / "protocols.csv", index=False)
        grid.to_csv(OUT / "fixed_lambda.csv", index=False)
    if not args.score_only:
        fields, weights, audit = fit_country_weights(args.workers)
        fields.to_parquet(alternate)
        weights.to_csv(OUT / "country_stack_weights.csv", index=False)
        audit.to_csv(OUT / "country_head_fits.csv", index=False)
        print("Saved source-country stack weights and field predictions", flush=True)
    procedures = [(key, {"protocol": key}) for key in ("spatial", "country_weights")]
    with threadpool_limits(limits=1):
        comparison, _ = score(transfer.read_predictions(alternate), procedures)
    comparison.to_csv(OUT / "country_weights.csv", index=False)


if __name__ == "__main__":
    main()
