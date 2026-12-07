"""22  Where does the skill lie (RQ2)? The ladder of piece 14 and the wrong-year test of piece 21, scored once more.

Scores use saved development predictions. The two-cut and same-picture checks read development fields and pictures.

A. THE SPLIT OF EACH RUNG, OVER THE NINE DATA SETS. R2 = part between + part inside (cropyield.scores.split_r2).
   For each rung L0 ... L4: R2, the two parts, R2 between, R2 inside and the rank inside villages, as the mean
   of the 9 data sets with a 95 % interval. In each re-draw of villages we take the mean of the 9 data sets;
   data set i has its own re-draws (seed [SEED, i]). The same for the difference of two rungs.
   Per data set: part between minus part inside (is "mostly between" clear?), Holm over the 9 data sets.
B. LARGE VILLAGE-SEASONS ONLY. A village-season of one field is all "between". So A once more on the test
   fields of village-seasons with 3 or more fields.
C. THE WRONG YEAR, OVER THE NINE DATA SETS. The three ranks of piece 21 (this season's pictures, last
   season's pictures, the shuffle) as the mean of the 9 data sets, and their paired differences.
D. TWO CUTS OF ONE FIELD. The ceiling of piece 21 for the stacks of the ladder (L2 and L4).
E. THE SAME PICTURES. The share of fields whose team pictures match another field's pictures
   in the same village-season after rounding to six decimals. Identical inputs receive the same
   prediction from a given model that uses only those inputs.

Reads results/14_ladder/predictions.parquet and results/21_why/predictions.parquet.
The paper uses these results in tab_rq2, the split figure, tab_wrongyear and tab_ceiling.
Writes results/22_where/: pooled.csv, pooled_steps.csv, between_minus_inside.csv, wrong_year_pooled.csv,
ceiling.csv, same_pictures.csv
Run from the repository folder:   python scripts/2_rq2_where/22_where.py      (about 15 minutes)
"""
import importlib.util
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cropyield import data, scores
from cropyield.finetune_results import finish_derived, require_same_run, run_directory, source_of, write_receipt

OUT = Path("results/22_where")
STEPS = ["L0", "L1", "L2", "L3", "L4"]
PAIRS = [("L1", "L0"), ("L2", "L1"), ("L3", "L2"), ("L4", "L3"), ("L4", "L1"), ("L4", "L2")]
SCORES = ["r2", "s", "part_between", "part_inside", "between_minus_inside", "r2_between", "r2_inside", "rank_inside"]
SCOPES = {"all fields": False, "village-seasons of 3 or more": True}
WRONG_YEAR_PAIRS = [("true", "wrong"), ("wrong", "shuffle"), ("true", "shuffle")]


def load(name, path):
    """Load a script as a module (its name starts with a number)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def by_name(pred):
    """(place in name order, data set, its rows): the place gives the data set its own re-draws."""
    return [(index, data_set, part) for index, (data_set, part) in
            enumerate(sorted(pred.groupby("data_set"), key=lambda item: item[0]))]


def line(values):
    """The value on the data as it is (re-draw 0) and its 95 % interval."""
    low, high = scores.interval(values)
    return {"value": float(values[0]), "low": low, "high": high}


# ---------------------------------------------------------------- A, B. the split

def split_in_draws(pred, arms, large_only=False, draws=scores.DRAWS):
    """found[data set][arm][score] = the score in each re-draw of villages; sizes[data set] = fields and cells.
    `large_only`: only the fields of village-seasons with 3 or more test fields.
    A model with no order inside villages has rank 0."""
    found, sizes = {}, {}
    for index, data_set, part in by_name(pred):
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        if large_only:
            keep = scores.cell_size(meta.cell.to_numpy()) >= scores.MIN_CELL
            wide, meta = wide[keep], meta[keep]
        y, cells = meta.y.to_numpy(), meta.cell.to_numpy()
        # each data set has its own seed, so the mean of 9 has independent draws
        W = scores.village_draws(meta.village.to_numpy(), draws, seed=[scores.SEED, index])
        found[data_set] = {}
        for arm in arms:
            p = wide[arm].to_numpy()
            drawn = scores.scores_in_draws(y, p, cells, W)
            # no order inside villages (e.g. place models) counts as rank 0
            drawn["rank_inside"] = np.nan_to_num(scores.rank_inside_in_draws(y, p, cells, W), nan=0.0)
            drawn["between_minus_inside"] = drawn["part_between"] - drawn["part_inside"]
            found[data_set][arm] = drawn
        sizes[data_set] = {"fields": len(y), "cells": len(set(cells))}
    return found, sizes


def mean_of_data_sets(found, arm, score):
    """In each re-draw: the mean of the data sets."""
    return np.mean([found[data_set][arm][score] for data_set in found], axis=0)


def pooled_table(found, arms):
    """One line per rung and score: the mean of the data sets with its interval."""
    return pd.DataFrame([{"arm": arm, "score": score, **line(mean_of_data_sets(found, arm, score))}
                         for arm in arms for score in SCORES])


def pooled_steps(found, pairs):
    """Rung a minus rung b, the mean of the data sets, on the same re-draws."""
    lines = []
    for a, b in pairs:
        for score in SCORES:
            difference = mean_of_data_sets(found, a, score) - mean_of_data_sets(found, b, score)
            lines.append({"a": a, "b": b, "score": score, **line(difference), "p": scores.p_value(difference)})
    return pd.DataFrame(lines)


def between_minus_inside(found, sizes, arms):
    """Per data set and rung: the two parts of R2 and their difference, with Holm's p over the data sets.
    The last line of each rung ("pooled") is the mean of the data sets."""
    lines = []
    for arm in arms:
        block = []
        for data_set in found:
            drawn = found[data_set][arm]
            difference = drawn["between_minus_inside"]
            block.append({"data_set": data_set, "arm": arm, **sizes[data_set], "s": float(drawn["s"][0]),
                          "part_between": float(drawn["part_between"][0]),
                          "part_inside": float(drawn["part_inside"][0]),
                          **line(difference), "p": scores.p_value(difference)})
        for row, p_holm in zip(block, scores.holm([row["p"] for row in block])):
            row["p_holm"] = float(p_holm)
        difference = mean_of_data_sets(found, arm, "between_minus_inside")
        block.append({"data_set": "pooled", "arm": arm, "s": float(mean_of_data_sets(found, arm, "s")[0]),
                      "part_between": float(mean_of_data_sets(found, arm, "part_between")[0]),
                      "part_inside": float(mean_of_data_sets(found, arm, "part_inside")[0]),
                      **line(difference), "p": scores.p_value(difference)})
        lines += block
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- C. the wrong year

def wrong_year_in_draws(pred, draws=scores.DRAWS):
    """found[model][data set] = the ranks inside villages of "true", "wrong" and "shuffle" in each re-draw.
    `pred` = the predictions of piece 21 (run "new"). The shuffle = the mean of its deals, in each re-draw."""
    found = {}
    shuffles = [column for column in pred.columns if column.startswith("p_shuffle_")]
    for model, of_model in pred.groupby("model", sort=False):
        found[model] = {}
        for index, data_set, part in by_name(of_model):
            part = part.sort_values("field_season_id")
            y, cells = part.y.to_numpy(), part.cell.to_numpy(dtype=object)
            W = scores.village_draws(part.village.to_numpy(dtype=object), draws, seed=[scores.SEED, index])
            rank = {column: np.nan_to_num(scores.rank_inside_in_draws(y, part[column].to_numpy(), cells, W), nan=0.0)
                    for column in ["p_true", "p_wrong", *shuffles]}
            found[model][data_set] = {"true": rank["p_true"], "wrong": rank["p_wrong"],
                                      "shuffle": np.mean([rank[column] for column in shuffles], axis=0)}
    return found


def wrong_year_pooled(found):
    """Per model: the three ranks and their paired differences, as the mean of the data sets."""
    lines = []
    for model, of_model in found.items():
        mean = {name: np.mean([ranks[name] for ranks in of_model.values()], axis=0)
                for name in ["true", "wrong", "shuffle"]}
        for name, values in mean.items():
            lines.append({"model": model, "what": name, "data_sets": len(of_model), **line(values), "p": np.nan})
        for a, b in WRONG_YEAR_PAIRS:
            difference = mean[a] - mean[b]
            lines.append({"model": model, "what": f"{a} - {b}", "data_sets": len(of_model), **line(difference),
                          "p": scores.p_value(difference)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- E. the same pictures

def read_wrong_year(path, fields):
    """Verify the matched cohorts and fold IDs before reading the outcomes used for the pooled control."""
    keys = ["field_season_id", "data_set", "fold"]
    rows = pd.read_parquet(path, columns=[*keys, "model"], filters=[("run", "==", "new")])
    observed = pd.MultiIndex.from_frame(rows.loc[rows.model == "M", keys])
    trees = pd.MultiIndex.from_frame(rows.loc[rows.model == "G", keys])
    development = pd.MultiIndex.from_frame(fields[keys])
    if (set(rows.data_set) != set(data.SCORED) or not observed.is_unique or not trees.is_unique
            or not observed.symmetric_difference(trees).empty or not observed.difference(development).empty):
        raise ValueError("The matched wrong-year predictions have different development field or spatial fold keys.")
    return pd.read_parquet(path, filters=[("run", "==", "new")])


def same_pictures(fields, pictures):
    """Per data set: the share of fields whose pictures equal those of another field of their village-season.
    A field with no picture at all is no twin."""
    X = pictures.reindex(fields.field_season_id)
    key = pd.util.hash_pandas_object(X.round(6).fillna(-999), index=False).to_numpy()
    twin = fields.assign(key=key).groupby(["cell", "key"]).field_season_id.transform("size").to_numpy() > 1
    twin = twin & X.notna().any(axis=1).to_numpy()
    table = pd.DataFrame({"data_set": fields.data_set.to_numpy(), "twin": twin})
    return table.groupby("data_set").twin.agg(fields="size", twins="sum", share="mean").reset_index()


def frozen_agreement(scored, path):
    """The held-out frozen and spectral heads in 12 are already available before PF finishes."""
    facts = load("piece15", "scripts/1_rq1_value/15_finetune_facts.py")
    members = facts.SPECTRAL + facts.FROZEN
    keys = ["data_set", "field_season_id", "fold"]
    stored = pd.read_parquet(path, columns=[*keys, "arm", "p"],
                             filters=[("run", "==", "new"), ("arm", "in", members)])
    if stored.duplicated([*keys, "arm"]).any() or not np.isfinite(stored.p).all():
        raise ValueError("A frozen member has missing or duplicate predictions")
    observed = stored.merge(scored[[*keys, "cell"]], on=keys, validate="many_to_one")
    sizes = scored.groupby("data_set").size()
    counts = observed.groupby(["data_set", "arm"]).size().reset_index(name="fields")
    if (len(observed) != len(stored) or not counts.fields.eq(counts.data_set.map(sizes)).all()
            or set(observed.loc[observed.arm == "M", "data_set"]) != set(sizes.index)):
        raise ValueError("A frozen member has incomplete or unexpected spatial field/fold coverage")
    pairs = facts.agreement(observed, members)
    return pairs, facts.agreement_summary(pairs)


def publish_frozen_index(root, context):
    """Include each finished group's signature, even when two groups finish at the same time."""
    def completed_groups():
        groups = {}
        for file in (root / "receipts").glob("*.json"):
            info = json.loads(file.read_text(encoding="utf-8"))
            if all(info.get(k) == v for k, v in context.items()):
                groups[file.stem] = {k: info[k] for k in ("rungs", "inputs", "outputs")}
        return groups

    groups = completed_groups()
    pending = root / f"fold_receipt.{os.getpid()}.tmp"
    while True:
        pending.write_text(json.dumps({**context, "groups": groups}, indent=2) + "\n", encoding="utf-8")
        pending.replace(root / "fold_receipt.json")
        latest = completed_groups()
        if groups == latest:
            return
        groups = latest


def frozen_report(group, spectral_only=False):
    """Publish separately signed results that do not depend on fine-tuning, using the same score functions."""
    results = OUT.parent
    root = results / ("11_first_ladder/spectral_only" if spectral_only else "12_foundation_models/frozen_only")
    root.mkdir(parents=True, exist_ok=True)
    fields = data.load_fields()
    scored = fields.loc[fields.data_set.isin(data.SCORED)].copy()
    rungs = {"S0": "L0", "S0+": "L1", "S1+": "L2"}
    parts = [(results / "11_first_ladder/predictions.parquet", list(rungs))]
    if not spectral_only:
        rungs["S7+"] = "L3"
        parts.append((results / "12_foundation_models/predictions.parquet", ["S7+"]))
    arms = list(rungs.values())
    pairs = list(zip(arms[1:], arms[:-1]))
    tables, inputs = {}, []
    p21 = load("piece21", "scripts/2_rq2_where/21_why.py")

    if group == "wrong_year":
        source = p21.wrong_year_source(data.SCORED)
        if not p21.complete_wrong_year(source):
            raise ValueError("Complete piece 21's matched wrong-year control on these spatial folds first.")
        path = results / "21_why/predictions.parquet"
        wrong = read_wrong_year(path, fields)
        tables["22_where/wrong_year_pooled.csv"] = wrong_year_pooled(wrong_year_in_draws(wrong))
        inputs = [path, results / "21_why/wrong_year_source.json", results / "21_why/wrong_year.csv",
                  results / "21_why/pairs.csv"]
    else:
        keys = ["data_set", "field_season_id", "fold"]
        expected = pd.MultiIndex.from_frame(scored[keys])
        predictions = []
        for path, names in parts:
            stored = pd.read_parquet(path, columns=[*keys, "arm", "p"], filters=[("run", "==", "new"), ("arm", "in", names)])
            for name in names:
                observed = pd.MultiIndex.from_frame(stored.loc[stored.arm == name, keys])
                if not observed.is_unique or not expected.symmetric_difference(observed).empty:
                    raise ValueError(f"{path}: {name} does not exactly cover the scored development fields and folds")
            predictions.append(stored)
            inputs.append(path)
        pred = pd.concat(predictions, ignore_index=True)
        pred["arm"] = pred.arm.map(rungs)
        if not np.isfinite(pred.p).all():
            raise ValueError("A frozen ladder member has a missing prediction")
        meta = scored[[*keys, "village", "cell", "yield_t_ha"]].rename(columns={"yield_t_ha": "y"})
        pred = pred.merge(meta, on=keys, validate="many_to_one")
        if group == "ladder":
            # The methods table also cites standalone heads from each fitted stage.
            inputs.extend(path.with_name("metrics.csv") for path, _ in parts)
            tables["14_ladder/metrics.csv"] = scores.score_table(pred)
            tables["14_ladder/steps.csv"] = scores.paired_table(pred, pairs, family=len(data.SCORED))
            tables["14_ladder/pooled.csv"] = pd.DataFrame([scores.pooled_effect(pred, a, b) for a, b in pairs])
        elif group == "where":
            pooled, steps, between = [], [], []
            for scope, large_only in SCOPES.items():
                found, sizes = split_in_draws(pred, arms, large_only)
                pooled.append(pooled_table(found, arms).assign(scope=scope))
                steps.append(pooled_steps(found, pairs).assign(scope=scope))
                between.append(between_minus_inside(found, sizes, arms).assign(scope=scope))
            tables["22_where/pooled.csv"] = pd.concat(pooled, ignore_index=True)
            tables["22_where/pooled_steps.csv"] = pd.concat(steps, ignore_index=True)
            tables["22_where/between_minus_inside.csv"] = pd.concat(between, ignore_index=True)
            stacks = {arm: pred[pred.arm == arm].set_index("field_season_id").p for arm in arms if arm in ["L2", "L3"]}
            tables["22_where/ceiling.csv"] = p21.ceiling(fields, stacks)
            tables["22_where/same_pictures.csv"] = same_pictures(scored, data.load_pictures())
            if not spectral_only:
                agreement, summary = frozen_agreement(scored, results / "12_foundation_models/predictions.parquet")
                tables["15_finetune_facts/agreement.csv"] = agreement
                tables["15_finetune_facts/agreement_summary.csv"] = summary
        else:
            raise ValueError("Expected ladder, where or wrong_year")

    def sha(path):
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    metadata = {"rungs": arms if group != "wrong_year" else [], "inputs": {p.as_posix(): sha(p) for p in inputs}, "outputs": {}}
    for name, table in tables.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        table.to_csv(temporary, index=False)
        temporary.replace(path)
        metadata["outputs"][name] = sha(path)
    # The groups can be computed separately. Publish each group's receipt atomically before refreshing the index.
    meta_dir = root / "receipts"
    meta_dir.mkdir(exist_ok=True)
    context = {"fold_protocol": data.FOLD_PROTOCOL, "fold_sha256": data.FOLD_SHA256, "database_sha256": data.SOURCE_SHA256}
    interim = meta_dir / f"{group}.{os.getpid()}.tmp"
    interim.write_text(json.dumps({**context, **metadata}, indent=2) + "\n", encoding="utf-8")
    interim.replace(meta_dir / f"{group}.json")
    publish_frozen_index(root, context)
    print(f"Published {group} on {data.FOLD_SHA256[:12]} in {root}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] in (["--frozen-only"], ["--spectral-only"]):
        with threadpool_limits(2):
            for group in sys.argv[2:] or ["ladder", "where", "wrong_year"]:
                frozen_report(group, spectral_only=sys.argv[1] == "--spectral-only")
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    run = run_directory(OUT.parent)
    require_same_run(run, OUT.parent / "14_ladder")
    source = source_of(run)
    ladder = pd.read_parquet("results/14_ladder/predictions.parquet")
    ladder = ladder[ladder.arm.isin(STEPS)]

    with threadpool_limits(8):
        pooled, steps, parts = [], [], []
        for scope, large_only in SCOPES.items():
            found, sizes = split_in_draws(ladder, STEPS, large_only)
            pooled.append(pooled_table(found, STEPS).assign(scope=scope))
            steps.append(pooled_steps(found, PAIRS).assign(scope=scope))
            parts.append(between_minus_inside(found, sizes, STEPS).assign(scope=scope))
            print(scope, "done")
        write_receipt(OUT)
        pd.concat(pooled, ignore_index=True).to_csv(OUT / "pooled.csv", index=False)
        pd.concat(steps, ignore_index=True).to_csv(OUT / "pooled_steps.csv", index=False)
        pd.concat(parts, ignore_index=True).to_csv(OUT / "between_minus_inside.csv", index=False)

        fields = data.load_fields()
        wrong = read_wrong_year("results/21_why/predictions.parquet", fields)
        wrong_year_pooled(wrong_year_in_draws(wrong)).to_csv(OUT / "wrong_year_pooled.csv", index=False)
        stacks = {arm: ladder[ladder.arm == arm].set_index("field_season_id").p for arm in ["L2", "L4"]}
        load("piece21", "scripts/2_rq2_where/21_why.py").ceiling(fields, stacks).to_csv(OUT / "ceiling.csv", index=False)

        scored = fields[fields.data_set.isin(data.SCORED)].reset_index(drop=True)
        same_pictures(scored, data.load_pictures()).to_csv(OUT / "same_pictures.csv", index=False)
    require_same_run(run, OUT.parent / "14_ladder")
    finish_derived(OUT, run, source)

    table = pd.read_csv(OUT / "pooled.csv")
    print(table[table.scope == "all fields"].pivot(index="arm", columns="score", values="value").round(3).to_string())
    print(pd.read_csv(OUT / "wrong_year_pooled.csv").round(3).to_string())
    print(pd.read_csv(OUT / "ceiling.csv")[["data_set", "scope", "arm", "reliability", "r2", "share"]].round(3).to_string())
    print(pd.read_csv(OUT / "same_pictures.csv").round(3).to_string())
