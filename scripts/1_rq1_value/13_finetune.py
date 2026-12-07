"""13  Fine-tuning (RQ1): does Presto, trained on our yields, beat the frozen Presto?

Main test: PF (Presto fine-tuned) against P0 (the frozen Presto with a Ridge head). Both get the same
pictures: 10 bands per calendar month, no position. Then: does PF add to the stack of place and simple
pictures (S1+PF against S1+), and does it beat Ridge on the monthly bands (PF against M)?
The network and one training run are in src/cropyield/finetune.py.

PF is trained on the same all-year spatial folds as every other ladder member.
Completed curves and per-seed fits are checkpointed for a restart on identical inputs.

For each data set, and for each test fold k = 1, 2, 3, 4:
    1. split:   test = the fields of fold k; train = the other development folds.
                Cross-fold fields are more than 2 km apart by construction.
    2. P0:      the head is a Ridge on the frozen vectors of the train fields; predict the test fields
    3. PF:      for each of the 12 settings and each inner fold of the train rows, train 40 epochs and
                record the validation error at epochs 0 through 40 (the curves). Take the setting and the
                number of epochs with the lowest mean error. Train again on all train rows with that
                choice, once per seed (3 seeds), and predict the test rows. PF = the mean of the 3.
    4. inner:   P0 and PF predict each train row from a fit holding out its inner fold (one level down).
                The stacks learn their weights on these predictions.
    5. stacks:  S1+ (place + simple pictures), S1+P0 = S1+ and P0, S1+PF = S1+ and PF
Then score the test rows of the 4 folds together.

The leak test: the same way with shuffled yields, with the base setting g01 and one seed only.
It flags a suspiciously high R2 or an inside-village rank far from zero.

Reads the development fields, their calendar-month pictures and the pretrained Presto weights.
Writes results/13_finetune/:
    predictions.parquet, shuffled_predictions.parquet, inner_predictions.parquet, curves.parquet,
    metrics.csv, paired.csv, seeds.csv, shuffle_flags.csv, choices.csv, chosen.csv,
    curves_summary.csv, best_per_setting.csv
Run from the repository folder with the Python that has torch (a GPU makes it fast):
    $env:PYTHONPATH = "src"
    python scripts/1_rq1_value/13_finetune.py
"""
import json
import hashlib
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from cropyield import data, features, finetune, ladder, models, scores, splits
from cropyield.finetune_results import current_source, write_receipt

OUT = Path("results/13_finetune")
S1PLUS = ladder.STACKS["S1+"]                   # R1 D RG SY R1S A1 M G
PAIRS = [("PF", "P0"), ("S1+PF", "S1+"), ("S1+P0", "S1+"), ("PF", "M"), ("P0", "M")]
SHOWN = ["M", "P0", "PF", "S1+", "S1+P0", "S1+PF"]


def network_arms(ds, train, test, names, seeds, memo, with_p0):
    """P0 and PF for one test fold: their predictions of the test rows, and of the train rows from fits
    on the inner folds (for the stacks). Also what each PF fit chose, and its curves."""
    n = len(ds["y"])
    preds, inner_preds, choices, lines = {}, {"PF": np.full(n, np.nan)}, [], []
    if with_p0:                                 # P0 = the network with no training step
        preds["P0"] = finetune.train_and_predict(ds, train, test, finetune.GRID["g01"], 0, seeds[0])
        inner_preds["P0"] = np.full(n, np.nan)
    preds["PF"], each, choice, found = finetune.fit(ds, train, test, names, seeds, memo)
    if len(seeds) > 1:
        preds.update({f"PF@{seed}": p for seed, p in each.items()})
    choices.append({"level": "outer", "inner": -1, **choice})
    lines += [{"level": "outer", **line} for line in found]
    # inner-fold predictions of P0/PF, used only to learn the stack weights
    for j, (inner_train, inner_test) in enumerate(splits.inner_folds(ds["df"], train)):
        if with_p0:
            inner_preds["P0"][inner_test] = finetune.train_and_predict(ds, inner_train, inner_test,
                                                                       finetune.GRID["g01"], 0, seeds[0])
        inner_preds["PF"][inner_test], _, choice, found = finetune.fit(ds, inner_train, inner_test, names, seeds,
                                                                       memo)
        choices.append({"level": "inner", "inner": j, **choice})
        lines += [{"level": f"inner {j}", **line} for line in found]
    return preds, inner_preds, choices, lines


def stacks(df, y, X_A1, X_M, train, test, network_test, network_inner):
    """M, the stack S1+, and S1+ with each network arm (S1+P0, S1+PF). The single models of piece 11 are
    fitted on the train rows, and on each inner fold for the stack weights."""
    ridge_inputs, tree_inputs = {"A1": X_A1, "M": X_M}, {"G": X_M}
    preds = ladder.single_models(df, y, ridge_inputs, tree_inputs, train, test)
    inner = {name: np.full(len(df), np.nan) for name in preds}
    for inner_train, inner_test in splits.inner_folds(df, train):
        for name, p in ladder.single_models(df, y, ridge_inputs, tree_inputs, inner_train, inner_test).items():
            inner[name][inner_test] = p
    preds, inner = {**preds, **network_test}, {**inner, **network_inner}
    out = {"M": preds["M"]}
    for stack, members in {"S1+": S1PLUS, **{f"S1+{arm}": S1PLUS + [arm] for arm in network_inner}}.items():
        have = [m for m in members if m in preds and np.isfinite(inner[m][train]).all()]   # D may be missing
        P_inner = np.column_stack([inner[m][train] for m in have])
        out[stack], _ = models.stack(P_inner, y[train], np.column_stack([preds[m] for m in have]))
    return out


def long_table(df, y, k, rows, preds):
    """One table row per field and model."""
    return pd.concat([pd.DataFrame({
        "field_season_id": df.field_season_id.to_numpy()[rows], "data_set": df.data_set.iloc[0], "fold": k,
        "arm": arm, "y": y[rows], "p": p, "village": df.village.to_numpy()[rows], "cell": df.cell.to_numpy()[rows]})
        for arm, p in preds.items()], ignore_index=True)


def curves_summary(curves):
    """The mean curve of each setting over the 12 curve runs that chose for an outer fit (4 folds x 3 inner
    folds). Their validation rows are inner folds of the train rows, never test rows."""
    outer = curves[curves.level == "outer"]
    return outer.groupby(["data_set", "arm", "config", "epoch"]).agg(
        train_loss=("train_loss", "mean"), val_mse=("val_mse", "mean"), val_r2=("val_r2", "mean"),
        runs=("val_mse", "size")).reset_index()


def best_per_setting(summary):
    """For each setting: the epoch with the lowest mean validation error, that error, and the error with
    no step (P0). against_base_percent = the error against the base setting g01, in %."""
    lines = []
    for (data_set, arm, config), part in summary.groupby(["data_set", "arm", "config"]):
        at = part.loc[part.val_mse.idxmin()]
        lines.append({"data_set": data_set, "arm": arm, "config": config, "varies": finetune.GRID[config]["varies"],
                      "best_epoch": int(at.epoch), "val_mse": at.val_mse,
                      "val_mse_no_step": part.val_mse[part.epoch == 0].iloc[0], "train_loss_there": at.train_loss,
                      "last_epoch": int(part.epoch.max())})
    table = pd.DataFrame(lines)
    base = table[table.config == "g01"].set_index(["data_set", "arm"]).val_mse
    table["against_base_percent"] = 100 * (table.val_mse / base.reindex(list(zip(table.data_set, table.arm))).to_numpy() - 1)
    table["at_the_cap"] = table.best_epoch == table.last_epoch
    return table


def chosen(choices):
    """How often each setting was chosen, per level; the median epochs; how often at the cap or with no step."""
    table = choices.groupby(["arm", "level", "config"]).agg(
        fits=("epochs", "size"), median_epochs=("epochs", "median"),
        at_the_cap=("epochs", lambda epochs: int((epochs == finetune.EPOCHS).sum())),
        no_step=("epochs", lambda epochs: int((epochs == 0).sum()))).reset_index()
    return table.sort_values(["arm", "level", "fits"], ascending=[True, True, False], kind="stable")


def seed_spread(metrics):
    """The lowest and highest score of the single seeds of PF, beside the score of their mean."""
    single = metrics[metrics.arm.str.startswith("PF@")]
    spread = single.groupby("data_set").agg(seeds=("rmse", "size"), rmse_lowest=("rmse", "min"),
                                            rmse_highest=("rmse", "max"), r2_lowest=("r2", "min"),
                                            r2_highest=("r2", "max")).reset_index()
    mean = metrics[metrics.arm == "PF"].set_index("data_set")
    spread.insert(1, "arm", "PF")
    spread["rmse_of_the_mean"] = mean.rmse.reindex(spread.data_set).to_numpy()
    spread["r2_of_the_mean"] = mean.r2.reindex(spread.data_set).to_numpy()
    return spread


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("surveys", nargs="?", help="comma-separated survey names (default: all scored surveys)")
    parser.add_argument("--checkpoints-only", action="store_true",
                        help="compute the same network fits for selected surveys without publishing partial tables")
    args = parser.parse_args()
    data_sets = args.surveys.split(",") if args.surveys else data.SCORED
    if len(set(data_sets)) != len(data_sets) or not set(data_sets).issubset(data.SCORED):
        parser.error("requested surveys must be unique names from the scored development surveys")
    fields = data.load_fields()
    if set(fields.fold.unique()) != set(splits.OPEN_FOLDS) or not fields.field_season_id.is_unique:
        raise ValueError("Presto requires each development field once, exclusively in spatial folds 1–4")
    pictures = data.load_pictures()
    M = features.monthly_table(pictures)
    A1 = features.season_table(M)
    torch.set_num_threads(2)

    tables, inner_tables, choices, curves = [], [], [], []
    with threadpool_limits(4):
        for data_set in sorted(data_sets, key=lambda name: int((fields.data_set == name).sum())):
            df = fields[fields.data_set == data_set].reset_index(drop=True)
            y = df.yield_t_ha.to_numpy()
            ds = finetune.data_set(df, y, pictures)         # network input and frozen vectors
            checkpoint = finetune.checkpoint_directory(OUT / "checkpoints", df, pictures, data.FOLD_SHA256)
            X_A1 = A1.reindex(df.field_season_id).to_numpy()
            X_M = M.reindex(df.field_season_id).to_numpy()
            for run in ["new", "shuffled"]:
                if run == "shuffled":                       # the leak test: g01 and one seed only
                    ds = {**ds, "y": ladder.shuffled(y)}
                target_hash = hashlib.sha256(np.asarray(ds["y"], dtype="<f8").tobytes()).hexdigest()[:16]
                ds["checkpoint_dir"] = checkpoint / f"{run}_{target_hash}"
                ds["head_cache"] = {}                        # the same train rows and targets give the same Ridge start
                print(f"  {data_set}: {len(df):,} development fields, {run}, folds {data.FOLD_SHA256[:12]}", flush=True)
                names, seeds = (list(finetune.GRID), finetune.SEEDS) if run == "new" else (["g01"], finetune.SEEDS[:1])
                memo = {}                                   # a curve run with the same rows is made once
                for k in splits.OPEN_FOLDS:
                    train, test = splits.village_split(df, k)
                    preds, inner_preds, chose, lines = network_arms(ds, train, test, names, seeds, memo, run == "new")
                    print(f"  {data_set} {run} fold {k}: {len(train):,} train, {len(test):,} test; PF chose "
                          f"{chose[0]['config']} at {chose[0]['epochs']} epochs", flush=True)
                    if args.checkpoints_only:
                        continue
                    preds.update(stacks(df, ds["y"], X_A1, X_M, train, test,
                                        {arm: preds[arm] for arm in inner_preds}, inner_preds))
                    suffix = "" if run == "new" else "_shuffled"
                    preds = {arm + suffix: p for arm, p in preds.items()}
                    tables.append(long_table(df, ds["y"], k, test, preds).assign(run=run))
                    for arm, p in inner_preds.items():
                        inner_tables.append(pd.DataFrame({"run": run, "data_set": data_set, "fold": k, "arm": arm + suffix,
                                                          "field_season_id": df.field_season_id.to_numpy()[train],
                                                          "p": p[train]}))
                    if run == "new":
                        choices += [{"data_set": data_set, "arm": "PF", "fold": k, **c} for c in chose]
                        curves += [{"data_set": data_set, "arm": "PF", "fold": k, **line} for line in lines]
    if args.checkpoints_only:
        sys.exit()
    pred = pd.concat(tables, ignore_index=True)
    new = pred[pred.run == "new"].drop(columns="run")
    shuffled = pred[pred.run == "shuffled"].drop(columns="run")
    choices = pd.DataFrame(choices).assign(best_per_config=lambda t: t.best_per_config.map(json.dumps))
    curves = pd.DataFrame(curves)

    OUT.mkdir(parents=True, exist_ok=True)
    write_receipt(OUT)
    new.to_parquet(OUT / "predictions.parquet", index=False)
    shuffled.to_parquet(OUT / "shuffled_predictions.parquet", index=False)
    pd.concat(inner_tables, ignore_index=True).to_parquet(OUT / "inner_predictions.parquet", index=False)
    curves.to_parquet(OUT / "curves.parquet", index=False)
    choices.to_csv(OUT / "choices.csv", index=False)
    chosen(choices).to_csv(OUT / "chosen.csv", index=False)
    summary = curves_summary(curves)
    summary.to_csv(OUT / "curves_summary.csv", index=False)
    best_per_setting(summary).to_csv(OUT / "best_per_setting.csv", index=False)
    metrics = scores.score_table(new)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    scores.paired_table(new[new.arm.isin(SHOWN)], PAIRS, family=len(data.SCORED)).to_csv(OUT / "paired.csv", index=False)
    seed_spread(metrics).to_csv(OUT / "seeds.csv", index=False)
    scores.shuffle_flags(scores.score_table(shuffled, draws=20)).to_csv(OUT / "shuffle_flags.csv", index=False)
    if sorted(data_sets) == sorted(data.SCORED):
        write_receipt(OUT, current_source(OUT))
    print(metrics[metrics.arm.isin(SHOWN)].pivot(index="data_set", columns="arm", values="r2").round(3))
