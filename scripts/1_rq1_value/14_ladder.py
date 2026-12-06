"""14 - Step-up ladder (RQ1): what does each kind of model add?

Rungs (each stack adds members to the rung below):
  L0 place          R1, D
  L1 + year         RG, SY, R1S
  L2 + spectral     A1, M, G
  L3 + frozen FM    P, GL, GB, OE, AE, TS, MK
  L4 + fine-tuned   PF  (read from the saved GPU run of piece 13)
Stack weights: non-negative least squares on inner-fold predictions.
Combiners (OLS, RF, GBT, MLP) replace the weighted sum on the L4 members.
Their settings were fixed after one smoke test on Malawi 2023 (Appendix D).
Side check: L3 with only season-made models (L3s) or only annual products (L3a).
Start-up check: L0-L2 must equal S0, S0+, S1+ of piece 11; L3 must equal S7+ of 12.

In:  data file, team pictures, results/13_finetune_gpu_run/parts, results of 11 and 12
Out: results/14_ladder/ - predictions, inner, weights, reproduce, metrics, steps,
     pooled, side_metrics, side_steps, side_pooled   (Table 5, Figure 3)
Run: python scripts/1_rq1_value/14_ladder.py         (~1 h)
     python scripts/1_rq1_value/14_ladder.py side    (side check only)
"""
import importlib.util
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from cropyield import data, features, ladder, models, scores, splits

OUT = Path("results/14_ladder")
PARTS = Path("results/13_finetune_gpu_run/parts")     # the saved run of piece 13
LADDER = [("L0", "place", ["R1", "D"]),
          ("L1", "+ year", ["RG", "SY", "R1S"]),
          ("L2", "+ spectral features", ["A1", "M", "G"]),
          ("L3", "+ frozen foundation models", ["P", "GL", "GB", "OE", "AE", "TS", "MK"]),
          ("L4", "+ fine-tuned foundation model", ["PF"])]
STEPS = [step for step, _, _ in LADDER]
MEMBERS = [member for _, _, members in LADDER for member in members]
COMBINERS = ["OLS", "RF", "GBT", "MLP"]                    # NNLS is L4 itself
MLP_SEEDS = [0, 1, 2, 3, 4]
PAIRS = ([(b, a) for a, b in zip(STEPS[:-1], STEPS[1:])]               # each step against the step before
         + [("L4", "L1"), ("L4", "L2")]                                # all satellite rungs, and all past spectral
         + [(combiner, "L4") for combiner in COMBINERS]
         + [("PF", "P"), ("PF", "M"), ("GL", "M"), ("M", "R1")])        # single members
WORKERS = 5


def load_module(name, path):
    """Load a script as a module (its name starts with a number)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


piece12 = load_module("piece12", "scripts/1_rq1_value/12_foundation_models.py")     # which vectors count in a data set


# ---------------------------------------------------------------- the members

def member_predictions(df, y, ridge_inputs, tree_inputs, train, test):
    """Each member's predictions of the test rows, and of the train rows from fits on the inner folds
    (the same two loops as cropyield.ladder.run_folds and cropyield.ladder.add_stacks)."""
    preds = ladder.single_models(df, y, ridge_inputs, tree_inputs, train, test)
    inner = {name: np.full(len(df), np.nan) for name in preds}
    for inner_train, inner_test in splits.inner_folds(df, train):
        found = ladder.single_models(df, y, ridge_inputs, tree_inputs, inner_train, inner_test)
        for name, p in found.items():
            inner[name][inner_test] = p
    return preds, inner


def fine_tuned(data_set):
    """The saved predictions of PF: {fold: id -> prediction} for the test fields and for the train fields."""
    outer = pd.read_parquet(PARTS / f"{data_set}__PF__outer.parquet")
    inner = pd.read_parquet(PARTS / f"{data_set}__PF__inner.parquet")
    by_fold = lambda table: {k: part.set_index("field_season_id").p for k, part in table.groupby("fold")}
    return by_fold(outer), by_fold(inner)


# ---------------------------------------------------------------- the stack and the combiners

def stack_of(members, preds, inner, y, train):
    """The stack of the members that this data set has: (test predictions, {member: weight})."""
    have = [m for m in members if m in preds and np.isfinite(inner[m][train]).all()]
    P_inner = np.column_stack([inner[m][train] for m in have])
    P_test = np.column_stack([preds[m] for m in have])
    p, w = models.stack(P_inner, y[train], P_test)
    return p, dict(zip(have, w)), P_inner, P_test


def combine(name, P_inner, y_train, P_test):
    """Another function of the same member predictions, in place of the weighted sum."""
    if name == "OLS":
        ones = lambda P: np.column_stack([np.ones(len(P)), P])
        return ones(P_test) @ np.linalg.lstsq(ones(P_inner), y_train, rcond=None)[0]
    if name == "RF":
        forest = RandomForestRegressor(n_estimators=500, min_samples_leaf=20, max_features=0.5,
                                       random_state=models.SEED, n_jobs=1)
        return forest.fit(P_inner, y_train).predict(P_test)
    if name == "GBT":
        return models.trees(P_inner, y_train, P_test)
    mean, sd = P_inner.mean(axis=0), P_inner.std(axis=0)
    sd[sd == 0] = 1.0
    A, B = (P_inner - mean) / sd, (P_test - mean) / sd
    y_mean, y_sd = y_train.mean(), y_train.std()
    with warnings.catch_warnings():                          # a net that stops at max_iter warns
        warnings.simplefilter("ignore")
        nets = [MLPRegressor(hidden_layer_sizes=(16,), alpha=1.0, learning_rate_init=1e-3, max_iter=2000,
                             early_stopping=True, validation_fraction=0.2, n_iter_no_change=20,
                             random_state=seed).fit(A, (y_train - y_mean) / y_sd).predict(B) for seed in MLP_SEEDS]
    return np.mean(nets, axis=0) * y_sd + y_mean


# ---------------------------------------------------------------- one data set

def one_data_set(data_set):
    """All members, steps and combiners of one data set, on its four village folds."""
    with threadpool_limits(4 if data_set == "kenya_oaf" else 2):
        fields = data.load_fields()
        here = (fields.data_set == data_set).to_numpy()
        df = fields[here].reset_index(drop=True)
        y, ids = df.yield_t_ha.to_numpy(), df.field_season_id.to_numpy()
        M = features.monthly_table(data.load_pictures())
        X_M = M.reindex(ids).to_numpy()
        X_A1 = features.season_table(M).reindex(ids).to_numpy()
        vectors = {name: data.load_vectors(name, fields.field_season_id) for name in data.VECTOR_TABLES}
        X_vectors, _ = piece12.vector_inputs(vectors, here, df)
        pf_test, pf_inner = fine_tuned(data_set)

        tables, inner_tables, weights = [], [], []
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            preds, inner = member_predictions(df, y, {"A1": X_A1, "M": X_M, **X_vectors}, {"G": X_M}, train, test)
            # PF is not refitted here: read from the saved GPU run
            preds["PF"] = pf_test[k].reindex(ids[test]).to_numpy()
            inner["PF"] = np.full(len(df), np.nan)
            inner["PF"][train] = pf_inner[k].reindex(ids[train]).to_numpy()
            assert np.isfinite(preds["PF"]).all() and np.isfinite(inner["PF"][train]).all(), (data_set, k)

            members = []
            # each rung's stack = all members up to that rung
            for step, _, new in LADDER:                         # the stack of each step
                members = members + new
                preds[step], w, P_inner, P_test = stack_of(members, preds, inner, y, train)
                weights += [{"data_set": data_set, "fold": k, "step": step, "member": m, "weight": value}
                            for m, value in w.items()]
            # P_inner/P_test come from the last rung (L4)
            for combiner in COMBINERS:                          # the members of L4, another function
                preds[combiner] = combine(combiner, P_inner, y[train], P_test)

            meta = {"data_set": data_set, "fold": k}
            tables += [pd.DataFrame({"field_season_id": ids[test], **meta, "arm": arm, "y": y[test], "p": p,
                                     "village": df.village.to_numpy()[test], "cell": df.cell.to_numpy()[test]})
                       for arm, p in preds.items()]
            inner_tables += [pd.DataFrame({"field_season_id": ids[train], **meta, "arm": arm, "y": y[train],
                                           "p": inner[arm][train]}) for arm in inner]
            print(f"  {data_set} fold {k}: {len(train):,} train, {len(test):,} test", flush=True)
    return pd.concat(tables, ignore_index=True), pd.concat(inner_tables, ignore_index=True), pd.DataFrame(weights)


# ---------------------------------------------------------------- checks and scores

def reproduce(pred):
    """L0, L1, L2 against piece 11's S0, S0+, S1+, and L3 against piece 12's S7+."""
    lines = []
    for step, source, twin in [("L0", "11_first_ladder", "S0"), ("L1", "11_first_ladder", "S0+"),
                               ("L2", "11_first_ladder", "S1+"), ("L3", "12_foundation_models", "S7+")]:
        old = pd.read_parquet(f"results/{source}/predictions.parquet")
        old = old[(old.run == "new") & (old.arm == twin)][["data_set", "field_season_id", "p"]]
        both = pred[pred.arm == step].merge(old, on=["data_set", "field_season_id"], suffixes=("", "_old"))
        lines.append({"step": step, "twin": f"{source} {twin}", "rows": len(both),
                      "largest_gap": float((both.p - both.p_old).abs().max())})
    return pd.DataFrame(lines)


def pooled(pred, pairs):
    """One number per pair over the nine data sets: the mean RMSE change of a against b, in %."""
    return pd.DataFrame([scores.pooled_effect(pred, a, b) for a, b in pairs])


SIDE = {"L3s": ["P", "GL", "GB", "OE", "MK"],              # made from the months of the season
        "L3a": ["AE", "TS"]}                               # annual products: the calendar year
SIDE_PAIRS = [("L3s", "L2"), ("L3a", "L2"), ("L3", "L3s"), ("L3", "L3a")]


def side_check(pred, inner):
    """Rung L3 with a part of its members only, from the saved predictions (no member is fitted again)."""
    below = [m for _, _, members in LADDER[:3] for m in members]
    tables = [pred[pred.arm.isin(["L2", "L3"])]]
    for (data_set, k), test in pred.groupby(["data_set", "fold"], sort=False):
        train = inner[(inner.data_set == data_set) & (inner.fold == k)]
        P_test = test.pivot(index="field_season_id", columns="arm", values="p")
        P_inner = train.pivot(index="field_season_id", columns="arm", values="p")
        y_train = train.drop_duplicates("field_season_id").set_index("field_season_id").y.loc[P_inner.index]
        meta = test.drop_duplicates("field_season_id").set_index("field_season_id").loc[P_test.index]
        for arm, extra in SIDE.items():
            have = [m for m in below + extra if m in P_inner and P_inner[m].notna().all()]
            p, _ = models.stack(P_inner[have].to_numpy(), y_train.to_numpy(), P_test[have].to_numpy())
            tables.append(meta[["data_set", "fold", "y", "village", "cell"]].assign(arm=arm, p=p).reset_index())
    side = pd.concat(tables, ignore_index=True)
    scores.score_table(side).to_csv(OUT / "side_metrics.csv", index=False)
    scores.paired_table(side, SIDE_PAIRS, family=len(data.SCORED)).to_csv(OUT / "side_steps.csv", index=False)
    pooled(side, SIDE_PAIRS).to_csv(OUT / "side_pooled.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["side"]:
        with threadpool_limits(8):
            side_check(pd.read_parquet(OUT / "predictions.parquet"), pd.read_parquet(OUT / "inner.parquet"))
        print(pd.read_csv(OUT / "side_pooled.csv").round(3).to_string())
        sys.exit()
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 else data.SCORED
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as workers:
        found = list(workers.map(one_data_set, sorted(data_sets, key=lambda d: d != "kenya_oaf")))   # Kenya first
    pred = pd.concat([f[0] for f in found], ignore_index=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    pd.concat([f[1] for f in found], ignore_index=True).to_parquet(OUT / "inner.parquet", index=False)
    pd.concat([f[2] for f in found], ignore_index=True).to_csv(OUT / "weights.csv", index=False)

    # largest_gap should be ~0; otherwise pieces 11/12 and 14 disagree
    check = reproduce(pred)
    check.to_csv(OUT / "reproduce.csv", index=False)
    print(check.to_string())
    with threadpool_limits(8):
        scores.score_table(pred).to_csv(OUT / "metrics.csv", index=False)
        scores.paired_table(pred, PAIRS, family=len(data.SCORED)).to_csv(OUT / "steps.csv", index=False)
        pooled(pred, PAIRS).to_csv(OUT / "pooled.csv", index=False)
        side_check(pred, pd.read_parquet(OUT / "inner.parquet"))
    r2 = pd.read_csv(OUT / "metrics.csv").pivot(index="data_set", columns="arm", values="r2")
    print(r2[STEPS + COMBINERS].round(3).to_string())
    print(pd.read_csv(OUT / "pooled.csv").round(3).to_string())
