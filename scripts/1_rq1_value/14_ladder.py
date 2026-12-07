"""14  The step-up ladder (RQ1): what does each kind of model add to a model that knows the place and the year?

One ladder. Each step adds members to the stack of the step before:

    L0  place                          R1   the mean yield of the 10 nearest training fields
                                       D    the mean yield of the training fields of the same district
    L1  + year                         RG   the mean yield of the training fields of the same region
                                       SY   ... of the same season
                                       R1S  ... of the 10 nearest training fields of the same season
    L2  + spectral features            A1   Ridge on 10 season numbers (peak and mean of 5 vegetation indices)
                                       M    Ridge on the monthly table (10 bands and 5 indices x 12 months)
                                       G    boosted trees on the monthly table
    L3  + frozen foundation models     P GL GB OE AE TS MK   a Ridge head on each stored vector (piece 12)
    L4  + fine-tuned foundation model  PF   Presto after training all its layers on our yields (piece 13)

THE STACK of step k is the model of that step:

    yhat_i  =  w_0  +  sum over the members m of steps 0..k of   w_m * yhat_(i,m)          every w_m >= 0

The weights are learned by non-negative least squares (cropyield.models.stack) on predictions of the TRAIN fields
that each member made from a fit that did not see them (the same spatial folds; all cross-fold field pairs
are more than 2 km apart). So a
member gets weight only for what it adds out of sample, and no test yield is used. A member that a data set
does not have (D, MK) is left out there.

THE COMBINER (the last step): the same members and the same inner predictions as L4, but another function in
place of the weighted sum:
    NNLS  the weighted sum above (= L4)
    OLS   a weighted sum with free weights (they may be negative)
    RF    a random forest on the member predictions
    GBT   boosted trees on the member predictions (the settings of cropyield.models.trees)
    MLP   a small neural net (one hidden layer of 16 units) on the standardised member predictions and the
          standardised yield, with a strong weight penalty and early stopping on a fifth of the train fields;
          the mean of 5 seeds
The settings of RF, GBT and MLP were fixed before the full run. One change was made after a
smoke test on the smallest data set (Malawi 2023, about 150 train fields): a first net with two hidden layers,
a weak penalty and no early stopping learned the train fields by heart (R2 about -10), so the net below is
smaller, has a strong penalty and stops early. The full run was made once, with these settings.

Split: all-year spatial folds 1–4 inside each data set, with more than 2 km between folds (piece 11).
Scores pool the four held-out folds. PF comes from piece 13's predictions.parquet and inner_predictions.parquet,
which must cover exactly the same development fields and folds. Every other member is fitted here.

Before scoring, reproduce.csv compares L0, L1 and L2 with S0, S0+ and S1+ from piece 11
and L3 with S7+ from piece 12. Their predictions should match to numerical precision.

SIDE CHECK (which frozen models carry rung L3?). Two of the seven are annual products of other groups (AE, TS):
they cover the calendar year. The other five were made from the months of the season. From the saved
predictions, two more stacks:   L3s = L2 and P, GL, GB, OE, MK        L3a = L2 and AE, TS

Reads the development fields and pictures, saved PF predictions and results of pieces 11 and 12.
The paper uses these results in tab_rq1 and the ladder figure.
Writes results/14_ladder/: predictions.parquet (test fields: members, steps, combiners), inner.parquet (the inner
predictions of the members), weights.csv, reproduce.csv, metrics.csv, steps.csv, pooled.csv, side_metrics.csv,
side_steps.csv, side_pooled.csv
Run from the repository folder:   python scripts/1_rq1_value/14_ladder.py      (about 1 hour, 5 processes)
                                  python scripts/1_rq1_value/14_ladder.py side (only the side check, from the saved files)
                                  python scripts/1_rq1_value/14_ladder.py --frozen-members (before piece 13 finishes)
"""
import hashlib
import importlib.util
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from cropyield import data, features, ladder, models, scores, splits
from cropyield.finetune_results import finish_derived, require_same_run, run_directory, source_of, write_receipt

OUT = Path("results/14_ladder")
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


def frozen_member_directory(df, inputs):
    """Key reusable per-fold fits to the actual survey rows, all member inputs, and fitted code."""
    digest = hashlib.sha256(data.FOLD_SHA256.encode())
    digest.update(pd.util.hash_pandas_object(df, index=False).to_numpy(dtype="<u8").tobytes())
    for name, matrix in sorted(inputs.items()):
        digest.update(name.encode())
        digest.update(memoryview(np.ascontiguousarray(matrix, dtype="<f8")).cast("B"))
    for path in [__file__, piece12.__file__, data.__file__, features.__file__, models.__file__, ladder.__file__, splits.__file__]:
        digest.update(hashlib.sha256(Path(path).read_bytes()).digest())
    digest.update(json.dumps([data.SOURCE_SHA256, np.__version__, pd.__version__,
                              scipy.__version__, sklearn.__version__]).encode())
    directory = OUT.parent / "12_foundation_models/frozen_only/members" / str(df.data_set.iloc[0]) / digest.hexdigest()
    if os.name == "nt":
        location = str(directory.resolve())
        if not location.startswith("\\\\?\\"):
            location = "UNC" + location[1:] if location.startswith("\\\\") else location
            directory = Path("\\\\?\\" + location)
    return directory


def cached_members(directory, k, df, y, ridge_inputs, train, test, *, prepare):
    """The pre-Presto check and the complete ladder can share exactly the same member fits."""
    path = directory / f"fold_{k}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if not np.array_equal(saved["train"], train) or not np.array_equal(saved["test"], test):
                raise ValueError(f"Frozen member checkpoint contains a different spatial split: {path}")
            names = saved["members"].tolist()
            return ({name: saved[f"outer_{name}"] for name in names},
                    {name: saved[f"inner_{name}"] for name in names})
    preds, inner = member_predictions(df, y, ridge_inputs, {"G": ridge_inputs["M"]}, train, test)
    if prepare:
        directory.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(f".{os.getpid()}.tmp")
        with pending.open("wb") as stream:
            np.savez_compressed(stream, train=train, test=test, members=np.array(list(preds)),
                                **{f"outer_{name}": values for name, values in preds.items()},
                                **{f"inner_{name}": values for name, values in inner.items()})
        pending.replace(path)
    return preds, inner


def fine_tuned(data_set, source=None):
    """The saved predictions of PF: {fold: id -> prediction} for the test fields and for the train fields."""
    source = run_directory(Path("results")) if source is None else source
    columns = ["fold", "field_season_id", "p"]
    source_of(source)
    pf = [("data_set", "==", data_set), ("arm", "==", "PF")]
    files = [(source / "predictions.parquet", pf), (source / "inner_predictions.parquet", pf + [("run", "==", "new")])]
    predictions = []
    for path, filters in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Supply the saved PF predictions or run piece 13.")
        table = pd.read_parquet(path, columns=columns, filters=filters)
        if (set(table.fold) != set(splits.OPEN_FOLDS) or table.duplicated(["fold", "field_season_id"]).any()
                or not np.isfinite(table.p).all()):
            raise ValueError(f"Incomplete or duplicate PF predictions for {data_set} in {path}")
        predictions.append({k: part.set_index("field_season_id").p for k, part in table.groupby("fold")})
    return predictions[0], predictions[1]


def align_fine_tuned(p, ids, data_set, fold):
    """Arrange the saved predictions in field order and require exactly this fold's field IDs."""
    if len(p) != len(ids) or not pd.Index(ids).isin(p.index).all():
        raise ValueError(f"PF field IDs differ from the expected split for {data_set}, fold {fold}")
    return p.loc[ids].to_numpy()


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

def one_data_set(data_set, finetune_run=None, frozen_only=False):
    """All members, steps and combiners of one data set, on its four development spatial folds."""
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
        inputs = {"A1": X_A1, "M": X_M, **X_vectors}
        directory = frozen_member_directory(df, inputs)
        if not frozen_only:
            pf_test, pf_inner = fine_tuned(data_set, finetune_run)

        tables, inner_tables, weights = [], [], []
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            preds, inner = cached_members(directory, k, df, y, inputs, train, test, prepare=frozen_only)
            # PF is not refitted here: read from the saved GPU run on these spatial folds.
            if not frozen_only:
                preds["PF"] = align_fine_tuned(pf_test[k], ids[test], data_set, k)
                inner["PF"] = np.full(len(df), np.nan)
                inner["PF"][train] = align_fine_tuned(pf_inner[k], ids[train], data_set, k)

            members = []
            # each rung's stack = all members up to that rung
            for step, _, new in (LADDER[:-1] if frozen_only else LADDER):  # the stack of each step
                members = members + new
                preds[step], w, P_inner, P_test = stack_of(members, preds, inner, y, train)
                weights += [{"data_set": data_set, "fold": k, "step": step, "member": m, "weight": value}
                            for m, value in w.items()]
            # P_inner/P_test come from the last rung (L4)
            if not frozen_only:
                for combiner in COMBINERS:                      # the members of L4, another function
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
        keys = ["data_set", "field_season_id", "fold"]
        held = pred.loc[pred.arm == step, [*keys, "p"]]
        old = pd.read_parquet(f"results/{source}/predictions.parquet", columns=[*keys, "p"],
                              filters=[("run", "==", "new"), ("arm", "==", twin),
                                       ("data_set", "in", held.data_set.unique().tolist())])
        both = held.merge(old, on=keys, how="outer", validate="one_to_one", indicator=True, suffixes=("", "_old"))
        if not both["_merge"].eq("both").all():
            raise ValueError(f"{source} does not contain this ladder's development fields and spatial folds.")
        lines.append({"step": step, "twin": f"{source} {twin}", "rows": len(both),
                      "largest_gap": float((both.p - both.p_old).abs().max())})
    return pd.DataFrame(lines)


def pooled(pred, pairs):
    """One number per pair over the nine data sets: the mean RMSE change of a against b, in %."""
    return pd.DataFrame([scores.pooled_effect(pred, a, b) for a, b in pairs])


SIDE = {"L3s": ["P", "GL", "GB", "OE", "MK"],              # made from the months of the season
        "L3a": ["AE", "TS"]}                               # annual products: the calendar year
SIDE_PAIRS = [("L3s", "L2"), ("L3a", "L2"), ("L3", "L3s"), ("L3", "L3a")]


def side_check(pred, inner, destination=None):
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
    destination = OUT if destination is None else destination
    scores.score_table(side).to_csv(destination / "side_metrics.csv", index=False)
    scores.paired_table(side, SIDE_PAIRS, family=len(data.SCORED)).to_csv(destination / "side_steps.csv", index=False)
    pooled(side, SIDE_PAIRS).to_csv(destination / "side_pooled.csv", index=False)


def frozen_members():
    """Compute the subset stacks while the separate GPU stage is still running."""
    root = OUT.parent / "12_foundation_models/frozen_only"
    step = root / "14_ladder"
    step.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as workers:
        found = list(workers.map(one_data_set, data.SCORED, repeat(None), repeat(True)))
    pred = pd.concat([f[0] for f in found], ignore_index=True)
    reproduction = reproduce(pred)
    if not np.isfinite(reproduction.largest_gap).all() or reproduction.largest_gap.max() > 1e-6:
        raise ValueError("The prepared frozen members disagree with the four rungs fitted by pieces 11 and 12")
    reproduction.to_csv(step / "reproduce.csv", index=False)
    with threadpool_limits(4):
        side_check(pred, pd.concat([f[1] for f in found], ignore_index=True), step)
    public = [step / name for name in ["side_metrics.csv", "side_steps.csv", "side_pooled.csv", "reproduce.csv"]]
    where = root / "receipts/where.json"
    if where.is_file():
        source = json.loads(where.read_text(encoding="utf-8"))
        for name in ("15_finetune_facts/agreement.csv", "15_finetune_facts/agreement_summary.csv"):
            p = root / name
            if (source.get("fold_sha256") != data.FOLD_SHA256 or source.get("database_sha256") != data.SOURCE_SHA256
                    or source.get("outputs", {}).get(name) != hashlib.sha256(p.read_bytes()).hexdigest()):
                raise ValueError(f"Frozen member agreement differs from its signed spatial run: {name}")
            public.append(p)
    signed = {"fold_protocol": data.FOLD_PROTOCOL, "fold_sha256": data.FOLD_SHA256, "database_sha256": data.SOURCE_SHA256,
              "outputs": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in public}}
    pending = root / f"members_source.{os.getpid()}.tmp"
    pending.write_text(json.dumps(signed, indent=2) + "\n", encoding="utf-8")
    pending.replace(root / "members_source.json")
    print("Published the frozen subset stacks in", root, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--frozen-members"]:
        frozen_members()
        sys.exit()
    if sys.argv[1:] == ["side"]:
        require_same_run(run_directory(Path("results")), OUT)
        with threadpool_limits(8):
            side_check(pd.read_parquet(OUT / "predictions.parquet"), pd.read_parquet(OUT / "inner.parquet"))
        print(pd.read_csv(OUT / "side_pooled.csv").round(3).to_string())
        sys.exit()
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 else data.SCORED
    OUT.mkdir(parents=True, exist_ok=True)
    finetune_run = run_directory(Path("results"))
    source = source_of(finetune_run)
    print("PF predictions from", finetune_run, flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as workers:
        found = list(workers.map(one_data_set, sorted(data_sets, key=lambda d: d != "kenya_oaf"),
                                 repeat(finetune_run)))   # Kenya first
    pred = pd.concat([f[0] for f in found], ignore_index=True)
    write_receipt(OUT)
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
    if set(data_sets) == set(data.SCORED):
        finish_derived(OUT, finetune_run, source)
    r2 = pd.read_csv(OUT / "metrics.csv").pivot(index="data_set", columns="arm", values="r2")
    print(r2[STEPS + COMBINERS].round(3).to_string())
    print(pd.read_csv(OUT / "pooled.csv").round(3).to_string())
