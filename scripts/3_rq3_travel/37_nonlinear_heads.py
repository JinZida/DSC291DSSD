"""37  Does the centred target also help non-linear heads? Boosted trees and neural nets on the Galileo-tiny vector.

Piece 33 explains the gain of a centred head for Ridge (one straight slope). Trees and nets can bend: a tonnes head
could learn "which country" and "which field" in different branches, so the gain might vanish. Or the centring may
also make the training data more alike across countries, which a flexible head needs even more. Test it.

Three heads for each family, all on GL (piece 33's cache; the targets are piece 31's, from the train rows only):
    T    GL as it is, target tonnes                            (all train rows)
    C    GL centred in its village-season, target centred      (train cells of 3+ fields, as piece 31's GLc)
    FE   GL as it is, target centred, and a loss that only     (the same rows as C)
         sees the inside-village differences of the head:
         loss = sum over cells, fields of ((f(x) - cell mean of f) - (y - cell mean of y))^2
         a non-linear "within" (fixed-effects) head: it does not need centred inputs
Families:
    GB   LightGBM (the same kind of model as XGBoost), 5 levels from weak to strong regularisation (fewer and
         smaller leaves, larger leaves, a larger L2 penalty, fewer columns per tree); FE uses a custom objective
         with the gradient (f - mean f) - y_centred and the Hessian 1 - 1/n_cell
    NN   a small neural net on the GPU (192 -> 256 -> 128 -> 1, GELU, dropout 0.2), AdamW full batch, 400 steps,
         5 levels of weight decay; the mean of 3 seeds; FE computes the cell means of f inside the loss
Settings:
    abroad   hold out one country (as piece 31). The level of each head is chosen on the inner village folds of the
             train rows (cropyield.splits.inner_folds) by the error on its own target; the full grid is kept as well
             (a sensitivity curve, not a choice)
    home     village folds 1-4 inside each data set, 2 km gap; the middle level only (no choice)
Scores as piece 33: the rank inside villages, 2,000 re-draws (grid: 500) of villages with seed [SEED, alphabetical
place of the data set], pooled = the mean over 9 data sets in each re-draw, paired C - T and FE - T.

Writes results/37_nonlinear_heads/: predictions.parquet, choices.csv, grid.csv, ranks.csv, pooled.csv, paired.csv
Run from the repository folder with the GPU Python (torch, lightgbm): first the four fits, then the scores:
    python scripts/3_rq3_travel/37_nonlinear_heads.py fit GB abroad      (and: fit GB home; CPU, about 1 hour)
    python scripts/3_rq3_travel/37_nonlinear_heads.py fit NN abroad      (and: fit NN home; GPU, about 1 hour)
    python scripts/3_rq3_travel/37_nonlinear_heads.py                    (scores; a few minutes)
"""
import importlib.util
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from cropyield import data, models, scores, splits

OUT = Path("results/37_nonlinear_heads")
CACHE = Path("results/33_why_centring/cache")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]
ALPHABET = sorted(data.SCORED)
LEVELS = [1, 2, 3, 4, 5]                    # 1 = weak regularisation ... 5 = strong
MIDDLE = 3
GB_LEVELS = {1: dict(num_leaves=63, min_child_samples=5, reg_lambda=0.0, colsample_bytree=1.0),
             2: dict(num_leaves=31, min_child_samples=20, reg_lambda=1.0, colsample_bytree=0.9),
             3: dict(num_leaves=15, min_child_samples=50, reg_lambda=10.0, colsample_bytree=0.8),
             4: dict(num_leaves=7, min_child_samples=100, reg_lambda=50.0, colsample_bytree=0.7),
             5: dict(num_leaves=3, min_child_samples=300, reg_lambda=200.0, colsample_bytree=0.5)}
GB_FIXED = dict(n_estimators=500, learning_rate=0.03, subsample=0.8, subsample_freq=1, random_state=models.SEED,
                n_jobs=8, verbose=-1)
NN_DECAY = {1: 1e-5, 2: 1e-3, 3: 1e-2, 4: 1e-1, 5: 1.0}
NN_SEEDS = [0, 1, 2]
NN_STEPS = 400
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


piece31 = load_module("piece31", "scripts/3_rq3_travel/31_targets.py")   # make_targets and long_table, as they are


# ---------------------------------------------------------------- boosted trees

def within_objective(cells):
    """LightGBM objective for the FE head: the error of each field's distance from its cell mean.
    The label is centred again over the rows it gets: in an inner fold a cell can arrive cut (the 2 km gap or a
    cell that spans folds), and then the label of piece 31 does not sum to 0 in it. The gradient below is exact for
    any label; a cell of 1 row gets gradient and Hessian 0."""
    code, _ = pd.factorize(cells)
    size = np.bincount(code)

    def objective(y, f):
        f_inside = f - (np.bincount(code, f) / size)[code]
        y_inside = y - (np.bincount(code, y) / size)[code]
        return f_inside - y_inside, 1.0 - 1.0 / size[code]
    return objective


def gb_fit(kind, level, X_train, target, cells, X_test):
    params = {**GB_FIXED, **GB_LEVELS[level]}
    if kind == "FE":
        params["objective"] = within_objective(cells)
    model = lgb.LGBMRegressor(**params).fit(X_train, target)
    return model.predict(X_test, raw_score=(kind == "FE"))


# ---------------------------------------------------------------- neural net

def nn_fit(kind, level, X_train, target, cells, X_test, seed):
    """One net, full batch. Inputs scaled as Ridge's (cropyield.models.prepare); the target scaled to spread 1."""
    torch.manual_seed(seed)
    A, B = models.prepare(X_train, X_test)
    scale = target.std() or 1.0
    shift = 0.0 if kind in ("C", "FE") else target.mean()
    xa = torch.tensor(A, dtype=torch.float32, device=DEVICE)
    xb = torch.tensor(B, dtype=torch.float32, device=DEVICE)
    t = torch.tensor((target - shift) / scale, dtype=torch.float32, device=DEVICE)
    net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(256, 128), torch.nn.GELU(), torch.nn.Dropout(0.2),
                              torch.nn.Linear(128, 1)).to(DEVICE)
    optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=NN_DECAY[level])
    if kind == "FE":
        code = torch.tensor(pd.factorize(cells)[0], device=DEVICE)
        size = torch.bincount(code).float()
    for _ in range(NN_STEPS):
        optimiser.zero_grad()
        f = net(xa).squeeze(1)
        if kind == "FE":
            f = f - (torch.zeros_like(size).index_add_(0, code, f) / size)[code]
        loss = torch.mean((f - t) ** 2)
        loss.backward()
        optimiser.step()
    net.eval()
    with torch.no_grad():
        return net(xb).squeeze(1).cpu().numpy() * scale + shift


def nn_mean(kind, level, X_train, target, cells, X_test, seeds):
    return np.mean([nn_fit(kind, level, X_train, target, cells, X_test, seed) for seed in seeds], axis=0)


# ---------------------------------------------------------------- one split

def inputs_and_target(kind, targets, X, Xw):
    """(rows that train, target, inputs) of one head."""
    if kind == "T":
        rows, target = targets[""]
        return rows, target, X
    rows, target = targets["c"]
    return rows, target, (Xw if kind == "C" else X)


def own_error(kind, y_true, p, cells):
    """The error a head is trained on: tonnes or centred error; FE = the error of the inside-village part."""
    if kind == "FE":
        p = p - scores.cell_mean(p, cells)
    return float(np.mean((p - y_true) ** 2))


def fit_family(family, kind, level, rows, target, inputs, cells, test, seeds):
    if family == "GB":
        return gb_fit(kind, level, inputs[rows], target[rows], cells[rows], inputs[test])
    return nn_mean(kind, level, inputs[rows], target[rows], cells[rows], inputs[test], seeds)


def choose_level(df, family, kind, rows, target, inputs, cells):
    """The level with the smallest error on the inner village folds of the train rows (one seed for nets)."""
    error = {level: 0.0 for level in LEVELS}
    for inner_train, inner_test in splits.inner_folds(df, rows):
        for level in LEVELS:
            p = fit_family(family, kind, level, inner_train, target, inputs, cells, inner_test, NN_SEEDS[:1])
            error[level] += own_error(kind, target[inner_test], p, cells[inner_test])
    return min(error, key=error.get), error


def abroad(df, y, X, Xw, family):
    cells = df.cell.to_numpy()
    tables, choices = [], []
    for country in HELD:
        train, test = splits.country_split(df, country)
        targets = piece31.make_targets(df, y, train)
        for family in [family]:
            for kind in ["T", "C", "FE"]:
                start = time.time()
                rows, target, inputs = inputs_and_target(kind, targets, X, Xw)
                best, error = choose_level(df, family, kind, rows, target, inputs, cells)
                choices.append({"country": country, "family": family, "kind": kind, "chosen": best,
                                **{f"inner_error_{level}": e for level, e in error.items()}})
                for level in LEVELS:
                    p = fit_family(family, kind, level, rows, target, inputs, cells, test, NN_SEEDS)
                    tables.append(piece31.long_table(df, y, test, {f"{family}{kind}": p}, "country", country)
                                  .assign(level=level, chosen=(level == best)))
                print(f"  abroad {country} {family}{kind}: level {best} ({time.time() - start:.0f} s)", flush=True)
    return tables, pd.DataFrame(choices)


def home(df, y, X, Xw, family):
    cells = df.cell.to_numpy()
    tables = []
    for data_set in data.SCORED:
        here = (df.data_set == data_set).to_numpy()
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            train, test = train[here[train]], test[here[test]]
            targets = piece31.make_targets(df, y, train)
            preds = {}
            for family in [family]:
                for kind in ["T", "C", "FE"]:
                    rows, target, inputs = inputs_and_target(kind, targets, X, Xw)
                    preds[f"{family}{kind}"] = fit_family(family, kind, MIDDLE, rows, target, inputs, cells, test,
                                                          NN_SEEDS)
            tables.append(piece31.long_table(df, y, test, preds, "village", k).assign(level=MIDDLE, chosen=True))
        print(f"  home {data_set} done", flush=True)
    return tables


# ---------------------------------------------------------------- scores

def draws_of(pred, setting, arm, draws):
    out = {}
    for data_set in data.SCORED:
        part = pred[(pred.setting == setting) & (pred.data_set == data_set) & (pred.arm == arm)]
        part = part.sort_values("field_season_id")
        W = scores.village_draws(part.village.to_numpy(), draws, seed=[scores.SEED, ALPHABET.index(data_set)])
        out[data_set] = scores.rank_inside_in_draws(part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy(), W)
    return out


def summary(values):
    low, high = scores.interval(values)
    return {"value": float(values[0]), "low": low, "high": high, "p": scores.p_value(values)}


def fit(family, part):
    """Fit one family in one setting (abroad or home) and save its predictions. The four fits can run at once:
    GB on the CPU, NN on the GPU."""
    fields = pd.read_parquet(CACHE / "fields.parquet")
    cache = np.load(CACHE / "gl.npz")
    X, Xw = cache["X"], cache["Xw"]
    y = fields.yield_t_ha.to_numpy()
    print("device", DEVICE, "family", family, part, flush=True)
    if part == "abroad":
        tables, choices = abroad(fields, y, X, Xw, family)
        choices.to_csv(OUT / f"choices_{family}.csv", index=False)
    else:
        tables = home(fields, y, X, Xw, family)
    pred = pd.concat(tables, ignore_index=True)
    pred[pred.data_set.isin(data.SCORED)].to_parquet(OUT / f"predictions_{family}_{part}.parquet", index=False)


if __name__ == "__main__":
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 3 and sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3])        # python scripts/3_rq3_travel/37_nonlinear_heads.py fit GB abroad   (NN, home)
        sys.exit()
    pred = pd.concat([pd.read_parquet(OUT / f"predictions_{family}_{part}.parquet")
                      for family in ["GB", "NN"] for part in ["abroad", "home"]], ignore_index=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    pd.concat([pd.read_csv(OUT / f"choices_{family}.csv") for family in ["GB", "NN"]]).to_csv(OUT / "choices.csv",
                                                                                              index=False)

    arms = sorted(pred.arm.unique())
    grid = []
    for arm in arms:                                  # abroad, every level: a sensitivity curve
        for level in LEVELS:
            drawn = draws_of(pred[pred.level == level], "country", arm, 500)
            grid.append({"arm": arm, "level": level, **summary(np.mean(list(drawn.values()), axis=0))})
    pd.DataFrame(grid).to_csv(OUT / "grid.csv", index=False)

    chosen = pred[pred.chosen]
    ranks, pooled, paired = [], [], []
    for setting in ["country", "village"]:
        drawn = {arm: draws_of(chosen, setting, arm, scores.DRAWS) for arm in arms}
        for arm in arms:
            for data_set in data.SCORED:
                ranks.append({"setting": setting, "data_set": data_set, "arm": arm, **summary(drawn[arm][data_set])})
            pooled.append({"setting": setting, "arm": arm,
                           **summary(np.mean([drawn[arm][d] for d in data.SCORED], axis=0))})
        for family in ["GB", "NN"]:
            for kind in ["C", "FE"]:
                a, b = family + kind, family + "T"
                differences = [drawn[a][d] - drawn[b][d] for d in data.SCORED]
                for data_set, difference in zip(data.SCORED, differences):
                    paired.append({"setting": setting, "data_set": data_set, "a": a, "b": b, **summary(difference)})
                paired.append({"setting": setting, "data_set": "pooled", "a": a, "b": b,
                               **summary(np.mean(differences, axis=0))})
    pd.DataFrame(ranks).to_csv(OUT / "ranks.csv", index=False)
    pd.DataFrame(pooled).to_csv(OUT / "pooled.csv", index=False)
    paired = pd.DataFrame(paired)
    for _, index in paired[paired.data_set != "pooled"].groupby(["setting", "a", "b"]).groups.items():
        paired.loc[index, "p_holm"] = scores.holm(paired.loc[index, "p"].to_numpy(), len(data.SCORED))
    paired.to_csv(OUT / "paired.csv", index=False)
    print(pd.DataFrame(pooled).round(3).to_string())
    print(pd.DataFrame(grid).round(3).to_string())
