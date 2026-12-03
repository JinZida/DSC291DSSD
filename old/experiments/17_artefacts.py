"""17  Artefact controls and variance components: is the gain of target "c" in a new country real?

THE CLAIM UNDER TEST (an outside advisor): inside a village, the link between the pictures and the yield is
the same in each country ("within-slope invariance"). So a head trained abroad on c (yield minus the mean of
its village-season) ranks the fields of a village as well as a head trained at home, while a head on tonnes
loses skill abroad (its weights also carry the slopes between villages and between countries). Piece 06 shows
an interaction (c - tonnes) abroad - (c - tonnes) at home of about +0.06 for A1, M and GL.

Before we read that as a fact about the land, three plain reasons must be ruled out:

(a) THE PENALTY. Each head chooses its Ridge penalty on inner folds by the error in tonnes (or in c). The error
    in tonnes is mostly the error between villages, so the tonnes head may choose a penalty that is bad for the
    order inside villages. Here: the rank inside villages along the FULL penalty path (crop.models.ALPHAS, 17
    values) for the heads of 06 (A1, GL; tonnes and c; abroad = setting "country", at home = "village"),
    the penalty each fit chose, and the best rank that any penalty reaches. The best penalty is chosen on the
    test fields: it is an upper bound, not a model.
(b) THE PREPARATION OF X. In 06 a c head sees X centred in the cells, filled with the median of the centred
    values, clipped to the percentiles of the centred values and scaled by the spread INSIDE cells; a tonnes head
    sees raw X, filled with the raw median, clipped and scaled by the TOTAL spread. Here both targets get ONE rule:
        fill:   an empty value gets the raw median of its column over the rows of the fit
        clip:   the raw 1st-99th percentile over the rows of the fit
        scale:  one divisor for both targets: the total spread over the rows of the fit ("tot")
        centre: for a c head, each column minus its cell mean (after fill, clip and scale; over all fields, as 06)
    "rows": a tonnes head on the rows of the c head (cells with 3 or more train fields), against c "tot": both
            heads then see the same rows, the same inner folds, the same fill, clip and divisor; only the target
            and the centring differ.
    "cmp":  complete rows only (no empty value in X at all; train and test), the "tot" rule. Its references
            "06cmp" are the 06 predictions scored on the same complete test rows.
    Plus the share of empty values per input and data set.
(c) THE DATA. One-way random-effects ANOVA on the cells (unbalanced) per data set:
        tau^2 = (MSB - MSW) / n0  (between cells),  sigma_W^2 = MSW  (inside cells),
        n0 = (N - sum n_i^2 / N) / (k - 1),
        s* = tau^2 / (tau^2 + sigma_W^2)  (the share between cells, corrected for small cells)
        against the observed s = SSB / SST (as crop.scores.split_r2),
        ceiling of R2_between = 1 - MSW / MSB  (even a model that knows the true mean of each cell cannot
        explain the noise of the observed cell means: the expected noise part of SSB is (k - 1) sigma_W^2).
    And the reliability INSIDE villages of the two crop cuts (as 08: Zimbabwe 2024 and Malawi 2023, open rows
    only): the cuts with the mean of their cell taken out (cells of 3 or more fields); a model that knows the
    true yield cannot correlate more than about sqrt(reliability) with the measured label inside villages.

The inputs are A1 and GL. M is left out: it costs as much as GL, and this run shares the computer with others.

Steps:
    1. inputs:   A1, GL as 06 (as they are, and centred in the cells for 06's c heads)
    2. fit:      for each setting and fold: the 4 heads of 06 (A1 A1c GL GLc) with their whole path,
                 then the heads of (b) (Ridge from the eigenvectors of Z'Z: the same closed form, faster)
    3. check:    the 4 heads must give 06's predictions and 06's ranks.csv (rank and interval) to 1e-9
    4. path:     the rank inside villages at each penalty (point values), the chosen penalties
    5. (b):      the rank of each head with 2,000 re-draws of villages (the re-draws of scores.rank_table);
                 per data set: c - tonnes abroad, c - tonnes at home, and the interaction (abroad - at home),
                 on the same fields and re-draws; Holm over the 9 data sets; medians and a pooled mean
                 (the mean of the 9 data sets in each re-draw; each data set has its own villages)
    6. (c):      variance components and the two cuts, with 95 % intervals from 2,000 re-draws of villages

Writes results/17_artefacts/: predictions.parquet, reproduce.csv, penalty_chosen.csv, penalty_path.csv,
penalty_summary.csv, penalty_medians.csv, empty_values.csv, prep_ranks.csv, prep_contrasts.csv,
prep_summary.csv, variance_components.csv, two_cuts_inside.csv
Run from the repository folder:   python experiments/17_artefacts.py      (about 1 hour on a busy computer)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from crop import data, features, models, scores, splits

OUT = Path("results/17_artefacts")
OLD = Path("results/06_targets")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # Burundi and Uganda only train (as 06)
PICTURES = ["A1", "GL"]
ALPHAS = models.ALPHAS
SETTINGS = {"country": "abroad", "village": "at home"}
# (tonnes arm, c arm) of each comparison; "{}" is the input
VARIANTS = {"06": ("{}", "{}c"),
            "06 on complete rows": ("{}_06cmp", "{}c_06cmp"),
            "common fill, total spread": ("{}_tot", "{}c_tot"),
            "same rows, fill and spread": ("{}_rows", "{}c_tot"),
            "complete rows, total spread": ("{}_cmp", "{}c_cmp")}
TWO_CUTS = {"zimbabwe_2024": ("box1_into_mt_ha", "box2_into_mt_ha", "mean of both measures"),   # as 08_why.py
            "malawi_2023": ("cc_ey_t", "subc_ey_t", "the first measure alone")}


# ---------------------------------------------------------------- 1. inputs

def centre_in_cells(X, cell):
    """Each column minus its mean in the cell (over the values that are there); an empty value stays empty;
    rounded to 9 decimals (as 06_targets.py, the same sums, so the c heads give 06's numbers)."""
    code, names = pd.factorize(cell)
    there = np.isfinite(X)
    total, count = np.zeros((len(names), X.shape[1])), np.zeros((len(names), X.shape[1]))
    np.add.at(total, code, np.where(there, X, 0.0))
    np.add.at(count, code, there)
    with np.errstate(invalid="ignore"):
        return np.round(X - (total / count)[code], 9)


def picture_inputs(df):
    """A1 and GL, one row per field of df: as they are, and centred in the cells (as 06_targets.py)."""
    A1 = features.season_table(features.monthly_table(data.load_pictures()))
    ids = df.field_season_id
    raw = {"A1": A1.reindex(ids).to_numpy(), "GL": data.load_vectors("GL", ids)}
    centred = {name: centre_in_cells(X, df.cell.to_numpy()) for name, X in raw.items()}
    return raw, centred


def empty_values(df, raw):
    """The share of empty values of each input, per data set and over all open fields."""
    lines = []
    scopes = {name: (df.data_set == name).to_numpy() for name in sorted(df.data_set.unique())}
    scopes["all open fields"] = np.ones(len(df), dtype=bool)
    for scope, here in scopes.items():
        for name, X in raw.items():
            empty = ~np.isfinite(X[here])
            lines.append({"data_set": scope, "input": name, "fields": int(here.sum()), "columns": X.shape[1],
                          "share_values_empty": float(empty.mean()),
                          "share_rows_with_an_empty_value": float(empty.any(axis=1).mean()),
                          "share_rows_all_empty": float(empty.all(axis=1).mean()),
                          "complete_rows": int((~empty.any(axis=1)).sum())})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- 2. fit: the heads of 06, with the whole path

def make_targets(df, y, train):
    """Tonnes and c of one fit, from the yields of the train rows only (as 06_targets.py, without z).
    Gives {kind: (the rows that train, the target of each row)}."""
    tonnes = np.full(len(y), np.nan)
    tonnes[train] = y[train]
    cell = df.cell.to_numpy()
    large = train[scores.cell_size(cell[train]) >= scores.MIN_CELL]    # cells with 3 or more train fields
    centred = np.full(len(y), np.nan)
    centred[large] = scores.centred(y[large], cell[large])
    return {"": (train, tonnes), "c": (large, centred)}


def chosen_and_path(df, X, target, rows, test):
    """The rule of models.ridge: the penalty with the smallest error on the inner folds of `rows`.
    Gives the number of that penalty and the predictions of the test rows for EVERY penalty (17 x test).
    (models.ridge_predict makes each penalty on its own, so path[chosen] = the prediction of models.ridge.)"""
    error = np.zeros(len(ALPHAS))
    for inner_train, inner_test in splits.inner_folds(df, rows):
        p = models.ridge_predict(X[inner_train], target[inner_train], X[inner_test], ALPHAS)
        error += ((p - target[inner_test]) ** 2).mean(axis=1)
    return int(np.argmin(error)), models.ridge_predict(X[rows], target[rows], X[test], ALPHAS)


# ---------------------------------------------------------------- 2. fit: one preparation for both targets

def cell_centre(Z, cells, members):
    """Each column minus its mean in the cell, over the rows `members` (True/False); other rows stay empty."""
    out = np.full(Z.shape, np.nan)
    code, names = pd.factorize(cells[members])
    count = np.bincount(code).astype(float)
    part = Z[members]
    sums = np.column_stack([np.bincount(code, part[:, j], minlength=len(names)) for j in range(Z.shape[1])])
    out[members] = part - (sums / count[:, None])[code]
    return out


def common_tables(X, base, cells, members, centre):
    """X prepared by ONE rule for both targets; every number comes from the rows `base`.
    1. an empty value gets the raw median of its column over `base` (a column empty in all of them is dropped)
    2. each column is clipped to its raw 1st-99th percentile over `base`
    3. each column is divided by its total spread over `base` (the same divisor for both targets)
    Gives {"as is": that table, "centred": the same table minus the mean of each cell over the rows `members`
    (only when centre=True)}. Rows outside `members` are empty."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(np.where(np.isfinite(X[base]), X[base], np.nan), axis=0)
    keep = ~np.isnan(median)
    Z = np.where(np.isfinite(X[:, keep]), X[:, keep], median[keep])
    low, high = np.quantile(Z[base], [0.01, 0.99], axis=0)
    Z = np.clip(Z, low, high)
    spread = Z[base].std(axis=0)
    spread[spread == 0] = 1.0
    Z = Z / spread
    Z[~members] = np.nan
    return {"as is": Z, "centred": cell_centre(Z, cells, members)} if centre else {"as is": Z}


def ridge_path(Z_train, y_train, Z_test, alphas):
    """Ridge on a table that is already prepared, one row per penalty: only the train mean of each column is
    taken out. The closed form of models.ridge_predict, from the eigenvectors of Z'Z (faster than the SVD of Z):
        coefficients(alpha) = V diag(1 / (lambda + alpha)) V^T Z^T (y - mean(y))"""
    mean, y_mean = Z_train.mean(axis=0), y_train.mean()
    Zc = Z_train - mean
    lam, V = np.linalg.eigh(Zc.T @ Zc)
    b = V.T @ (Zc.T @ (y_train - y_mean))
    T = (Z_test - mean) @ V
    return np.stack([T @ (b / (lam + alpha)) + y_mean for alpha in alphas])


def fit_common(df, heads, rows, test, prep):
    """The rule of models.ridge for heads that train on the same rows, with a common preparation.
    heads = {arm: (target, "as is" or "centred")}; prep(base) = the prepared tables of all rows, with numbers
    from the rows `base` only (made again in each inner fold). Gives {arm: (predictions, chosen penalty number)}."""
    error = {arm: np.zeros(len(ALPHAS)) for arm in heads}
    for inner_train, inner_test in splits.inner_folds(df, rows):
        tables = prep(inner_train)
        for arm, (target, which) in heads.items():
            p = ridge_path(tables[which][inner_train], target[inner_train], tables[which][inner_test], ALPHAS)
            error[arm] += ((p - target[inner_test]) ** 2).mean(axis=1)
    tables = prep(rows)
    out = {}
    for arm, (target, which) in heads.items():
        best = int(np.argmin(error[arm]))
        out[arm] = (ridge_path(tables[which][rows], target[rows], tables[which][test], [ALPHAS[best]])[0], best)
    return out


# ---------------------------------------------------------------- 2. fit: one fit of all heads

def fit_all(df, y, raw, centred, train, test, setting, fold):
    """All heads of one fit (one held-out country, or one village fold of one data set).
    Gives (predictions, the whole path of the 06 heads, the chosen penalties) as three tables."""
    cells = df.cell.to_numpy()
    everyone = np.ones(len(df), dtype=bool)
    targets = make_targets(df, y, train)
    fields = df[["field_season_id", "data_set", "village", "cell"]]
    preds, paths, chosen = [], [], []

    def keep(arm, name, kind, variant, rows_train, rows_test, p, best):
        """Store one head's predictions and its chosen penalty."""
        preds.append(fields.iloc[rows_test].assign(setting=setting, fold=str(fold), arm=arm, input=name,
                                                   target="c" if kind == "c" else "tonnes", variant=variant,
                                                   y=y[rows_test], p=p))
        chosen.append({"setting": setting, "fold": str(fold), "data_set": df.data_set.iloc[test[0]]
                       if setting == "village" else "", "arm": arm, "input": name,
                       "target": "c" if kind == "c" else "tonnes", "variant": variant,
                       "train_rows": int(len(rows_train)), "penalty_number": best, "penalty": ALPHAS[best]})

    for name in PICTURES:
        for kind in ["", "c"]:                                         # (a) the heads of 06, whole path
            rows, target = targets[kind]
            X = centred[name] if kind == "c" else raw[name]
            best, path = chosen_and_path(df, X, target, rows, test)
            keep(name + kind, name, kind, "06", rows, test, path[best], best)
            paths.append(fields.iloc[test].assign(setting=setting, fold=str(fold), arm=name + kind, y=y[test])
                         .join(pd.DataFrame(path.T, columns=[f"a{j:02d}" for j in range(len(ALPHAS))],
                                            index=fields.index[test])))
        (train_c, target_c), tonnes = targets["c"], targets[""][1]           # (b) one fill, one divisor
        found = fit_common(df, {f"{name}_tot": (tonnes, "as is")}, train, test,
                           lambda base: common_tables(raw[name], base, cells, everyone, False))
        found.update(fit_common(df, {f"{name}c_tot": (target_c, "centred"), f"{name}_rows": (tonnes, "as is")},
                                train_c, test, lambda base: common_tables(raw[name], base, cells, everyone, True)))
        for arm, (p, best) in found.items():
            kind = "c" if arm == f"{name}c_tot" else ""
            keep(arm, name, kind, arm.split("_")[1], train if arm == f"{name}_tot" else train_c, test, p, best)
        complete = np.isfinite(raw[name]).all(axis=1)                  # complete rows only
        train_ok, test_ok = train[complete[train]], test[complete[test]]
        if len(test_ok) == 0 or len(train_ok) == 0:
            continue
        targets_ok = make_targets(df, y, train_ok)
        for kind, which in [("", "as is"), ("c", "centred")]:
            rows, target = targets_ok[kind]
            if len(rows) < 10:
                continue
            found = fit_common(df, {f"{name}{kind}_cmp": (target, which)}, rows, test_ok,
                               lambda base, c=(kind == "c"): common_tables(raw[name], base, cells, complete, c))
            p, best = found[f"{name}{kind}_cmp"]
            keep(f"{name}{kind}_cmp", name, kind, "cmp", rows, test_ok, p, best)
    return pd.concat(preds, ignore_index=True), pd.concat(paths, ignore_index=True), pd.DataFrame(chosen)


def run_settings(fields, y, raw, centred):
    """06's two settings: each held-out country (train on all other fields), then each data set's village folds."""
    found = []
    for country in HELD:
        train, test = splits.country_split(fields, country)
        found.append(fit_all(fields, y, raw, centred, train, test, "country", country))
        print(f"  {country} held out: {len(train):,} train, {len(test):,} test", flush=True)
    for data_set in data.SCORED:
        here = (fields.data_set == data_set).to_numpy()
        df = fields[here].reset_index(drop=True)                       # cells lie inside one data set
        sub_raw = {name: X[here] for name, X in raw.items()}
        sub_centred = {name: X[here] for name, X in centred.items()}
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            found.append(fit_all(df, y[here], sub_raw, sub_centred, train, test, "village", k))
        print(f"  {data_set}: village folds 1-4 done", flush=True)
    return [pd.concat([part[i] for part in found], ignore_index=True) for i in range(3)]


# ---------------------------------------------------------------- 3. check against 06

def ridge_check(raw):
    """ridge_path on the table of models.prepare must give models.ridge_predict (a check of the closed form):
    the largest gap over A1 and GL, 3,000 fields, random targets, all 17 penalties."""
    gaps = []
    for name in PICTURES:
        X = raw[name][:3000]
        a, b = models.prepare(X[:2000], X[2000:])
        y = np.random.default_rng(models.SEED).normal(size=2000)
        gaps.append(np.abs(ridge_path(a, y, b, ALPHAS) - models.ridge_predict(X[:2000], y, X[2000:], ALPHAS)).max())
    return float(max(gaps))


def reproduce(pred, ranks):
    """The 6 heads of 06 against results/06_targets: the largest gap in a prediction and in the rank and interval."""
    arms = [name + kind for name in PICTURES for kind in ["", "c"]]
    old_p = pd.read_parquet(OLD / "predictions.parquet",
                            columns=["field_season_id", "data_set", "setting", "fold", "run", "arm", "p"],
                            filters=[("run", "==", "new"), ("arm", "in", arms)])
    mine = pred[pred.variant == "06"]
    both = mine.merge(old_p, on=["field_season_id", "data_set", "setting", "fold", "arm"], suffixes=("", "_06"),
                      how="outer")
    both["gap"] = (both.p - both.p_06).abs()
    p_gap = both.groupby(["setting", "data_set", "arm"]).agg(fields_matched=("gap", "count"),
                                                             rows_06=("p_06", "count"), rows_17=("p", "count"),
                                                             largest_p_gap=("gap", "max")).reset_index()
    old = pd.read_csv(OLD / "ranks.csv")
    table = ranks[ranks.arm.isin(arms)][["setting", "data_set", "arm", "rank_inside", "low", "high"]].merge(
        old[["setting", "data_set", "arm", "rank_inside", "rank_inside_low", "rank_inside_high"]],
        on=["setting", "data_set", "arm"], suffixes=("", "_06")).merge(p_gap, on=["setting", "data_set", "arm"])
    table["rank_gap"] = (table.rank_inside - table.rank_inside_06).abs()
    table["interval_gap"] = np.maximum((table.low - table.rank_inside_low).abs(),
                                       (table.high - table.rank_inside_high).abs())
    return table


# ---------------------------------------------------------------- 4. the penalty path

def penalty_path(paths):
    """The rank inside villages of the 6 heads of 06 at each penalty: one line per setting, data set, head, penalty."""
    lines = []
    columns = [f"a{j:02d}" for j in range(len(ALPHAS))]
    for (setting, data_set, arm), part in paths.groupby(["setting", "data_set", "arm"], sort=False):
        part = part.sort_values("field_season_id")
        y, cells = part.y.to_numpy(), part.cell.to_numpy()
        for j, column in enumerate(columns):
            lines.append({"setting": setting, "data_set": data_set, "arm": arm, "penalty_number": j,
                          "penalty": ALPHAS[j], "rank_inside": scores.rank_inside(y, part[column].to_numpy(), cells)})
    return pd.DataFrame(lines)


def penalty_summary(path, ranks):
    """Per setting, data set and input: tonnes and c at the chosen penalties, the best of each on the path, and
    the interaction with the best penalties (an upper bound: the best penalty is chosen on the test fields)."""
    lines = []
    for (setting, data_set), part in path.groupby(["setting", "data_set"], sort=False):
        for name in PICTURES:
            line = {"setting": setting, "data_set": data_set, "input": name}
            for kind, label in [("", "tonnes"), ("c", "c")]:
                rows = part[part.arm == name + kind]
                best = rows.loc[rows.rank_inside.fillna(-9).idxmax()]
                line[f"{label}_chosen_rank"] = float(ranks[(ranks.setting == setting) & (ranks.data_set == data_set)
                                                           & (ranks.arm == name + kind)].rank_inside.iloc[0])
                line[f"{label}_best_rank"] = float(best.rank_inside)
                line[f"{label}_best_penalty"] = float(best.penalty)
                line[f"{label}_worst_rank"] = float(rows.rank_inside.min())
                line[f"{label}_rank_at_smallest_penalty"] = float(rows.rank_inside.iloc[0])
                line[f"{label}_rank_at_largest_penalty"] = float(rows.rank_inside.iloc[-1])
            line["best_tonnes_reaches_chosen_c"] = line["tonnes_best_rank"] >= line["c_chosen_rank"]
            line["best_tonnes_minus_chosen_c"] = line["tonnes_best_rank"] - line["c_chosen_rank"]
            lines.append(line)
    table = pd.DataFrame(lines)
    wide = table.pivot(index=["data_set", "input"], columns="setting")
    for label, t, c in [("chosen", "tonnes_chosen_rank", "c_chosen_rank"), ("best", "tonnes_best_rank", "c_best_rank")]:
        did = (wide[c, "country"] - wide[t, "country"]) - (wide[c, "village"] - wide[t, "village"])
        table = table.merge(did.rename(f"interaction_{label}").reset_index(), on=["data_set", "input"])
    return table


def chosen_penalties(chosen):
    """The penalty each fit chose: one line per setting, fold (held-out country or village fold), head."""
    part = chosen.copy()
    part["log10_penalty"] = np.log10(part.penalty)
    part["at_edge_of_grid"] = part.penalty_number.isin([0, len(ALPHAS) - 1])
    return part


def penalty_medians(path):
    """The median and the mean rank over the 9 data sets at each penalty (one penalty for all data sets)."""
    return (path.groupby(["setting", "arm", "penalty_number", "penalty"]).rank_inside
            .agg(median_rank="median", mean_rank="mean").reset_index())


# ---------------------------------------------------------------- 5. ranks and contrasts of (b)

def with_complete_references(pred, raw, fields):
    """Add the arms "06cmp": the predictions of the 06 heads, on the test rows that are complete for their input."""
    complete = {name: set(fields.field_season_id[np.isfinite(X).all(axis=1)]) for name, X in raw.items()}
    extra = []
    for name in PICTURES:
        for kind in ["", "c"]:
            part = pred[(pred.arm == name + kind) & pred.field_season_id.isin(complete[name])]
            extra.append(part.assign(arm=f"{name}{kind}_06cmp", variant="06cmp"))
    return pd.concat([pred, *extra], ignore_index=True)


def rank_draws(pred, fields):
    """The rank inside villages in each re-draw of villages, {(setting, data set, arm): values (row 0 = the data)}.
    Each data set has the re-draws of scores.rank_table (seed SEED, its fields in the order of the id); an arm that
    predicts only some of its fields (complete rows) uses the same re-draws on those fields."""
    drawn = {}
    for data_set in data.SCORED:
        meta = fields[fields.data_set == data_set].sort_values("field_season_id")
        ids, y, cells = meta.field_season_id.to_numpy(), meta.yield_t_ha.to_numpy(), meta.cell.to_numpy()
        W = scores.village_draws(meta.village.to_numpy())
        for (setting, arm), part in pred[pred.data_set == data_set].groupby(["setting", "arm"], sort=False):
            p = pd.Series(part.p.to_numpy(), index=part.field_season_id.to_numpy()).reindex(ids).to_numpy()
            have = np.isfinite(p)
            all_rows = bool(have.all())
            drawn[setting, data_set, arm] = scores.rank_inside_in_draws(
                y[have], p[have], cells[have], W if all_rows else W[:, have])
        del W
        print(f"  re-draws of {data_set} done", flush=True)
    return drawn


def rank_lines(pred, drawn):
    """One line per setting, data set and arm: the rank inside villages and its 95 % interval."""
    lines = []
    for (setting, data_set, arm), part in pred.groupby(["setting", "data_set", "arm"], sort=False):
        values = drawn[setting, data_set, arm]
        low, high = scores.interval(values)
        lines.append({"setting": setting, "data_set": data_set, "arm": arm, "input": part.input.iloc[0],
                      "target": part.target.iloc[0], "variant": part.variant.iloc[0], "n_fields": len(part),
                      "n_in_large_cells": int((scores.cell_size(part.cell.to_numpy()) >= scores.MIN_CELL).sum()),
                      "rank_inside": float(values[0]), "low": low, "high": high})
    return pd.DataFrame(lines)


def contrasts(drawn):
    """Per variant, input and data set: c - tonnes abroad, c - tonnes at home, and the interaction
    (abroad - at home), on the same fields and re-draws. A head with no order counts as 0 (as paired_rank)."""
    lines = []
    for variant, (t_arm, c_arm) in VARIANTS.items():
        for name in PICTURES:
            t, c = t_arm.format(name), c_arm.format(name)
            for data_set in data.SCORED:
                if any(key not in drawn for key in [("country", data_set, t), ("country", data_set, c),
                                                    ("village", data_set, t), ("village", data_set, c)]):
                    continue
                r = {(s, a): np.nan_to_num(drawn[s, data_set, a], nan=0.0) for s in SETTINGS for a in (t, c)}
                values = {"abroad c - tonnes": r["country", c] - r["country", t],
                          "at home c - tonnes": r["village", c] - r["village", t],
                          "interaction": (r["country", c] - r["country", t]) - (r["village", c] - r["village", t]),
                          "abroad - at home, tonnes": r["country", t] - r["village", t],
                          "abroad - at home, c": r["country", c] - r["village", c]}
                line = {"variant": variant, "input": name, "data_set": data_set, "tonnes_arm": t, "c_arm": c,
                        "tonnes_at_home": r["village", t][0], "c_at_home": r["village", c][0],
                        "tonnes_abroad": r["country", t][0], "c_abroad": r["country", c][0]}
                for quantity, v in values.items():
                    low, high = scores.interval(v)
                    line.update({quantity: float(v[0]), f"{quantity} low": low, f"{quantity} high": high,
                                 f"{quantity} p": scores.p_value(v)})
                line["_draws"] = values["interaction"]
                lines.append(line)
    table = pd.DataFrame(lines)
    for quantity in ["abroad c - tonnes", "at home c - tonnes", "interaction"]:
        table[f"{quantity} p_holm"] = table.groupby(["variant", "input"])[f"{quantity} p"].transform(
            lambda p: scores.holm(p.to_numpy(), len(data.SCORED)))
    return table


def contrast_summary(table):
    """Per variant and input: the medians over the data sets, how many data sets show an interaction above 0
    (and after Holm), and the pooled mean of the interaction with a 95 % interval."""
    lines = []
    for (variant, name), part in table.groupby(["variant", "input"], sort=False):
        pooled = np.mean(np.stack(part._draws.to_numpy()), axis=0)
        low, high = scores.interval(pooled)
        lines.append({"variant": variant, "input": name, "data_sets": len(part),
                      "median_tonnes_at_home": part.tonnes_at_home.median(),
                      "median_c_at_home": part.c_at_home.median(),
                      "median_tonnes_abroad": part.tonnes_abroad.median(),
                      "median_c_abroad": part.c_abroad.median(),
                      "median_abroad_c_minus_tonnes": part["abroad c - tonnes"].median(),
                      "median_at_home_c_minus_tonnes": part["at home c - tonnes"].median(),
                      "median_interaction": part.interaction.median(),
                      "interaction_above_0": int((part.interaction > 0).sum()),
                      "interaction_clear_above_0": int(((part.interaction > 0) & (part["interaction p_holm"] < 0.05))
                                                       .sum()),
                      "interaction_clear_below_0": int(((part.interaction < 0) & (part["interaction p_holm"] < 0.05))
                                                       .sum()),
                      "pooled_interaction": float(pooled[0]), "pooled_low": low, "pooled_high": high,
                      "pooled_p": scores.p_value(pooled)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- 6. variance components

def anova(n, total, within, w):
    """One-way random-effects ANOVA on cells (unbalanced). n, total, within = the size, the sum of y and the sum
    of squares inside each cell; w = how often each cell counts (one row per re-draw). Gives arrays per re-draw."""
    N, k = w @ n, w.sum(axis=1)
    mean = (w @ total) / N
    ssb = w @ (total ** 2 / n) - N * mean ** 2
    ssw = w @ within
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (w @ n ** 2) / N) / (k - 1)
    tau2 = (msb - msw) / n0
    return {"tau2": tau2, "sigma_w2": msw, "s_observed": ssb / (ssb + ssw), "s_star": tau2 / (tau2 + msw),
            "ceiling_r2_between": 1 - msw / msb, "F": msb / msw, "n0": n0}


def variance_components(fields, draws=scores.DRAWS):
    """Per data set: the ANOVA on its cells, over all cells and over the cells of 3 or more fields (the scope of
    the rank inside villages), with 95 % intervals from re-draws of villages (a cell lies in one village)."""
    lines = []
    for data_set in sorted(fields.data_set.unique()):
        part = fields[fields.data_set == data_set]
        size = scores.cell_size(part.cell.to_numpy())
        for scope, here in [("all cells", np.ones(len(part), dtype=bool)), ("cells of 3+", size >= scores.MIN_CELL)]:
            rows = part[here]
            y = rows.yield_t_ha.to_numpy()
            cell = rows.groupby("cell", sort=True).agg(n=("yield_t_ha", "size"), total=("yield_t_ha", "sum"),
                                                       village=("village", "first"))
            cell_mean = rows.cell.map(cell.total / cell.n).to_numpy()
            within = pd.Series((y - cell_mean) ** 2).groupby(rows.cell.to_numpy()).sum().reindex(cell.index)
            w = scores.village_draws(cell.village.to_numpy(), draws)    # the same re-draws as rows of these villages
            found = anova(cell.n.to_numpy(float), cell.total.to_numpy(), within.to_numpy(), w)
            line = {"data_set": data_set, "scope": scope, "fields": len(rows), "cells": len(cell),
                    "villages": rows.village.nunique(), "mean_cell_size": float(cell.n.mean()),
                    "median_cell_size": float(cell.n.median()), "n0": float(found["n0"][0]),
                    "share_fields_in_cells_of_3": float(np.mean(size[here] >= scores.MIN_CELL)),
                    "y_mean": float(y.mean()), "y_variance": float(y.var())}
            for name in ["tau2", "sigma_w2", "s_observed", "s_star", "ceiling_r2_between", "F"]:
                line[name] = float(found[name][0])
                line[f"{name}_low"], line[f"{name}_high"] = scores.interval(found[name])
            line["s_observed_minus_s_star"] = line["s_observed"] - line["s_star"]
            lines.append(line)
    return pd.DataFrame(lines)


def two_cuts(fields, data_set):
    """The open fields of one data set with two cuts: village, cell, y (the label), first, second (as 08_why.py)."""
    first, second, label = TWO_CUTS[data_set]
    df = fields[fields.data_set == data_set].set_index("field_season_id")
    cuts = data.query("select field_season_id, measurement, value from label_measurements "
                      f"where measurement in ('{first}', '{second}')")
    cuts = cuts.pivot(index="field_season_id", columns="measurement", values="value").reindex(df.index)
    table = df[["village", "cell"]].assign(y=df.yield_t_ha, first=cuts[first], second=cuts[second])
    return table.dropna(subset=["first", "second"])


def weighted_corr(a, b, w):
    """The correlation of a and b when row i counts w[i] times (as 08_why.py)."""
    da, db = a - (w @ a) / w.sum(), b - (w @ b) / w.sum()
    return (w @ (da * db)) / np.sqrt((w @ (da * da)) * (w @ (db * db)))


def two_cuts_inside(fields, draws=scores.DRAWS):
    """The reliability of the label from its two cuts, over all fields and inside villages (cells of 3 or more
    fields, the mean of each cell taken out; as 08_why.py), with 95 % intervals from re-draws of villages."""
    old = pd.read_csv("results/08_why/ceiling.csv").drop_duplicates(["data_set", "scope"]).set_index(
        ["data_set", "scope"])
    lines = []
    for data_set, (first, second, label) in TWO_CUTS.items():
        table = two_cuts(fields, data_set)
        for scope in ["all", "inside"]:
            part = table
            if scope == "inside":
                part = table[scores.cell_size(table.cell.to_numpy(dtype=object)) >= scores.MIN_CELL]
                cells = part.cell.to_numpy(dtype=object)
                part = part.assign(**{c: scores.centred(part[c].to_numpy(dtype=float), cells)
                                      for c in ["y", "first", "second"]})
            W = scores.village_draws(part.village.to_numpy(dtype=object), draws)
            r = np.array([weighted_corr(part["first"].to_numpy(), part["second"].to_numpy(), w) for w in W])
            reliability = 2 * r / (1 + r) if label == "mean of both measures" else r
            line = {"data_set": data_set, "scope": scope, "label": label, "fields": len(part),
                    "villages": part.village.nunique(), "cells": part.cell.nunique(),
                    "r": float(r[0]), "reliability": float(reliability[0]),
                    "noise_share_of_spread": 1 - float(reliability[0]),
                    "ceiling_of_pearson_with_label": float(np.sqrt(reliability[0])),
                    "label_vs_first_cut_r": float(np.corrcoef(part.y, part["first"])[0, 1])}
            line["r_low"], line["r_high"] = scores.interval(r)
            line["reliability_low"], line["reliability_high"] = scores.interval(reliability)
            line["r_gap_to_08"] = abs(line["r"] - old.loc[(data_set, scope), "r"])
            lines.append(line)
    return pd.DataFrame(lines)


if __name__ == "__main__":
    fields = data.load_fields()                        # open rows only: fold 0 and its 2 km gap are not in it
    y = fields.yield_t_ha.to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(4):
        raw, centred = picture_inputs(fields)
        empty = empty_values(fields, raw)
        empty.to_csv(OUT / "empty_values.csv", index=False)
        closed_form_gap = ridge_check(raw)
        print(f"ridge_path against models.ridge_predict: largest gap {closed_form_gap:.1e}")
        print("fit", flush=True)
        pred, paths, chosen = run_settings(fields, y, raw, centred)
        pred = with_complete_references(pred, raw, fields)
        pred = pred[pred.data_set.isin(data.SCORED)].reset_index(drop=True)
        paths = paths[paths.data_set.isin(data.SCORED)].reset_index(drop=True)
        pred.to_parquet(OUT / "predictions.parquet", index=False)
        print("re-draws", flush=True)
        drawn = rank_draws(pred, fields)

    ranks = rank_lines(pred, drawn)
    ranks.to_csv(OUT / "prep_ranks.csv", index=False)
    check = reproduce(pred, ranks)
    check["closed_form_gap"] = closed_form_gap
    check.to_csv(OUT / "reproduce.csv", index=False)

    path = penalty_path(paths)
    path.to_csv(OUT / "penalty_path.csv", index=False)
    chosen_penalties(chosen).to_csv(OUT / "penalty_chosen.csv", index=False)
    penalty_summary(path, ranks).to_csv(OUT / "penalty_summary.csv", index=False)
    penalty_medians(path).to_csv(OUT / "penalty_medians.csv", index=False)

    table = contrasts(drawn)
    summary = contrast_summary(table)
    table.drop(columns="_draws").to_csv(OUT / "prep_contrasts.csv", index=False)
    summary.to_csv(OUT / "prep_summary.csv", index=False)

    variance_components(fields).to_csv(OUT / "variance_components.csv", index=False)
    two_cuts_inside(fields).to_csv(OUT / "two_cuts_inside.csv", index=False)

    print(f"check against 06: {len(check)} heads x settings x data sets, largest prediction gap "
          f"{check.largest_p_gap.max():.2e}, largest rank gap {check.rank_gap.max():.2e}, largest interval gap "
          f"{check.interval_gap.max():.2e}, rows matched {int(check.fields_matched.sum()):,} of "
          f"{int(check.rows_06.sum()):,} (06) and {int(check.rows_17.sum()):,} (17)")
    if max(check.largest_p_gap.max(), check.rank_gap.max(), check.interval_gap.max()) > 1e-9:
        print("WARNING: this run does not give the numbers of 06")
    print(summary.round(3).to_string())
