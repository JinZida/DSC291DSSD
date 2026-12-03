"""18  Power of the one fold-0 test: is the locked test large enough to show what folds 1-4 suggest?

RQ (the claim of an outside advisor): inside a village, pictures and yield relate in the same way in each
country. Then a head trained ABROAD on target c (yield minus the mean of its village-season) orders the fields
of a village as well as a head trained AT HOME, and better than a head on tonnes trained abroad.
Fold 0 (locked) can test this once. Is it large enough?

This script reads NO yield of fold 0. From the folds table it reads only the id, data set, village, year and
season of each fold-0 field, so it knows how many villages and village-seasons ("cells") fold 0 has.

The score: the rank inside villages (cells of 3+ fields, crop.scores.rank_inside).
"Abroad" = 06's country setting, "home" = 06's village setting. Both score the same open fields.
The hypotheses (one-sided, alpha 0.05):
    H1   (c - tonnes) abroad > 0                    per input A1 and GL; pooled = the mean over the 9 data sets
    H2   c abroad - best home head > -0.03          non-inferiority, margin 0.03. Best home head = of the same
                                                    input, the head (tonnes, z or c) with the highest median rank
                                                    over the 9 data sets on folds 1-4 (fixed before fold 0)
    H2s  the same, strict: the best home head of the same input in each data set (on folds 1-4)
    H3   (extra) the interaction (c - tonnes) abroad - (c - tonnes) home > 0
The effect = the difference on folds 1-4 (06's predictions). The spread at the size of fold 0, two ways:
    re-draw   draw as many villages as fold 0 has (with replacement) from the open villages, 2,000 times
    scaled    the spread of 06's 2,000 re-draws x sqrt(fields in cells of 3+ on folds 1-4 / the same on fold 0)
Power = the chance that fold 0 gives (difference + margin) > 1.645 x spread, when the true effect is the one
of folds 1-4. MDE (minimum detectable effect, 80 % power) = (1.645 + 0.842) x spread (for H2: minus the margin).
Assurance = the power averaged over the doubt about the effect itself (its spread on folds 1-4).

Steps:
    1. check:    refit A1 A1z A1c GL GLz GLc with 06's code in both settings: the predictions, ranks.csv and
                 families.csv of results/06_targets must come back to 1e-9
    2. fold 0:   its size per data set (counts only)
    3. draws:    06's re-draws of villages (all open villages), and re-draws of as many villages as fold 0 has
    4. power:    each hypothesis per data set and pooled, both ways, with the MDE

Writes results/18_fold0_power/: reproduce.csv, fold0_size.csv, power.csv
Run from the repository folder:   python experiments/18_fold0_power.py      (about 30 minutes on a busy machine)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from threadpoolctl import threadpool_limits

from crop import data, features, models, scores, splits

OUT = Path("results/18_fold0_power")
OLD = Path("results/06_targets")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # as in 06_targets.py: Burundi and Uganda only train
PICTURES = ["A1", "GL"]
TARGETS = ["", "z", "c"]
HEADS = [name + kind for name in PICTURES for kind in TARGETS]
PAIRS_06 = [("GLc", "GL"), ("A1c", "A1"), ("GLz", "GL"), ("A1z", "A1")]     # the pairs of 06 among these heads
SETTINGS = ["country", "village"]
MARGIN = 0.03
ALPHA = 0.05
Z = norm.ppf(1 - ALPHA)                                     # 1.645: one-sided test at 5 %
Z_EACH = norm.ppf(1 - ALPHA / len(data.SCORED))             # 2.54: Bonferroni over the 9 data sets (Holm is at least this strong)
Z80 = norm.ppf(0.80)                                        # 0.842: 80 % power


# ---------------------------------------------------------------- 1. refit (as in 06_targets.py)

def centre_in_cells(X, cell):
    """As in 06_targets.py: each column minus its mean in the cell, rounded to 9 decimals."""
    code, names = pd.factorize(cell)
    there = np.isfinite(X)
    total, count = np.zeros((len(names), X.shape[1])), np.zeros((len(names), X.shape[1]))
    np.add.at(total, code, np.where(there, X, 0.0))
    np.add.at(count, code, there)
    with np.errstate(invalid="ignore"):
        return np.round(X - (total / count)[code], 9)


def picture_inputs(df):
    """As in 06_targets.py, for A1 and GL only: as they are, and centred in the cells (for the "c" heads)."""
    A1 = features.season_table(features.monthly_table(data.load_pictures()))
    ids = df.field_season_id
    inputs = {"A1": A1.reindex(ids).to_numpy(), "GL": data.load_vectors("GL", ids)}
    centred = {name: centre_in_cells(X, df.cell.to_numpy()) for name, X in inputs.items()}
    return inputs, centred


def make_targets(df, y, train):
    """As in 06_targets.py: tonnes, z (per data set) and c (cells of 3+ train fields), from the train rows only."""
    tonnes = np.full(len(y), np.nan)
    tonnes[train] = y[train]
    z = np.full(len(y), np.nan)
    data_set = df.data_set.to_numpy()
    for name in np.unique(data_set[train]):
        rows = train[data_set[train] == name]
        z[rows] = (y[rows] - y[rows].mean()) / (y[rows].std() or 1.0)
    cell = df.cell.to_numpy()
    large = train[scores.cell_size(cell[train]) >= scores.MIN_CELL]
    centred = np.full(len(y), np.nan)
    centred[large] = scores.centred(y[large], cell[large])
    return {"": (train, tonnes), "z": (train, z), "c": (large, centred)}


def fit_heads(df, y, inputs, centred, train, test):
    """As in 06_targets.py (the 6 picture heads of fit_all): fit on `train`, predict `test`. Gives {arm: p}."""
    targets = make_targets(df, y, train)
    preds = {}
    for name in PICTURES:
        for kind in TARGETS:
            rows, target = targets[kind]
            X = centred[name] if kind == "c" else inputs[name]
            preds[name + kind] = models.ridge(X, target, rows, test, splits.inner_folds(df, rows))
    return preds


def long_table(df, y, test, preds, setting, fold):
    """As in 06_targets.py: one row per test field and head."""
    fields = df.iloc[test][["field_season_id", "data_set", "village", "cell"]].reset_index(drop=True)
    return pd.concat([fields.assign(setting=setting, fold=str(fold), arm=arm, y=y[test], p=p)
                      for arm, p in preds.items()], ignore_index=True)


def refit(df, y, inputs, centred):
    """06's two settings: hold out one country; and village folds 1-4 inside each data set."""
    tables = []
    for country in HELD:
        train, test = splits.country_split(df, country)
        tables.append(long_table(df, y, test, fit_heads(df, y, inputs, centred, train, test), "country", country))
    for data_set in data.SCORED:
        here = (df.data_set == data_set).to_numpy()
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(df, k)
            train, test = train[here[train]], test[here[test]]
            tables.append(long_table(df, y, test, fit_heads(df, y, inputs, centred, train, test), "village", k))
    pred = pd.concat(tables, ignore_index=True)
    return pred[pred.data_set.isin(data.SCORED)]


# ---------------------------------------------------------------- 3. re-draws of villages

def village_times(villages, picks=None, draws=scores.DRAWS, seed=scores.SEED):
    """As crop.scores.village_draws, but small: times[i, v] = how often village v is in re-draw i, and the
    village of each row. Each re-draw picks `picks` villages (default: as many as there are). Row 0 = all once."""
    names, village_of_row = np.unique(np.asarray(villages), return_inverse=True)
    picks = len(names) if picks is None else picks
    rng = np.random.default_rng(seed)
    times = np.ones((draws + 1, len(names)))
    for i in range(1, draws + 1):
        times[i] = np.bincount(rng.integers(0, len(names), picks), minlength=len(names))
    return times, village_of_row


def ranks_in_draws(y, preds, cells, times, village_of_row):
    """The rank inside villages of each prediction in each re-draw, as crop.scores.rank_inside_in_draws
    (a row drawn twice counts twice; no value when one side is constant). Gives {name: values}."""
    big = scores.cell_size(cells) >= scores.MIN_CELL
    a = scores.centred(y[big], cells[big])
    b = {name: scores.centred(p[big], cells[big]) for name, p in preds.items()}
    village = village_of_row[big]
    out = {name: np.full(len(times), np.nan) for name in preds}
    for i, row in enumerate(times):
        t = row[village].astype(int)
        a_drawn = np.repeat(a, t)
        if len(a_drawn) == 0 or np.ptp(a_drawn) == 0:
            continue
        rank_a = rankdata(a_drawn)                         # the ranks of y: once per re-draw, for every head
        for name, values in b.items():
            b_drawn = np.repeat(values, t)
            if np.ptp(b_drawn) > 0:
                out[name][i] = float(np.corrcoef(rank_a, rankdata(b_drawn))[0, 1])
    return out


def one_data_set(pred, data_set, villages_fold0, index):
    """For one data set: the rank of each (setting, head) in 06's re-draws and in re-draws of fold-0 size
    (as {(setting, arm): values}), the fields in cells of 3+, and their mean number in the small re-draws."""
    part = pred[pred.data_set == data_set]
    wide = part.pivot_table(index="field_season_id", columns=["setting", "arm"], values="p").sort_index()
    meta = part[part.setting == "country"].drop_duplicates("field_season_id").set_index("field_season_id")
    meta = meta.loc[wide.index]
    assert not wide.isna().any().any()                 # both settings score the same fields
    y, cells, villages = meta.y.to_numpy(), meta.cell.to_numpy(), meta.village.to_numpy()
    preds = {column: wide[column].to_numpy() for column in wide.columns}
    times, village_of_row = village_times(villages)                                    # 06's re-draws
    small, _ = village_times(villages, picks=villages_fold0, seed=[scores.SEED, 18, index])
    big = scores.cell_size(cells) >= scores.MIN_CELL
    return {"open": ranks_in_draws(y, preds, cells, times, village_of_row),
            "small": ranks_in_draws(y, preds, cells, small, village_of_row),
            "n_large": int(big.sum()), "n_large_small": float(small[1:, village_of_row[big]].sum(axis=1).mean())}


# ---------------------------------------------------------------- 1. check against 06

def reproduce(pred, drawn):
    """This run against 06: the largest gap in a prediction, a rank, an interval, a paired difference and a p."""
    old_p = pd.read_parquet(OLD / "predictions.parquet", columns=["field_season_id", "setting", "fold", "run", "arm", "y", "p"])
    old_p = old_p[(old_p.run == "new") & old_p.arm.isin(HEADS) & old_p.field_season_id.isin(set(pred.field_season_id))]
    both = pred.merge(old_p, on=["setting", "fold", "field_season_id", "arm"], suffixes=("", "_06"))
    both["gap"] = np.maximum((both.p - both.p_06).abs(), (both.y - both.y_06).abs())
    lines = both.groupby(["setting", "data_set", "arm"]).agg(matched=("gap", "size"), prediction_gap=("gap", "max"))
    lines = lines.reset_index().assign(kind="head")
    old = pd.read_csv(OLD / "ranks.csv").set_index(["setting", "data_set", "arm"])
    for i, line in lines.iterrows():
        values = drawn[line.data_set][line.setting, line.arm]
        low, high = scores.interval(values)
        was = old.loc[(line.setting, line.data_set, line.arm)]
        lines.loc[i, "n_fields_06"] = was.n_fields
        lines.loc[i, "rank_gap"] = abs(values[0] - was.rank_inside)
        lines.loc[i, "interval_gap"] = max(abs(low - was.rank_inside_low), abs(high - was.rank_inside_high))
    pairs = []
    old = pd.read_csv(OLD / "families.csv")
    for setting in SETTINGS:
        for a, b in PAIRS_06:
            found = []
            for data_set in data.SCORED:
                difference = (np.nan_to_num(drawn[data_set][setting, a], nan=0.0)
                              - np.nan_to_num(drawn[data_set][setting, b], nan=0.0))
                low, high = scores.interval(difference)
                found.append({"setting": setting, "data_set": data_set, "arm": f"{a} - {b}", "kind": "pair",
                              "difference": difference[0], "low": low, "high": high, "p": scores.p_value(difference)})
            found = pd.DataFrame(found)
            found["p_holm"] = scores.holm(found.p, len(data.SCORED))
            was = old[(old.setting == setting) & (old.a == a) & (old.b == b)].set_index("data_set").loc[found.data_set]
            found["rank_gap"] = np.abs(found.difference.to_numpy() - was.difference.to_numpy())
            found["interval_gap"] = np.maximum(np.abs(found.low.to_numpy() - was.low.to_numpy()),
                                               np.abs(found.high.to_numpy() - was.high.to_numpy()))
            found["p_gap"] = np.maximum(np.abs(found.p.to_numpy() - was.p.to_numpy()),
                                        np.abs(found.p_holm.to_numpy() - was.p_holm.to_numpy()))
            pairs.append(found[["setting", "data_set", "arm", "kind", "rank_gap", "interval_gap", "p_gap"]])
    return pd.concat([lines] + pairs, ignore_index=True)


# ---------------------------------------------------------------- 2. the size of fold 0 (no yield)

def fold0_fields():
    """The locked fields of fold 0: id, data set, village and cell. The folds table has no yield."""
    df = data.query("""
        select field_season_id, data_set, village, season_year, coalesce(season, '') as season
        from folds where fold = 0 order by field_season_id""")
    df["cell"] = df.village + "|" + df.season_year.astype(str) + "|" + df.season
    return df[df.data_set.isin(data.SCORED)]


def size_line(df):
    """Fields, villages, cells, cells of 3+ fields, fields in them, and the median size of such a cell."""
    size = scores.cell_size(df.cell.to_numpy())
    large = df[size >= scores.MIN_CELL]
    return {"fields": len(df), "villages": df.village.nunique(), "cells": df.cell.nunique(),
            "cells_of_3": large.cell.nunique(), "fields_in_cells_of_3": len(large),
            "villages_with_a_cell_of_3": large.village.nunique(),
            "median_cell_of_3": float(large.groupby("cell").size().median()) if len(large) else np.nan}


def fold0_size(fields, fold0):
    """One line per data set: the size of folds 1-4 (the open test fields of 06) and of fold 0, side by side."""
    lines = []
    for data_set in data.SCORED:
        line = {"data_set": data_set}
        line.update({f"open_{key}": value for key, value in size_line(fields[fields.data_set == data_set]).items()})
        line.update({f"fold0_{key}": value for key, value in size_line(fold0[fold0.data_set == data_set]).items()})
        lines.append(line)
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- 4. hypotheses and power

def best_home(drawn, name):
    """The home head (tonnes, z or c) of one input with the highest median rank over the 9 data sets (folds 1-4)."""
    medians = {name + kind: np.median([drawn[d]["village", name + kind][0] for d in data.SCORED]) for kind in TARGETS}
    return max(medians, key=medians.get), medians


def hypotheses(drawn):
    """Each test as {data set: {(setting, arm): weight}} with its margin: (test, input, what, weights, margin)."""
    tests = []
    for name in PICTURES:
        c, t = name + "c", name
        home, _ = best_home(drawn, name)
        each = {d: max([name + kind for kind in TARGETS], key=lambda arm: drawn[d]["village", arm][0]) for d in data.SCORED}
        tests.append(("H1", name, f"{c} abroad - {t} abroad",
                      {d: {("country", c): 1, ("country", t): -1} for d in data.SCORED}, 0.0))
        tests.append(("H2", name, f"{c} abroad - {home} home",
                      {d: {("country", c): 1, ("village", home): -1} for d in data.SCORED}, MARGIN))
        tests.append(("H2s", name, f"{c} abroad - best home head of each data set",
                      {d: {("country", c): 1, ("village", each[d]): -1} for d in data.SCORED}, MARGIN))
        tests.append(("H3", name, f"({c} - {t}) abroad - ({c} - {t}) home",
                      {d: {("country", c): 1, ("country", t): -1, ("village", c): -1, ("village", t): 1}
                       for d in data.SCORED}, 0.0))
    return tests


def combine(draws, weights):
    """The weighted sum of rank series (a head with no order counts as rank 0, as 06's paired_rank)."""
    return sum(weight * np.nan_to_num(draws[key], nan=0.0) for key, weight in weights.items())


def power_line(effect_open, effect_small, se_scaled, margin):
    """Power, MDE and assurance of one test, from the effect on folds 1-4 and two spreads at fold-0 size."""
    delta, se_open = effect_open[0], np.std(effect_open[1:], ddof=1)
    small = effect_small[1:]
    se_draw = np.std(small, ddof=1)
    low, high = scores.interval(effect_open)
    return {"effect": delta, "low": low, "high": high, "se_folds_1_4": se_open,
            "mean_of_small_draws": small.mean(), "se_fold0_redraw": se_draw, "se_fold0_scaled": se_scaled,
            "power_redraw": float(np.mean(small + margin > Z * se_draw)),
            "power_scaled": float(norm.cdf((delta + margin) / se_scaled - Z)),
            "power_redraw_bonferroni": float(np.mean(small + margin > Z_EACH * se_draw)),
            "power_redraw_half_effect": float(norm.cdf((delta / 2 + margin) / se_draw - Z)),
            "assurance_redraw": float(norm.cdf((delta + margin - Z * se_draw) / np.hypot(se_draw, se_open))),
            "mde_redraw": (Z + Z80) * se_draw - margin, "mde_scaled": (Z + Z80) * se_scaled - margin}


def power_table(tests, drawn, small, n_large_open, n_large_fold0):
    """One line per test, input and data set, and one pooled line (the mean over the 9 data sets)."""
    lines = []
    for test, name, what, weights, margin in tests:
        opens, smalls, scaled = [], [], []
        for d in data.SCORED:
            effect_open, effect_small = combine(drawn[d], weights[d]), combine(small[d], weights[d])
            se_scaled = np.std(effect_open[1:], ddof=1) * np.sqrt(n_large_open[d] / n_large_fold0[d])
            lines.append({"test": test, "input": name, "what": what, "data_set": d, "margin": margin,
                          "n_large_open": n_large_open[d], "n_large_fold0": n_large_fold0[d],
                          **power_line(effect_open, effect_small, se_scaled, margin)})
            opens.append(effect_open), smalls.append(effect_small), scaled.append(se_scaled)
        # 06's re-draws use one seed for every data set: so the pooled spread on folds 1-4 is taken from the
        # spread of each data set (independent villages), and its interval is the normal one
        line = power_line(np.mean(opens, axis=0), np.mean(smalls, axis=0),
                          np.sqrt(np.sum(np.square(scaled))) / len(scaled), margin)
        se_open = np.sqrt(np.sum([np.var(e[1:], ddof=1) for e in opens])) / len(opens)
        line["se_folds_1_4"] = se_open
        line["low"], line["high"] = line["effect"] - 1.96 * se_open, line["effect"] + 1.96 * se_open
        line["assurance_redraw"] = float(norm.cdf((line["effect"] + margin - Z * line["se_fold0_redraw"])
                                                  / np.hypot(line["se_fold0_redraw"], se_open)))
        lines.append({"test": test, "input": name, "what": what, "data_set": "pooled (mean of 9)", "margin": margin,
                      "n_large_open": sum(n_large_open.values()), "n_large_fold0": sum(n_large_fold0.values()), **line})
    return pd.DataFrame(lines)


if __name__ == "__main__":
    fields = data.load_fields()                        # open rows only: fold 0 is not in it
    y = fields.yield_t_ha.to_numpy()
    fold0 = fold0_fields()                             # fold 0: ids, villages and seasons only, no yield
    assert not set(fold0.field_season_id) & set(fields.field_season_id)

    with threadpool_limits(4):
        inputs, centred = picture_inputs(fields)
        print("refit the 6 heads in both settings", flush=True)
        pred = refit(fields, y, inputs, centred)
        size = fold0_size(fields, fold0)
        drawn, small, n_large_open, n_large_small = {}, {}, {}, {}
        for index, data_set in enumerate(sorted(data.SCORED)):
            villages = int(size.set_index("data_set").loc[data_set, "fold0_villages"])
            found = one_data_set(pred, data_set, villages, index)
            drawn[data_set], small[data_set] = found["open"], found["small"]
            n_large_open[data_set], n_large_small[data_set] = found["n_large"], found["n_large_small"]
            print(f"  {data_set}: draws done ({villages} villages in fold 0)", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    check = reproduce(pred, drawn)
    check.to_csv(OUT / "reproduce.csv", index=False)
    gaps = check[["prediction_gap", "rank_gap", "interval_gap", "p_gap"]].max()
    print(f"check against 06: {int(check.matched.sum()):,} of {len(pred):,} predictions matched; largest gaps "
          + ", ".join(f"{key} {value:.1e}" for key, value in gaps.items()))
    heads = check[check.kind == "head"]
    if gaps.max() > 1e-9 or heads.matched.sum() != len(pred) or (heads.matched != heads.n_fields_06).any():
        print("WARNING: this run does not give the numbers of 06")

    n_large_fold0 = size.set_index("data_set").fold0_fields_in_cells_of_3.to_dict()
    size["small_draws_mean_fields_in_cells_of_3"] = size.data_set.map(n_large_small)    # the size match of the re-draws
    size.to_csv(OUT / "fold0_size.csv", index=False)

    tests = hypotheses(drawn)
    for name in PICTURES:
        home, medians = best_home(drawn, name)
        print(f"best home head of {name}: {home}  (medians " + ", ".join(f"{a} {m:.3f}" for a, m in medians.items()) + ")")
    power = power_table(tests, drawn, small, n_large_open, n_large_fold0)
    power.to_csv(OUT / "power.csv", index=False)

    print(size[["data_set", "open_fields", "open_villages", "open_fields_in_cells_of_3", "fold0_fields",
                "fold0_villages", "fold0_fields_in_cells_of_3"]].to_string(index=False))
    show = ["test", "input", "data_set", "effect", "se_fold0_redraw", "se_fold0_scaled", "power_redraw",
            "power_scaled", "power_redraw_bonferroni", "assurance_redraw", "mde_redraw", "mde_scaled"]
    print(power[power.data_set == "pooled (mean of 9)"][show].round(3).to_string(index=False))
    print(power[power.data_set != "pooled (mean of 9)"][show].round(3).to_string(index=False))
