"""Scores: how close are the predictions p to the true yields y (both in t/ha)?

All scores use the pooled test fields of one data set (the test rows of all 4 folds together).

A "cell" is a village-season: the fields of one village in one season.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

SEED = 20261029
DRAWS = 2000        # re-draws of villages for each 95 % interval
MIN_CELL = 3        # a cell needs 3 or more fields to count for the rank inside villages
# NOTE: We also could decide for more fields per village! Different question!


# ---------------------------------------------------------------- simple scores

def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def bias(y, p):
    """The mean of (prediction - truth). Above 0: the model says too much."""
    return float(np.mean(p - y))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def cell_mean(values, cells):
    """For each row: the mean of the values of its cell."""
    code, names = pd.factorize(cells)
    return (np.bincount(code, values) / np.bincount(code))[code]


def cell_size(cells):
    """For each row: how many rows its cell has."""
    code, names = pd.factorize(cells)
    return np.bincount(code)[code]


def ratio(a, b):
    return a / b if b > 0 else np.nan


# ---------------------------------------------------------------- the split of R2

# CORE FORMULA DO NOT ADJUST NOR DELETE
def split_r2(y, p, cells):
    """R2 in two parts: between villages and inside villages.

    Write each yield as (the mean of its cell) + (its distance from that mean), and the same
    for each prediction. Then the spread and the error both fall into two parts:

        spread  SST = SSB + SSW        (between cells + inside cells)
        error   SSE = EB  + EW         (of the cell means + inside the cells)

    and   R2 = s * R2_between + (1 - s) * R2_inside,   with s = SSB / SST.
    """
    y_cell, p_cell = cell_mean(y, cells), cell_mean(p, cells)
    sst = np.sum((y - y.mean()) ** 2)
    ssb = np.sum((y_cell - y.mean()) ** 2)
    ssw = np.sum((y - y_cell) ** 2)
    eb = np.sum((y_cell - p_cell) ** 2)
    ew = np.sum(((y - y_cell) - (p - p_cell)) ** 2)
    return {"s": ratio(ssb, sst),
            "r2_between": ratio(ssb - eb, ssb),
            "r2_inside": ratio(ssw - ew, ssw),
            "part_between": ratio(ssb - eb, sst),
            "part_inside": ratio(ssw - ew, sst)}


# ---------------------------------------------------------------- rank inside villages

def centred(values, cells):
    """Each value minus the mean of its cell. Rounded to 9 decimals, so that a model that gives
    one value to all fields of a cell gets exactly 0 (no order inside the cell)."""
    return np.round(values - cell_mean(values, cells), 9)


def spearman(a, b):
    """Rank correlation. No value (nan) when one side is constant."""
    if len(a) == 0 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def rank_inside(y, p, cells):
    """Does the model put the fields of one village in the right order?

    Take the cell mean out of y and out of p. Then ONE rank correlation over all fields of
    cells with 3 or more fields. A model that only knows good and bad villages gets no value.
    """
    big = cell_size(cells) >= MIN_CELL
    return spearman(centred(y[big], cells[big]), centred(p[big], cells[big]))


def weakest_found(y, p, share=0.2):
    """Visit the `share` of fields with the lowest prediction. Which part of the truly weakest
    `share` do we find? Chance finds `share`. Ties go by row order."""
    n = max(1, round(share * len(y)))
    truly_weak = set(np.argsort(y, kind="stable")[:n])
    visited = np.argsort(p, kind="stable")[:n]
    return float(np.mean([row in truly_weak for row in visited]))


# ---------------------------------------------------------------- intervals: re-draw whole villages

def village_draws(villages, draws=DRAWS, seed=SEED): # NOTE: We use the integers of the village indices and then draw them randomly.
    """Re-draws of whole villages (fields of one village are not independent).

    Each re-draw picks villages at random, with replacement, as many as there are.
    Gives W with W[i, row] = how often the village of that row is in re-draw i.
    W[0] = 1 for every row: re-draw 0 is the data as it is.
    """
    names, village_of_row = np.unique(np.asarray(villages), return_inverse=True)
    rng = np.random.default_rng(seed)
    times = np.ones((draws + 1, len(names)))
    for i in range(1, draws + 1):
        picked = rng.integers(0, len(names), len(names))
        times[i] = np.bincount(picked, minlength=len(names))
    return times[:, village_of_row]


def scores_in_draws(y, p, cells, W):
    """RMSE, R2 and the split of R2 in each re-draw (one value per row of W).

    A row that is drawn twice counts twice. A cell lies in one village, so its mean does not
    change in a re-draw.
    """
    y_cell, p_cell = cell_mean(y, cells), cell_mean(p, cells)
    n = W.sum(axis=1)
    mean = (W @ y) / n
    sst = W @ y ** 2 - n * mean ** 2
    ssb = W @ y_cell ** 2 - n * mean ** 2
    ssw = W @ (y - y_cell) ** 2
    sse = W @ (y - p) ** 2
    eb = W @ (y_cell - p_cell) ** 2
    ew = W @ ((y - y_cell) - (p - p_cell)) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"rmse": np.sqrt(sse / n),
                "r2": 1 - sse / sst,
                "s": ssb / sst,
                "r2_between": np.where(ssb > 0, 1 - eb / ssb, np.nan),
                "r2_inside": np.where(ssw > 0, 1 - ew / ssw, np.nan),
                "part_between": (ssb - eb) / sst,
                "part_inside": (ssw - ew) / sst}


def spearman_in_draws(a, b, W):
    """Spearman after repeating each row by its count in W. Sort once, then recalculate the
    tied ranks for each draw. This saves sorting two expanded arrays 2,000 times."""
    if np.isnan(a).any() or np.isnan(b).any():          # a missing value only affects draws containing its row
        times = W.astype(int)
        return np.array([spearman(np.repeat(a, t), np.repeat(b, t)) for t in times]) # spearman
    code_a = np.unique(a, return_inverse=True)[1]       # distinct values in ascending order
    code_b = np.unique(b, return_inverse=True)[1]

    def ranks(code, counts, n):
        size = np.bincount(code, weights=counts)
        # A tie occupies consecutive ranks. Its midpoint minus the overall mean rank (n + 1) / 2 is
        # (count up to this value) - (size of the tie + n) / 2.
        r = np.cumsum(size) - 0.5 * (size + n)
        return r[code], size @ (r * r)

    moments = np.zeros((len(W), 3))
    for i, row in enumerate(W):
        counts = np.ascontiguousarray(row, dtype=float)
        n = counts.sum()
        if n >= 2:
            ra, aa = ranks(code_a, counts, n)
            rb, bb = ranks(code_b, counts, n)
            moments[i] = (ra * counts) @ rb, aa, bb
            moments[i] *= 1 / (n - 1)                  # match the covariance calculation in np.corrcoef
    ab, aa, bb = moments.T
    with np.errstate(invalid="ignore"):                 # empty draws and constant ranks give nan
        return np.clip(ab / np.sqrt(aa) / np.sqrt(bb), -1, 1)


def rank_inside_in_draws(y, p, cells, W):
    """The rank inside villages in each re-draw: repeat each row as often as it is drawn."""
    big = cell_size(cells) >= MIN_CELL
    a, b = centred(y[big], cells[big]), centred(p[big], cells[big])
    return spearman_in_draws(a, b, W[:, big])


def interval(values):
    """95 % interval: the 2.5 % and 97.5 % points of the re-draws (re-draw 0 is not used)."""
    drawn = values[1:][np.isfinite(values[1:])]
    if len(drawn) == 0:
        return np.nan, np.nan
    return float(np.quantile(drawn, 0.025)), float(np.quantile(drawn, 0.975))


def p_value(differences):
    """Two-sided p of a paired difference: twice the share of re-draws on the smaller side of 0."""
    drawn = differences[1:][np.isfinite(differences[1:])]
    tail = min(np.sum(drawn <= 0), np.sum(drawn >= 0))
    return float(min(1.0, 2 * (1 + tail) / (1 + len(drawn))))


def holm(p, family=None):
    """Holm's correction: with many tests, one lucky test must not count as a finding.
    The smallest p is multiplied by the number of tests, the next by one less, and so on."""
    p = np.asarray(p, dtype=float)
    family = max(family or 0, len(p))
    order = np.argsort(p, kind="stable")
    stepped = (family - np.arange(len(p))) * p[order]
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(stepped))
    return adjusted


# ---------------------------------------------------------------- tables

def score_model(y, p, cells, villages, draws=DRAWS):
    """Every score of one model, with 95 % intervals. Rows in the order of the field id."""
    out = {"rmse": rmse(y, p), "bias": bias(y, p), "r2": r2(y, p), **split_r2(y, p, cells),
           "rank_inside": rank_inside(y, p, cells), "weakest_20": weakest_found(y, p),
           "n_fields": len(y), "n_cells": len(set(cells)), "n_villages": len(set(villages)),
           "share_in_large_cells": float(np.mean(cell_size(cells) >= MIN_CELL))}
    W = village_draws(villages, draws)
    drawn = scores_in_draws(y, p, cells, W)
    drawn["rank_inside"] = rank_inside_in_draws(y, p, cells, W)
    for name, values in drawn.items():
        out[f"{name}_low"], out[f"{name}_high"] = interval(values)
    return out


def score_table(pred, by=("data_set", "arm"), draws=DRAWS):
    """One line of scores per data set and model. `pred` has one row per test field and model,
    with the columns field_season_id, y, p, cell, village."""
    lines = []
    pred = pred.sort_values([*by, "field_season_id"], kind="stable")
    for key, part in pred.groupby(list(by), sort=False):
        found = score_model(part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy(), part.village.to_numpy(),
                            draws)
        lines.append({**dict(zip(by, key)), **found})
    return pd.DataFrame(lines)


def paired_table(pred, pairs, draws=DRAWS, family=None):
    """Model a minus model b, on the same fields and the same re-draws, for each data set.
    Gives the difference, its 95 % interval and its p, for RMSE, R2 and the rank inside villages.
    `*_p_holm` = Holm's p over the data sets of one pair."""
    lines = []
    for data_set, part in pred.groupby("data_set", sort=False):
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        y, cells, villages = meta.y.to_numpy(), meta.cell.to_numpy(), meta.village.to_numpy()
        W = village_draws(villages, draws)
        drawn = {}
        for arm in {arm for pair in pairs for arm in pair if arm in wide}:
            drawn[arm] = scores_in_draws(y, wide[arm].to_numpy(), cells, W)
            drawn[arm]["rank_inside"] = rank_inside_in_draws(y, wide[arm].to_numpy(), cells, W)
        for a, b in pairs:
            if a not in wide or b not in wide or wide[[a, b]].isna().any().any():
                continue
            line = {"data_set": data_set, "a": a, "b": b, "n_fields": len(y)}
            for score in ("rmse", "r2", "rank_inside"):
                difference = drawn[a][score] - drawn[b][score]
                line[f"{score}_difference"] = float(difference[0])
                line[f"{score}_low"], line[f"{score}_high"] = interval(difference)
                line[f"{score}_p"] = p_value(difference) if np.isfinite(difference[0]) else 1.0
            rmse_b = drawn[b]["rmse"][0]
            for end in ("difference", "low", "high"):
                name = "rmse_change_percent" + ("" if end == "difference" else f"_{end}")
                line[name] = 100 * line[f"rmse_{end}"] / rmse_b
            lines.append(line)
    out = pd.DataFrame(lines)
    for index in out.groupby(["a", "b"]).groups.values():
        for score in ("rmse", "r2", "rank_inside"):
            out.loc[index, f"{score}_p_holm"] = holm(out.loc[index, f"{score}_p"], max(family or 0, len(index)))
    return out


def rank_table(pred, by=("data_set", "arm"), draws=DRAWS):
    """The rank inside villages of each model with its 95 % interval, and the level scores beside it.
    For a head on a z-score or on a difference from the village mean, only the rank has a meaning."""
    lines = []
    pred = pred.sort_values([*by, "field_season_id"], kind="stable") # sort values for ranking
    for key, part in pred.groupby(list(by), sort=False):
        y, p, cells = part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy()
        drawn = rank_inside_in_draws(y, p, cells, village_draws(part.village.to_numpy(), draws))
        low, high = interval(drawn)
        lines.append({**dict(zip(by, key)), "n_fields": len(y),
                      "n_in_large_cells": int((cell_size(cells) >= MIN_CELL).sum()),
                      "rank_inside": float(drawn[0]), "rank_inside_low": low, "rank_inside_high": high,
                      "r2": r2(y, p), "bias": bias(y, p), "rmse": rmse(y, p)})
    return pd.DataFrame(lines)


def paired_rank(pred, pairs, draws=DRAWS, family=None):
    """Rank inside villages of model a minus model b, on the same fields and re-draws.
    A model with no order inside villages counts as rank 0."""
    lines = []
    for data_set, part in pred.groupby("data_set", sort=False):
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        y, cells = meta.y.to_numpy(), meta.cell.to_numpy()
        W = village_draws(meta.village.to_numpy(), draws)
        drawn = {}
        for a, b in pairs:
            if a not in wide or b not in wide or wide[[a, b]].isna().any().any():
                continue
            for arm in (a, b):
                if arm not in drawn:
                    drawn[arm] = np.nan_to_num(rank_inside_in_draws(y, wide[arm].to_numpy(), cells, W), nan=0.0)
            difference = drawn[a] - drawn[b]
            low, high = interval(difference)
            lines.append({"data_set": data_set, "a": a, "b": b, "rank_a": float(drawn[a][0]),
                          "rank_b": float(drawn[b][0]), "difference": float(difference[0]), "low": low,
                          "high": high, "p": p_value(difference) if np.isfinite(difference[0]) else 1.0})
    out = pd.DataFrame(lines)
    for index in out.groupby(["a", "b"]).groups.values():
        out.loc[index, "p_holm"] = holm(out.loc[index, "p"], max(family or 0, len(index)))
    return out


def pooled_effect(pred, a, b, draws=DRAWS):
    """One number over all data sets: the mean relative RMSE change of model a against model b, in %,
    with a 95 % interval. Each data set has its own re-draws (seed [SEED, its alphabetical place])."""
    ratios = []
    for index, (data_set, part) in enumerate(sorted(pred.groupby("data_set"), key=lambda item: item[0])):
        wide = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
        if a not in wide or b not in wide or wide[[a, b]].isna().any().any():
            continue
        meta = part.drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
        y, cells = meta.y.to_numpy(), meta.cell.to_numpy()
        W = village_draws(meta.village.to_numpy(), draws, seed=[SEED, index])
        rmse_a = scores_in_draws(y, wide[a].to_numpy(), cells, W)["rmse"]
        rmse_b = scores_in_draws(y, wide[b].to_numpy(), cells, W)["rmse"]
        ratios.append(rmse_a / rmse_b - 1)
    pooled = 100 * np.mean(ratios, axis=0)
    low, high = interval(pooled)
    return {"a": a, "b": b, "data_sets": len(ratios), "percent": float(pooled[0]), "low": low, "high": high,
            "p": p_value(pooled)}


def shuffle_flags(scores, sigmas=4.0):
    """Leak test. With shuffled yields no model can have skill. A score farther from 0 than
    chance allows is a flag: R2 above sigmas^2 / n, or |rank inside| above sigmas * sqrt(1.5 / m)
    (n = fields, m = fields in cells of 3 or more)."""
    out = scores[["data_set", "arm", "n_fields", "r2", "rank_inside"]].copy()
    large = (scores.share_in_large_cells * scores.n_fields).clip(lower=1)
    out["r2_limit"] = sigmas ** 2 / scores.n_fields
    out["rank_limit"] = sigmas * np.sqrt(1.5 / large)
    out["flag"] = (out.r2 > out.r2_limit) | (out.rank_inside.abs() > out.rank_limit)
    return out
