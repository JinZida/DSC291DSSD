"""12  Inside and between villages: why does a head on "c" carry better to a new country?

The theory (from an outside review). Write the yield of field i in village-season v of country c as
    y = a_c + a_v + b'x + e.
Taking the village-season mean out of y and x takes a_c and a_v away:  y - ybar_v = b'(x - xbar_v) + e.
A least-squares slope on all fields mixes the slopes of the levels: inside cells (W), between cells
of one data set (V), between data sets (D):
    b_pooled = (S_W + S_V + S_D)^-1 (S_W b_W + S_V b_V + S_D b_D)      (S = cross products of x at each level)
The rank inside villages of p = b'x depends on b only. So: if b_W is alike in every country and b_V,
b_D are not, a head that learns b_W (target "c") carries better to a new country than a head on tonnes,
and inside one data set the gain is small.

The tests use the data and the predictions we have. No new model: only small least-squares fits.
    E1  the interaction. From the predictions of piece 06 (run "new"): for input X (A1, M, GL) and target
        t (c, z), (rank of X_t - rank of X) in a new country minus the same at home (village folds).
        Same fields, same 2,000 re-draws of villages: the four ranks are paired. Holm over the 9 data sets;
        the mean over the data sets with re-draws of their own (seed [SEED, place in name order]).
        Side check: under a normal law rank = (6 / pi) arcsin(r / 2), r = the Pearson correlation inside.
    E2  the slopes at each level, on the 10 season numbers A1 (each clipped to its 1st-99th percentile
        and scaled to mean 0, spread 1 over all open fields). For each data set: inside cells, between
        cells (cell means, weighted by cell size) and all together; one number at a time ("single") and
        all 10 in one fit ("multi"). The identity above, checked to the last digits. Over all 11 data
        sets: the three levels (W, V, D). Then: are the inside slopes more alike over the 9 data sets than
        the between slopes? (spread, signs, DerSimonian-Laird tau^2 with village re-draw errors, cosines of
        the 10-number slopes, Cochran's Q for vectors), a Hausman check per data set, and the transfer of
        each level's slope to the fields of other data sets and of a held-out country.
    E3  why Malawi 2023 and not Kenya: one line of facts per data set (sizes, the share s, the spread
        inside cells, how much of each A1 number varies inside cells, the S1+ scores, the position facts
        of the open copy) and rank correlations over the 9 data sets (n = 9: a description, not a test).

Writes results/12_within_between/: e1_interaction.csv, e1_pooled.csv, e1_pearson_rank.csv,
e2_slopes.csv, e2_identity.csv, e2_pool_levels.csv, e2_heterogeneity.csv, e2_multivariate.csv,
e2_hausman.csv, e2_transfer_pairs.csv, e2_transfer.csv, e2_transfer_pooled.csv,
e3_data_sets.csv, e3_feature_shares.csv, e3_rank_correlations.csv
Run from the repository folder:   python experiments/12_within_between.py      (about 15 minutes)
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from threadpoolctl import threadpool_limits

from crop import data, features, scores, splits

OUT = Path("results/12_within_between")
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]           # Burundi and Uganda only train
PICTURES = ["A1", "M", "GL"]
HARMONISED = ["c", "z"]
HEADS = [name + kind for name in PICTURES for kind in ["", "z", "c"]]
SETTINGS = ["country", "village"]
LEVELS = ["within", "between", "pooled"]
GAINS = ["gain_country", "gain_village", "interaction"]


# ---------------------------------------------------------------- shared helpers

def a1_scaled(fields):
    """A1 for the open fields: each column clipped to its 1st-99th percentile and scaled to mean 0, spread 1,
    over all open fields (mtci is a ratio: a few values are huge)."""
    A1 = features.season_table(features.monthly_table(data.load_pictures())).reindex(fields.field_season_id)
    X = A1.to_numpy()
    low, high = np.nanquantile(X, [0.01, 0.99], axis=0)
    X = np.clip(X, low, high)
    X = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0))
    return (X - X.mean(axis=0)) / X.std(axis=0), list(A1.columns)


def group_means(X, groups):
    """For each row: the mean of each column over the rows of its group."""
    code, names = pd.factorize(groups)
    count = np.bincount(code)
    return np.column_stack([np.bincount(code, column) / count for column in X.T])[code]


def with_interval(line, name, values):
    """Put the value (re-draw 0), its 95 % interval and its p (is it 0?) into `line`."""
    line[name] = float(values[0])
    line[f"{name}_low"], line[f"{name}_high"] = scores.interval(values)
    line[f"{name}_p"] = scores.p_value(values) if np.isfinite(values[0]) else 1.0
    return line


def add_holm(table, by, measures):
    """Holm's p over the 9 data sets, inside each group of `by`."""
    for _, index in table.groupby(by).groups.items():
        for measure in measures:
            table.loc[index, f"{measure}_p_holm"] = scores.holm(table.loc[index, f"{measure}_p"].to_numpy(),
                                                                len(data.SCORED))
    return table


def pooled_lines(pooled, keys):
    """The mean over the data sets in each re-draw, with its interval and p. `pooled` = {key: [arrays]}."""
    return pd.DataFrame([with_interval({**dict(zip(keys, key)), "data_sets": len(arrays)}, "mean",
                                       np.mean(arrays, axis=0)) for key, arrays in pooled.items()])


# ---------------------------------------------------------------- E1 the interaction

def load_heads():
    """The 9 heads of piece 06 (run "new"), in both settings."""
    return pd.read_parquet("results/06_targets/predictions.parquet",
                           columns=["field_season_id", "data_set", "village", "cell", "setting", "arm", "y", "p"],
                           filters=[("run", "==", "new"), ("arm", "in", HEADS)])


def paired_heads(part):
    """The predictions of one data set as one table per setting, on the fields that BOTH settings score
    (sorted by id). Also the facts of these fields, and how many fields only one setting scores."""
    wide = {s: part[part.setting == s].pivot(index="field_season_id", columns="arm", values="p") for s in SETTINGS}
    both = wide["country"].index.intersection(wide["village"].index).sort_values()
    only_one = len(wide["country"].index.union(wide["village"].index)) - len(both)
    facts = {s: part[part.setting == s].drop_duplicates("field_season_id").set_index("field_season_id").loc[both]
             for s in SETTINGS}
    same_y = bool(np.array_equal(facts["country"].y.to_numpy(), facts["village"].y.to_numpy()))
    return {s: wide[s].loc[both] for s in SETTINGS}, facts["village"], only_one, same_y


def head_ranks(wide, meta, W):
    """The rank inside villages of each head in each setting and re-draw. No order inside villages counts as 0."""
    y, cells = meta.y.to_numpy(), meta.cell.to_numpy()
    return {(s, arm): np.nan_to_num(scores.rank_inside_in_draws(y, wide[s][arm].to_numpy(), cells, W), nan=0.0)
            for s in SETTINGS for arm in HEADS}


def gains(ranks, name, kind):
    """In each re-draw: the gain of target `kind` over tonnes in a new country, at home, and their difference."""
    country = ranks["country", name + kind] - ranks["country", name]
    village = ranks["village", name + kind] - ranks["village", name]
    return {"gain_country": country, "gain_village": village, "interaction": country - village}


def interaction(heads):
    """E1: the interaction for each data set, input and target, and the mean over the 9 data sets."""
    lines, pooled = [], {}
    for index, data_set in enumerate(sorted(data.SCORED)):
        wide, meta, only_one, same_y = paired_heads(heads[heads.data_set == data_set])
        villages = meta.village.to_numpy()
        ranks = head_ranks(wide, meta, scores.village_draws(villages))
        ranks_own = head_ranks(wide, meta, scores.village_draws(villages, seed=[scores.SEED, index]))
        for name in PICTURES:
            for kind in HARMONISED:
                line = {"data_set": data_set, "input": name, "target": kind, "n_fields": len(meta),
                        "fields_in_one_setting_only": only_one, "same_y_in_both": same_y,
                        "n_in_large_cells": int((scores.cell_size(meta.cell.to_numpy()) >= scores.MIN_CELL).sum()),
                        "rank_country_tonnes": ranks["country", name][0],
                        "rank_country_target": ranks["country", name + kind][0],
                        "rank_village_tonnes": ranks["village", name][0],
                        "rank_village_target": ranks["village", name + kind][0]}
                for measure, values in gains(ranks, name, kind).items():
                    with_interval(line, measure, values)
                lines.append(line)
                for measure, values in gains(ranks_own, name, kind).items():
                    pooled.setdefault((name, kind, measure), []).append(values)
        print(f"  E1 {data_set}: {len(meta):,} fields in both settings, {only_one} in one only")
    table = add_holm(pd.DataFrame(lines), ["input", "target"], GAINS)
    return table, pooled_lines(pooled, ["input", "target", "measure"])


def pearson_and_rank(heads):
    """Side check of the theory: under a normal law rank = (6 / pi) arcsin(r / 2), with r the Pearson
    correlation inside villages (cells of 3+). How close is it for the 9 heads of piece 06?"""
    lines = []
    for (setting, data_set, arm), part in heads.groupby(["setting", "data_set", "arm"], sort=False):
        part = part.sort_values("field_season_id")
        y, p, cells = part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy()
        big = scores.cell_size(cells) >= scores.MIN_CELL
        a, b = scores.centred(y[big], cells[big]), scores.centred(p[big], cells[big])
        r = float(np.corrcoef(a, b)[0, 1]) if np.ptp(b) > 0 else np.nan
        lines.append({"setting": setting, "data_set": data_set, "arm": arm, "pearson_inside": r,
                      "rank_inside": scores.rank_inside(y, p, cells),
                      "rank_from_pearson": 6 / np.pi * np.arcsin(r / 2)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- E2 the slopes at each level

def level_parts(X, y, cells):
    """Each row in two parts: the mean of its cell, and its distance from that mean (for X and for y)."""
    X_cell, y_cell = group_means(X, cells), scores.cell_mean(y, cells)
    return X - X_cell, y - y_cell, X_cell, y_cell


def outer_rows(A):
    """For each row: the outer product of the row with itself, flat."""
    return (A[:, :, None] * A[:, None, :]).reshape(len(A), -1)


def slopes_in_draws(X, y, cells, W):
    """The slopes inside cells, between cells and all together, in each re-draw of villages (row 0 = the data).
    "multi" = all numbers in one fit, "single" = one number at a time. A cell lies in one village, so its
    mean does not change in a re-draw; only the mean over all rows does."""
    Xw, yw, Xb, yb = level_parts(X, y, cells)
    k, n = X.shape[1], W.sum(axis=1)
    S_w, c_w = (W @ outer_rows(Xw)).reshape(-1, k, k), W @ (Xw * yw[:, None])
    mean_x, mean_y = (W @ Xb) / n[:, None], (W @ yb) / n
    S_b = (W @ outer_rows(Xb)).reshape(-1, k, k) - n[:, None, None] * mean_x[:, :, None] * mean_x[:, None, :]
    c_b = W @ (Xb * yb[:, None]) - n[:, None] * mean_x * mean_y[:, None]
    solve = lambda S, c: np.linalg.solve(S, c[..., None])[..., 0]
    diagonal = lambda S: np.diagonal(S, axis1=1, axis2=2)
    multi = {"within": solve(S_w, c_w), "between": solve(S_b, c_b), "pooled": solve(S_w + S_b, c_w + c_b)}
    single = {"within": c_w / diagonal(S_w), "between": c_b / diagonal(S_b),
              "pooled": (c_w + c_b) / (diagonal(S_w) + diagonal(S_b))}
    return {"multi": multi, "single": single}


def ols(X, y):
    """Least-squares slope with a constant (the constant is dropped)."""
    return np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0][1:]


def identity_check(X, y, cells):
    """b_pooled from one least-squares fit, and from (S_W + S_B)^-1 (S_W b_W + S_B b_B): the largest gap
    (all numbers in one fit, and one number at a time)."""
    Xw, yw, Xb, yb = level_parts(X, y, cells)
    Xb, yb = Xb - X.mean(axis=0), yb - y.mean()
    S_w, S_b = Xw.T @ Xw, Xb.T @ Xb
    b_w, b_b = np.linalg.solve(S_w, Xw.T @ yw), np.linalg.solve(S_b, Xb.T @ yb)
    mixed = np.linalg.solve(S_w + S_b, S_w @ b_w + S_b @ b_b)
    direct = ols(X, y)
    d_w, d_b = np.diag(S_w), np.diag(S_b)
    single_mixed = (d_w * (Xw.T @ yw / d_w) + d_b * (Xb.T @ yb / d_b)) / (d_w + d_b)
    single_direct = np.array([ols(X[:, [j]], y)[0] for j in range(X.shape[1])])
    return {"multi_largest_gap": float(np.max(np.abs(mixed - direct))),
            "multi_largest_slope": float(np.max(np.abs(direct))),
            "single_largest_gap": float(np.max(np.abs(single_mixed - single_direct))),
            "single_largest_slope": float(np.max(np.abs(single_direct)))}


def pool_levels(X, y, data_set, cells, names):
    """Over all 11 data sets, three levels: inside cells (W), between cells of one data set (V), between data
    sets (D). For each A1 number: its share of spread at each level, the slope there, the part of the pooled
    slope it gives. Also the share of the spread of y at each level, and the identity with three levels."""
    X_cell, y_cell = group_means(X, cells), scores.cell_mean(y, cells)
    X_set, y_set = group_means(X, data_set), scores.cell_mean(y, data_set)
    parts = {"W": (X - X_cell, y - y_cell), "V": (X_cell - X_set, y_cell - y_set),
             "D": (X_set - X.mean(axis=0), y_set - y.mean())}
    S = {level: A.T @ A for level, (A, a) in parts.items()}
    c = {level: A.T @ a for level, (A, a) in parts.items()}
    total = sum(np.diag(S[level]) for level in parts)
    lines = []
    for j, name in enumerate(names):
        line = {"feature": name}
        for level in parts:
            share, slope = S[level][j, j] / total[j], c[level][j] / S[level][j, j]
            line.update({f"share_{level}": share, f"slope_{level}": slope, f"part_{level}": share * slope})
        line["slope_pooled"] = ols(X[:, [j]], y)[0]
        line["contextual_V_minus_W"] = line["slope_V"] - line["slope_W"]
        line["contextual_D_minus_W"] = line["slope_D"] - line["slope_W"]
        means = pd.DataFrame({"x": X[:, j], "y": y, "set": data_set}).groupby("set").mean()
        line["slope_D_unweighted"] = ols(means[["x"]].to_numpy(), means.y.to_numpy())[0]
        lines.append(line)
    sst = np.sum((y - y.mean()) ** 2)
    y_shares = {f"y_share_{level}": float(a @ a / sst) for level, (A, a) in parts.items()}
    b_w, b_v = np.linalg.solve(S["W"], c["W"]), np.linalg.solve(S["V"], c["V"])
    mixed = np.linalg.solve(S["W"] + S["V"] + S["D"], S["W"] @ b_w + S["V"] @ b_v + c["D"])
    gap = {"data_set": "all 11 (three levels)", "multi_largest_gap": float(np.max(np.abs(mixed - ols(X, y)))),
           "multi_largest_slope": float(np.max(np.abs(ols(X, y))))}
    return pd.DataFrame(lines), y_shares, gap


def level_slopes(fields, X):
    """The slopes of each scored data set in 2,000 re-draws of its villages (seed [SEED, place in name order])."""
    found = {}
    for index, data_set in enumerate(sorted(data.SCORED)):
        rows = (fields.data_set == data_set).to_numpy()
        df = fields[rows]
        W = scores.village_draws(df.village.to_numpy(), seed=[scores.SEED, index])
        found[data_set] = slopes_in_draws(X[rows], df.yield_t_ha.to_numpy(), df.cell.to_numpy(), W)
    return found


def slope_table(found, names, sd_y):
    """One line per data set, fit, level and A1 number: the slope, its spread in the re-draws (se), its interval."""
    lines = []
    for data_set, fits in found.items():
        for fit, levels in fits.items():
            for level, B in levels.items():
                for j, name in enumerate(names):
                    low, high = scores.interval(B[:, j])
                    lines.append({"data_set": data_set, "fit": fit, "level": level, "feature": name,
                                  "slope": B[0, j], "se": np.std(B[1:, j], ddof=1), "low": low, "high": high,
                                  "sd_y": sd_y[data_set]})
    return pd.DataFrame(lines)


def dersimonian_laird(b, se):
    """Random-effects summary of one slope over the data sets: the mean, Cochran's Q, tau^2 (DerSimonian-Laird), I^2."""
    w = 1 / se ** 2
    fixed = np.sum(w * b) / np.sum(w)
    q, df = float(np.sum(w * (b - fixed) ** 2)), len(b) - 1
    tau2 = max(0.0, (q - df) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    w_re = 1 / (se ** 2 + tau2)
    mean = float(np.sum(w_re * b) / np.sum(w_re))
    return {"mean_re": mean, "mean_re_se": float(np.sqrt(1 / np.sum(w_re))), "q": q, "q_p": float(chi2.sf(q, df)),
            "tau2": tau2, "tau": np.sqrt(tau2), "tau_over_abs_mean": np.sqrt(tau2) / abs(mean),
            "i2": max(0.0, (q - df) / q) if q > 0 else 0.0}


def heterogeneity(slopes):
    """For each fit, level and A1 number: how alike are the 9 data sets? Two scales: t/ha per spread of x,
    and spreads of y (the data set's own) per spread of x."""
    lines = []
    for scale in ["t_ha", "sd_y"]:
        for (fit, level, feature), part in slopes.groupby(["fit", "level", "feature"], sort=False):
            divide = part.sd_y.to_numpy() if scale == "sd_y" else 1.0
            b, se = part.slope.to_numpy() / divide, part.se.to_numpy() / divide
            positive = int((b > 0).sum())
            lines.append({"scale": scale, "fit": fit, "level": level, "feature": feature, "data_sets": len(b),
                          "mean": b.mean(), "sd_across": b.std(ddof=1), "positive": positive,
                          "negative": len(b) - positive, "same_sign_share": max(positive, len(b) - positive) / len(b),
                          **dersimonian_laird(b, se)})
    return pd.DataFrame(lines)


def mean_cosine(B):
    """B: (data sets, re-draws, numbers). In each re-draw: the mean cosine over all pairs of data sets."""
    unit = B / np.linalg.norm(B, axis=2, keepdims=True)
    return np.mean([np.sum(unit[i] * unit[j], axis=1) for i, j in combinations(range(len(B)), 2)], axis=0)


def multivariate_q(b, covariances):
    """Cochran's Q for vectors: are the 10-number slopes of the data sets the same, given their noise?"""
    inverse = [np.linalg.pinv(v) for v in covariances]
    mean = np.linalg.solve(sum(inverse), sum(P @ x for P, x in zip(inverse, b)))
    q = float(sum((x - mean) @ P @ (x - mean) for P, x in zip(inverse, b)))
    df = (len(b) - 1) * len(mean)
    return q, df, float(chi2.sf(q, df))


def multivariate_summary(found, sd_y):
    """The 10-number slopes over the 9 data sets: the mean cosine of each level (with its interval from the
    re-draws), within minus between, and Cochran's Q for vectors in both scales."""
    order = sorted(found)
    cosine, lines = {}, []
    for level in LEVELS:
        B = np.stack([found[d]["multi"][level] for d in order])
        cosine[level] = mean_cosine(B)
        line = with_interval({"level": level}, "mean_cosine", cosine[level])
        for scale in ["t_ha", "sd_y"]:
            scaled = B / np.array([sd_y[d] if scale == "sd_y" else 1.0 for d in order])[:, None, None]
            q, df, p = multivariate_q(scaled[:, 0], [np.cov(part[1:].T) for part in scaled])
            line.update({f"q_{scale}": q, f"df_{scale}": df, f"q_p_{scale}": p, f"q_over_df_{scale}": q / df})
        lines.append(line)
    lines.append(with_interval({"level": "within minus between"}, "mean_cosine", cosine["within"] - cosine["between"]))
    lines.append(with_interval({"level": "within minus pooled"}, "mean_cosine", cosine["within"] - cosine["pooled"]))
    return pd.DataFrame(lines)


def hausman(found):
    """Per data set: is the slope inside cells the same as the between slope, or as the pooled slope?
    All 10 numbers at once; the covariance of the difference comes from the re-draws."""
    lines = []
    for data_set, fits in found.items():
        for other in ["between", "pooled"]:
            D = fits["multi"]["within"] - fits["multi"][other]
            h = float(D[0] @ np.linalg.pinv(np.cov(D[1:].T)) @ D[0])
            single = fits["single"]["within"] - fits["single"][other]
            z = single[0] / single[1:].std(axis=0, ddof=1)
            lines.append({"data_set": data_set, "within_against": other, "h": h, "df": D.shape[1],
                          "p": float(chi2.sf(h, D.shape[1])), "single_numbers_apart": int((np.abs(z) > 1.96).sum()),
                          "single_largest_abs_z": float(np.max(np.abs(z)))})
    return pd.DataFrame(lines)


def level_fits(X, y, cells):
    """The three slopes (inside cells, between cells, all together) of the given rows, all numbers in one fit."""
    Xw, yw, Xb, yb = level_parts(X, y, cells)
    return {"within": np.linalg.lstsq(Xw, yw, rcond=None)[0], "between": ols(Xb, yb), "pooled": ols(X, y)}


def transfer_pairs(fields, X):
    """Slopes learned on data set j, used on the fields of data set i (i not j): the rank inside villages of i."""
    fits, lines = {}, []
    for data_set in data.SCORED:
        rows = (fields.data_set == data_set).to_numpy()
        fits[data_set] = level_fits(X[rows], fields.yield_t_ha.to_numpy()[rows], fields.cell.to_numpy()[rows])
    for target in data.SCORED:
        rows = (fields.data_set == target).to_numpy()
        y, cells = fields.yield_t_ha.to_numpy()[rows], fields.cell.to_numpy()[rows]
        for source in data.SCORED:
            line = {"target": target, "source": source, "in_sample": target == source}
            for level, b in fits[source].items():
                line[f"rank_{level}"] = scores.rank_inside(y, X[rows] @ b, cells)
            lines.append(line)
    return pd.DataFrame(lines)


def transfer_country(fields, X):
    """The three slopes learned on all other countries (least squares), used on a held-out country.
    Rank inside villages with 2,000 re-draws (seed [SEED, place in name order]); W - pooled, W - between."""
    y, cells, lines, pooled = fields.yield_t_ha.to_numpy(), fields.cell.to_numpy(), [], {}
    p = {}
    for country in HELD:
        train, test = splits.country_split(fields, country)
        for level, b in level_fits(X[train], y[train], cells[train]).items():
            p.setdefault(level, np.full(len(y), np.nan))[test] = X[test] @ b
    for index, data_set in enumerate(sorted(data.SCORED)):
        rows = (fields.data_set == data_set).to_numpy()
        W = scores.village_draws(fields.village.to_numpy()[rows], seed=[scores.SEED, index])
        ranks = {level: np.nan_to_num(scores.rank_inside_in_draws(y[rows], p[level][rows], cells[rows], W), nan=0.0)
                 for level in LEVELS}
        line = {"data_set": data_set, **{f"rank_{level}": ranks[level][0] for level in LEVELS}}
        for a, b in [("within", "pooled"), ("within", "between")]:
            with_interval(line, f"{a}_minus_{b}", ranks[a] - ranks[b])
            pooled.setdefault((f"{a}_minus_{b}",), []).append(ranks[a] - ranks[b])
        for level in LEVELS:
            pooled.setdefault((f"rank_{level}",), []).append(ranks[level])
        lines.append(line)
    table = add_holm(pd.DataFrame(lines).assign(family="all"), ["family"], ["within_minus_pooled", "within_minus_between"])
    return table.drop(columns="family"), pooled_lines(pooled, ["measure"])


# ---------------------------------------------------------------- E3 why Malawi 2023 and not Kenya

def position_facts(fields):
    """Per open field: polygon or point, intercropped, linked to a second source, and from the data file's
    pictures the number of clear season months and the median number of pixels of a clear month."""
    labels = data.query("select field_season_id, geometry_type, intercropped_flag, identity_status from labels")
    months = data.query("""
        select field_season_id, count(*) as clear_months, median(n_pixels) as pixels
        from monthly_clearest where which_year = 'this_season' and status = 'clear'
        group by field_season_id""")
    facts = fields[["field_season_id", "data_set"]].merge(labels, how="left").merge(months, how="left")
    facts["clear_months"] = facts.clear_months.fillna(0)
    return facts


def within_fit_r2(X, y, cells):
    """In-sample R2 of least squares on all A1 numbers inside cells and between cells, corrected for the
    number of slopes (is there a straight-line signal in A1 at all, at each level?)."""
    Xw, yw, Xb, yb = level_parts(X, y, cells)
    n, groups, k = len(y), len(set(cells)), X.shape[1]
    ssw, ssb = yw @ yw, np.sum((yb - y.mean()) ** 2)
    error_w = yw - Xw @ np.linalg.lstsq(Xw, yw, rcond=None)[0]
    error_b = yb - y.mean() - (Xb - X.mean(axis=0)) @ ols(Xb, yb)
    return {"fit_r2_within": 1 - (error_w @ error_w / (n - groups - k)) / (ssw / (n - groups)),
            "fit_r2_between": 1 - (error_b @ error_b / (groups - 1 - k)) / (ssb / (groups - 1))}


def data_set_facts(fields, X, names):
    """E3: one line of facts per scored data set, and the share of each A1 number that varies inside cells."""
    ladder = pd.read_csv("results/04_ladder/metrics.csv")
    s1 = ladder[(ladder.run == "new") & (ladder.arm == "S1+")].set_index("data_set")
    ranks = pd.read_csv("results/06_targets/ranks.csv").set_index(["setting", "data_set", "arm"]).rank_inside
    ceiling = pd.read_csv("results/08_why/ceiling.csv").drop_duplicates(["data_set", "scope"]).set_index(["data_set", "scope"])
    facts = position_facts(fields)
    lines, shares = [], []
    for data_set in data.SCORED:
        rows = (fields.data_set == data_set).to_numpy()
        y, cells = fields.yield_t_ha.to_numpy()[rows], fields.cell.to_numpy()[rows]
        Xw, yw, Xb, yb = level_parts(X[rows], y, cells)
        size = pd.Series(cells).value_counts()
        w_x = np.sum(Xw ** 2, axis=0) / np.sum((X[rows] - X[rows].mean(axis=0)) ** 2, axis=0)
        here = facts[facts.data_set == data_set]
        line = {"data_set": data_set, "country": fields.country_iso3[rows].iloc[0], "n_fields": int(rows.sum()),
                "n_cells": len(size), "n_villages": fields.village[rows].nunique(),
                "fields_per_cell_mean": size.mean(), "fields_per_cell_median": size.median(),
                "share_in_cells_3plus": float(np.mean(scores.cell_size(cells) >= scores.MIN_CELL)),
                "s": scores.split_r2(y, y, cells)["s"], "sd_y_total": y.std(ddof=1),
                "sd_y_within": np.sqrt(yw @ yw / (len(y) - len(size))),
                "w_x_mean": w_x.mean(), "w_x_min": w_x.min(), "w_x_max": w_x.max(),
                **within_fit_r2(X[rows], y, cells),
                "s1_r2_inside": s1.r2_inside[data_set], "s1_rank_inside": s1.rank_inside[data_set],
                "s1_r2_between": s1.r2_between[data_set],
                "rank_A1c_village": ranks["village", data_set, "A1c"], "rank_A1c_country": ranks["country", data_set, "A1c"],
                "rank_GLc_village": ranks["village", data_set, "GLc"], "rank_GLc_country": ranks["country", data_set, "GLc"],
                "polygon_share": float(np.mean(here.geometry_type == "polygon")),
                "pixels_median": float(here.pixels.median()),
                "intercropped_share": float(np.mean(here.intercropped_flag == True)),
                "linked_share": float(np.mean(here.identity_status == "linked_confident")),
                "clear_months_mean": float(here.clear_months.mean()),
                "cut_reliability_all": ceiling.reliability.get((data_set, "all"), np.nan),
                "cut_reliability_inside": ceiling.reliability.get((data_set, "inside"), np.nan)}
        lines.append(line)
        shares += [{"data_set": data_set, "feature": name, "w_x": w_x[j]} for j, name in enumerate(names)]
    return pd.DataFrame(lines), pd.DataFrame(shares)


def rank_correlations(table):
    """Spearman correlation over the 9 data sets between each outcome and each candidate (n = 9: a description)."""
    outcomes = ["s1_r2_inside", "s1_rank_inside", "rank_GLc_country"]
    candidates = ["n_fields", "n_cells", "fields_per_cell_mean", "s", "sd_y_total", "sd_y_within", "w_x_mean",
                  "fit_r2_within", "fit_r2_between", "polygon_share", "pixels_median", "intercropped_share",
                  "linked_share", "clear_months_mean"]
    lines = []
    for outcome in outcomes:
        for candidate in candidates:
            rho, p = spearmanr(table[outcome], table[candidate])
            lines.append({"outcome": outcome, "candidate": candidate, "spearman": rho, "p_rough": p, "n": len(table)})
    return pd.DataFrame(lines)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fields = data.load_fields()                      # open fields only: fold 0 and its 2 km ring are not here
    X, names = a1_scaled(fields)
    scored = fields.data_set.isin(data.SCORED).to_numpy()
    sd_y = fields[scored].groupby("data_set").yield_t_ha.std()

    with threadpool_limits(4):
        print("E1 the interaction")
        heads = load_heads()
        e1, e1_pooled = interaction(heads)
        e1.to_csv(OUT / "e1_interaction.csv", index=False)
        e1_pooled.to_csv(OUT / "e1_pooled.csv", index=False)
        pearson_and_rank(heads).to_csv(OUT / "e1_pearson_rank.csv", index=False)
        del heads

        print("E2 the slopes at each level")
        identity = pd.DataFrame([{"data_set": d, **identity_check(X[(fields.data_set == d).to_numpy()],
                                                                   fields.yield_t_ha[fields.data_set == d].to_numpy(),
                                                                   fields.cell[fields.data_set == d].to_numpy())}
                                 for d in data.SCORED])
        levels, y_shares, gap = pool_levels(X, fields.yield_t_ha.to_numpy(), fields.data_set.to_numpy(),
                                            fields.cell.to_numpy(), names)
        pd.concat([identity, pd.DataFrame([gap])], ignore_index=True).to_csv(OUT / "e2_identity.csv", index=False)
        levels.assign(**y_shares).to_csv(OUT / "e2_pool_levels.csv", index=False)
        found = level_slopes(fields, X)
        slopes = slope_table(found, names, sd_y)
        slopes.to_csv(OUT / "e2_slopes.csv", index=False)
        hetero = heterogeneity(slopes)
        hetero.to_csv(OUT / "e2_heterogeneity.csv", index=False)
        multi = multivariate_summary(found, sd_y)
        multi.to_csv(OUT / "e2_multivariate.csv", index=False)
        hausman(found).to_csv(OUT / "e2_hausman.csv", index=False)
        pairs = transfer_pairs(fields, X)
        pairs.to_csv(OUT / "e2_transfer_pairs.csv", index=False)
        transfer, transfer_pooled = transfer_country(fields, X)
        transfer.to_csv(OUT / "e2_transfer.csv", index=False)
        transfer_pooled.to_csv(OUT / "e2_transfer_pooled.csv", index=False)

        print("E3 why Malawi 2023 and not Kenya")
        table, shares = data_set_facts(fields, X, names)
        table.to_csv(OUT / "e3_data_sets.csv", index=False)
        shares.to_csv(OUT / "e3_feature_shares.csv", index=False)
        rank_correlations(table).to_csv(OUT / "e3_rank_correlations.csv", index=False)

    pd.set_option("display.width", 200)
    print(e1.pivot_table(index="data_set", columns=["input", "target"], values="interaction").round(3))
    print(e1_pooled.round(3).to_string(index=False))
    print(identity.round(12).to_string(index=False))
    print(multi.round(3).to_string(index=False))
    print(transfer_pooled.round(3).to_string(index=False))
    off = pairs[~pairs.in_sample]
    print("transfer to other data sets, mean rank inside:", off[[f"rank_{level}" for level in LEVELS]].mean().round(3).to_dict())
    print(table.round(3).T.to_string())
