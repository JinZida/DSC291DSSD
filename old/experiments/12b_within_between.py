"""12b  Inside and between villages: which slope does a model carry to a new country?

The idea of an outside review. Write the yield of field i in village v of country c as
    y = a_c + a_vc + b'x + e
Taking the village mean out of y and of x removes both levels:  y - ybar_v = b'(x - xbar_v) + e.
The claim: "a slope learned inside villages carries to a new country better than a slope learned
from the differences between places". Here we test it on the data and the predictions we have.
No new model is trained, except small least-squares fits on the 10 season numbers A1.

E1  THE INTERACTION. Piece 06 gives each head two settings: a new country (train on the other
    countries) and the own country (village folds). For input X (A1, M, GL) and target t (c, z):
        DiD = [rank(X_t) - rank(X)] in a new country - [rank(X_t) - rank(X)] in the own country
    The 4 ranks of one data set use the same fields and the same re-draws of villages.
    Holm over the 9 data sets; one pooled mean (data set i gets the re-draw seed [SEED, i]).
E2  LEVEL SLOPES (A1, least squares). For each data set: the slope inside cells (W), between cells
    (B, the cell means, each counted once per field) and pooled (P), one feature at a time and all 10
    together. The exact rule  b_P = (S_W + S_B)^-1 (S_W b_W + S_B b_B)  is checked. Then: are the inside
    slopes more alike over the 9 data sets than the between slopes? (spread, signs, DerSimonian-Laird
    tau^2 with village re-draw errors, mean cosine of the slope vectors). A Hausman-type test per data
    set. The four levels (country, data set, village, field) of the pooled slope of each training pool.
E3  WHY do some data sets rank inside villages and others not? One line per data set: size and groups,
    where the spread of y lies, how much A1 varies inside cells, the scores of S1+ (piece 04), places,
    crops. Rank correlations over the 9 data sets (n = 9: a description, not a test). The rank inside
    groups of four sizes (OAF site, village-season, region-season, data set-season).
E3b A second review names reasons (intercropping, plot size, points, terraces, two seasons). What does
    the data file say? What does the flag "strict" mean? S1+ on strict and other fields, and on fields
    with and without another field of the same cell within 20 m (then both share pixels).
E4  TARGET LADDER (A1, least squares, a new country). Take the mean of the cell, the region-season, the
    data set-season, the data set or the country out of y and x before the fit (and two z-scores).
    Inside the cells of a test data set an exact rule holds for each slope b:
        within Pearson = ceiling x alignment
    ceiling = the within R of the best slope of the test data set (in sample); alignment = the cosine of
    b and that best slope in the metric of the spread of x inside cells. The 06 heads A1, A1z, A1c get
    the same numbers from their "effective" slope.

Writes results/12b_within_between/:
    e1_interaction.csv, e1_pooled.csv
    e2_slopes.csv, e2_rule_check.csv, e2_heterogeneity.csv, e2_cosines.csv, e2_cosine_pairs.csv,
    e2_hausman.csv, e2_levels.csv, e2_variance.csv
    e3_data_sets.csv, e3_correlations.csv, e3_scales.csv
    e3b_flags.csv, e3b_measurements.csv, e3b_split_scores.csv, e3b_split_differences.csv
    e4_ladder.csv, e4_pooled.csv, e4_slopes.csv, e4_effective_06.csv
Reads results/04_ladder/, results/06_targets/, results/08_why/ceiling.csv and the open copy (no locked row).
Run from the repository folder:   python experiments/12b_within_between.py      (about 15 minutes)
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from crop import data, features, scores, splits

OUT = Path("results/12b_within_between")
SEED = scores.SEED
DRAWS = scores.DRAWS
SCORED = sorted(data.SCORED)                   # alphabetical: data set i gets the re-draw seed [SEED, i]
HELD = ["KEN", "MWI", "ZWE", "TZA", "ZMB", "RWA"]   # as piece 06: Burundi and Uganda only train
INPUTS = ["A1", "M", "GL"]
HARMONISED = ["c", "z"]
LEVELS = ["country", "data set", "village", "field"]
LADDER = ["tonnes", "country", "data set", "data set-season", "region-season", "cell", "z", "z, x as is"]

# What the docs of the old repository say and the open copy does not hold. Crop cuts: section 2 of
# docs/consolidated/DATA_CLEANING.md; median plot size (acres) of the unlocked rows: docs/plan/OAF5_TABLES.md
# (both in C:/Dev/DSC-291-Final-Project, copied by hand on 29 Nov 2026). nan = not recorded there.
DOC_FACTS = {
    "kenya_oaf": ("2 cuts: 2 x 40 m2 (2016-17), 2 x 36 m2 (2018-19), area not recorded (2020)", 0.50),
    "malawi_oaf_2020": ("2 cuts, area not recorded", 0.50),
    "malawi_2022": ("2 x 25 m2, 13 % moisture", np.nan),
    "malawi_2023": ("1 x 100 m2, 13 % moisture", np.nan),
    "rwanda_oaf": ("2 cuts, area not recorded", 0.09),
    "tanzania_oaf": ("2 cuts, area not recorded", 1.00),
    "zambia_oaf": ("2 cuts, area not recorded", 2.47),
    "zimbabwe_2024": ("2 x 40 m2, dry weight", np.nan),
    "zimbabwe_lacuna": ("1 x 40 m2, dry weight", np.nan),
}


# ---------------------------------------------------------------- small tools

def group_mean(values, groups):
    """For each row: the mean of its group. `values` has one column or many."""
    code = pd.factorize(np.asarray(groups, dtype=object))[0]
    values = np.asarray(values, dtype=float)
    count = np.bincount(code)
    if values.ndim == 1:
        return (np.bincount(code, values) / count)[code]
    sums = np.zeros((count.size, values.shape[1]))
    np.add.at(sums, code, values)
    return (sums / count[:, None])[code]


def group_sd(values, groups):
    """For each row: the spread of its group (divided by n, as numpy's std)."""
    return np.sqrt(group_mean((values - group_mean(values, groups)) ** 2, groups))


def rank_in_draws(y, p, cells, W):
    """The rank inside villages in each re-draw. No order inside villages counts as 0 (as in piece 06)."""
    return np.nan_to_num(scores.rank_inside_in_draws(y, p, cells, W), nan=0.0)


def described(name, values):
    """The value of re-draw 0, its 95 % interval and its two-sided p, as four columns."""
    low, high = scores.interval(values)
    p = scores.p_value(values) if np.isfinite(values[0]) else np.nan
    return {name: float(values[0]), f"{name}_low": low, f"{name}_high": high, f"{name}_p": p}


def least_squares(X, y):
    """The least-squares slope of y on the columns of X (no constant: X and y are already centred)."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def cosine_rows(a, b, metric):
    """Row by row: the cosine of the vectors a and b in a metric (a covariance of x, or the identity)."""
    ab = np.einsum("di,ij,dj->d", a, metric, b)
    return ab / np.sqrt(np.einsum("di,ij,dj->d", a, metric, a) * np.einsum("di,ij,dj->d", b, metric, b))


def a1_scaled(fields):
    """A1 of each open field: each column clipped to its 1st-99th percentile over all open fields, then scaled
    to mean 0 and spread 1 (the rules of models.prepare, here on all open fields; no yield is used).
    Also gives ok = the field has all 10 numbers (one Kenya field has none), and the column names."""
    A1 = features.season_table(features.monthly_table(data.load_pictures()))
    X = A1.reindex(fields.field_season_id).to_numpy()
    ok = np.isfinite(X).all(axis=1)
    low, high = np.quantile(X[ok], [0.01, 0.99], axis=0)
    X = np.clip(X, low, high)
    X = (X - X[ok].mean(axis=0)) / X[ok].std(axis=0)
    return X, ok, list(A1.columns)


def survey_facts(fields):
    """Facts of each open field from the table labels (no yield): place, site, intercrop flag, link."""
    facts = data.query("""
        select field_season_id, geometry_type, location_quality, site_unit, identity_status,
               intercropped, intercropped_flag, polygon_was_invalid
        from labels""").set_index("field_season_id")
    facts = facts.reindex(fields.field_season_id).reset_index()
    answer = facts.intercropped.astype("boolean")
    facts["intercropped_yes"] = answer.fillna(False).to_numpy(dtype=bool)
    facts["intercropped_no"] = (~answer).fillna(False).to_numpy(dtype=bool)
    facts["intercropped_no_answer"] = answer.isna().to_numpy()
    return facts


# ---------------------------------------------------------------- E1 the interaction

def predictions_06():
    """The predictions of piece 06 (run "new") of the 9 picture heads."""
    pred = pd.read_parquet("results/06_targets/predictions.parquet")
    heads = INPUTS + [x + t for x in INPUTS for t in HARMONISED]
    return pred[(pred.run == "new") & pred.arm.isin(heads)]


def same_fields(part):
    """One column per (setting, arm), one row per field that BOTH settings score (the intersection).
    Also the yield, cell and village of each row; stops if the two settings do not agree on them."""
    wide = part.pivot(index="field_season_id", columns=["setting", "arm"], values="p").sort_index()
    counts = {s: int(wide[s].notna().all(axis=1).sum()) for s in ("country", "village")}
    wide = wide.dropna()
    meta = {s: part[part.setting == s].drop_duplicates("field_season_id").set_index("field_season_id").loc[wide.index]
            for s in ("country", "village")}
    for column in ("y", "cell", "village"):
        assert (meta["country"][column].to_numpy() == meta["village"][column].to_numpy()).all(), column
    return wide, meta["country"], counts


def interaction(pred):
    """E1: the gain of target c or z over tonnes in a new country minus the same gain in the own country,
    per data set (seed SEED) and pooled over the 9 data sets (seed [SEED, i])."""
    lines, pooled = [], {}
    for index, data_set in enumerate(SCORED):
        wide, meta, counts = same_fields(pred[pred.data_set == data_set])
        y, cells, villages = meta.y.to_numpy(), meta.cell.to_numpy(), meta.village.to_numpy()
        for stream, seed in (("own", SEED), ("pooled", [SEED, index])):
            W = scores.village_draws(villages, DRAWS, seed=seed)
            rank = {key: rank_in_draws(y, wide[key].to_numpy(), cells, W) for key in wide.columns}
            del W
            for x in INPUTS:
                for t in HARMONISED:
                    gain_new = rank[("country", x + t)] - rank[("country", x)]
                    gain_own = rank[("village", x + t)] - rank[("village", x)]
                    if stream == "pooled":
                        pooled.setdefault((x, t), []).append((gain_new, gain_own, gain_new - gain_own))
                        continue
                    lines.append({"data_set": data_set, "input": x, "target": t,
                                  "fields_country": counts["country"], "fields_village": counts["village"],
                                  "fields_both": len(y), "fields_in_large_cells": int((scores.cell_size(cells) >= 3).sum()),
                                  "rank_new_tonnes": rank[("country", x)][0], "rank_new_target": rank[("country", x + t)][0],
                                  "rank_own_tonnes": rank[("village", x)][0], "rank_own_target": rank[("village", x + t)][0],
                                  **described("gain_new", gain_new), **described("gain_own", gain_own),
                                  **described("did", gain_new - gain_own)})
        print(f"  E1 {data_set}: {len(y):,} fields in both settings")
    table = pd.DataFrame(lines)
    for _, index in table.groupby(["input", "target"]).groups.items():
        for name in ("did", "gain_new", "gain_own"):
            table.loc[index, f"{name}_p_holm"] = scores.holm(table.loc[index, f"{name}_p"], len(SCORED))
    pooled_lines = []
    for (x, t), parts in pooled.items():
        gain_new, gain_own, did = (np.mean([part[i] for part in parts], axis=0) for i in range(3))
        pooled_lines.append({"input": x, "target": t, "data_sets": len(parts), **described("gain_new", gain_new),
                             **described("gain_own", gain_own), **described("did", did)})
    return table, pd.DataFrame(pooled_lines)


# ---------------------------------------------------------------- E2 level slopes

def cross_products(X, y, cells, W):
    """Cross-products of x with x (S) and of x with y (C) inside cells (W) and between cells (B: the cell
    means, each counted once per field), in each re-draw (row) of W. A cell lies in one village, so its
    mean does not change in a re-draw."""
    n_rows, k = X.shape
    Xc, yc = group_mean(X, cells), group_mean(y, cells)
    Xw, yw = X - Xc, y - yc
    n = W.sum(axis=1)
    mx, my = (W @ Xc) / n[:, None], (W @ yc) / n
    S_W = (W @ (Xw[:, :, None] * Xw[:, None, :]).reshape(n_rows, k * k)).reshape(-1, k, k)
    C_W = W @ (Xw * yw[:, None])
    S_B = ((W @ (Xc[:, :, None] * Xc[:, None, :]).reshape(n_rows, k * k)).reshape(-1, k, k)
           - n[:, None, None] * mx[:, :, None] * mx[:, None, :])
    C_B = W @ (Xc * yc[:, None]) - n[:, None] * mx * my[:, None]
    return S_W, C_W, S_B, C_B


def slopes(S, C):
    """Least-squares slopes from cross-products: one feature at a time, and all features together."""
    one_at_a_time = C / np.diagonal(S, axis1=1, axis2=2)
    together = np.linalg.solve(S, C[..., None])[..., 0]
    return one_at_a_time, together


def rule_check(X, y, S_W, S_B, found, data_set):
    """The exact rule b_P = (S_W + S_B)^-1 (S_W b_W + S_B b_B) against a direct least-squares fit (re-draw 0)."""
    direct = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0][1:]
    rule = np.linalg.solve(S_W + S_B, S_W @ found["W"][1][0] + S_B @ found["B"][1][0])
    direct_one = np.array([np.polyfit(x, y, 1)[0] for x in X.T])
    sw, sb = np.diagonal(S_W), np.diagonal(S_B)
    rule_one = (sw * found["W"][0][0] + sb * found["B"][0][0]) / (sw + sb)
    return {"data_set": data_set, "largest_gap_one_at_a_time": float(np.abs(direct_one - rule_one).max()),
            "largest_gap_all_together": float(np.abs(direct - rule).max()),
            "largest_slope_all_together": float(np.abs(direct).max()),
            "condition_S_W": float(np.linalg.cond(S_W)), "condition_S_B": float(np.linalg.cond(S_B))}


def level_slopes(fields, X, ok, names):
    """E2: the slopes of each data set inside cells (W), between cells (B) and pooled (P), in every re-draw
    (seed [SEED, i] for data set i). y in t/ha and in units of the data set's spread (z).
    Gives the long table, the rule check, the slopes in z units by data set, and the within metric."""
    lines, checks, draws = [], [], {}
    metric, n_total = np.zeros((len(names), len(names))), 0
    for index, data_set in enumerate(SCORED):
        rows = np.flatnonzero((fields.data_set == data_set).to_numpy() & ok)
        y, cells = fields.yield_t_ha.to_numpy()[rows], fields.cell.to_numpy()[rows]
        sd = y.std()
        W = scores.village_draws(fields.village.to_numpy()[rows], DRAWS, seed=[SEED, index])
        S_W, C_W, S_B, C_B = cross_products(X[rows], y, cells, W)
        del W
        found = {"W": slopes(S_W, C_W), "B": slopes(S_B, C_B), "P": slopes(S_W + S_B, C_W + C_B)}
        checks.append(rule_check(X[rows], y, S_W[0], S_B[0], found, data_set))
        draws[data_set] = {level: (one / sd, together / sd) for level, (one, together) in found.items()}
        metric, n_total = metric + S_W[0], n_total + len(rows)
        weight = np.diagonal(S_W[0]) / np.diagonal(S_W[0] + S_B[0])
        for kind, k in (("one at a time", 0), ("all together", 1)):
            for level in ("W", "B", "P", "B-W"):
                values = found["B"][k] - found["W"][k] if level == "B-W" else found[level][k]
                for j, name in enumerate(names):
                    v = values[:, j]
                    low, high = scores.interval(v / sd)
                    lines.append({"data_set": data_set, "kind": kind, "level": level, "feature": name,
                                  "slope_t_ha": v[0], "slope_z": v[0] / sd, "se_z": float(np.std(v[1:] / sd)),
                                  "low_z": low, "high_z": high, "p": scores.p_value(v),
                                  "weight_inside": weight[j], "fields": len(rows), "cells": len(set(cells))})
    return pd.DataFrame(lines), pd.DataFrame(checks), draws, metric / n_total


def random_effects(b, se):
    """DerSimonian-Laird: the spread tau^2 of the true slopes over data sets, beyond their sampling error."""
    w = 1 / se ** 2
    fixed = np.sum(w * b) / np.sum(w)
    Q = float(np.sum(w * (b - fixed) ** 2))
    k = len(b)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    w_re = 1 / (se ** 2 + tau2)
    return {"tau2": tau2, "tau": np.sqrt(tau2), "Q": Q, "Q_p": float(stats.chi2.sf(Q, k - 1)),
            "I2": max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0,
            "re_mean": float(np.sum(w_re * b) / np.sum(w_re)), "re_se": float(np.sqrt(1 / np.sum(w_re)))}


def heterogeneity(draws, names):
    """E2: how alike are the one-at-a-time slopes (z units) of the 9 data sets, inside (W) and between (B) cells?"""
    lines = []
    for j, name in enumerate(names):
        line = {"feature": name}
        for level in ("W", "B"):
            b = np.array([draws[d][level][0][0, j] for d in SCORED])
            se = np.array([draws[d][level][0][1:, j].std() for d in SCORED])
            line[f"{level}_mean"], line[f"{level}_sd"] = float(b.mean()), float(b.std(ddof=1))
            line[f"{level}_positive"], line[f"{level}_negative"] = int((b > 0).sum()), int((b < 0).sum())
            line[f"{level}_sign_agreement"] = max((b > 0).sum(), (b < 0).sum()) / len(b)
            line.update({f"{level}_{key}": value for key, value in random_effects(b, se).items()})
        line["same_sign_W_and_B"] = int(sum(np.sign(draws[d]["W"][0][0, j]) == np.sign(draws[d]["B"][0][0, j])
                                            for d in SCORED))
        line["tau_B_over_tau_W"] = line["B_tau"] / line["W_tau"] if line["W_tau"] > 0 else np.inf
        lines.append(line)
    return pd.DataFrame(lines)


def cosines(draws, metric):
    """E2: the mean cosine over the 36 pairs of data sets of their all-together slope vectors, for W, B and P,
    in two metrics: plain, and the spread of x inside cells (then the cosine = the correlation of the two
    predictions inside villages). W - B gets an interval from the re-draws (each data set its own seed).
    self = the median cosine of a data set's re-draws with its own estimate (how stable the vector is)."""
    lines, pairs = [], []
    for metric_name, M in (("plain", np.eye(len(metric))), ("within", metric)):
        mean = {}
        for level in ("W", "B", "P"):
            vector = {d: draws[d][level][1] for d in SCORED}
            per_pair = []
            for a, b in combinations(SCORED, 2):
                c = cosine_rows(vector[a], vector[b], M)
                per_pair.append(c)
                pairs.append({"metric": metric_name, "level": level, "a": a, "b": b, "cosine": float(c[0])})
            mean[level] = np.mean(per_pair, axis=0)
            stable = [np.median(cosine_rows(vector[d][1:], np.repeat(vector[d][:1], DRAWS, axis=0), M)) for d in SCORED]
            lines.append({"metric": metric_name, "level": level, **described("mean_cosine", mean[level]),
                          "self_cosine_mean": float(np.mean(stable)), "self_cosine_lowest": float(np.min(stable))})
        lines.append({"metric": metric_name, "level": "W - B", **described("mean_cosine", mean["W"] - mean["B"])})
    return pd.DataFrame(lines), pd.DataFrame(pairs)


def hausman(draws):
    """E2: a Hausman-type test per data set. Is the between slope (B) or the pooled slope (P) the inside slope?
    H = d' V^-1 d, d = the difference of the all-together slope vectors, V = its covariance over the re-draws."""
    lines = []
    for d in SCORED:
        for other in ("B", "P"):
            difference = draws[d][other][1] - draws[d]["W"][1]
            V = np.cov(difference[1:].T)
            df = int(np.linalg.matrix_rank(V))
            H = float(difference[0] @ np.linalg.pinv(V) @ difference[0])
            one = draws[d][other][0] - draws[d]["W"][0]
            lines.append({"data_set": d, "test": f"{other} vs W", "H": H, "df": df, "p": float(stats.chi2.sf(H, df)),
                          "features_apart_one_at_a_time": int(sum(scores.p_value(one[:, j]) < 0.05
                                                                  for j in range(one.shape[1])))})
    return pd.DataFrame(lines)


def four_levels(X, y, country, data_set, cell):
    """Cross-products at four nested levels: between countries, between data sets of a country, between cells
    of a data set, inside cells. Gives {level: (S_xx, S_xy, S_yy)} with one number per feature."""
    steps_x = [np.broadcast_to(X.mean(axis=0), X.shape), group_mean(X, country), group_mean(X, data_set),
               group_mean(X, cell), X]
    steps_y = [np.full(len(y), y.mean()), group_mean(y, country), group_mean(y, data_set), group_mean(y, cell), y]
    out = {}
    for i, level in enumerate(LEVELS):
        dx, dy = steps_x[i + 1] - steps_x[i], steps_y[i + 1] - steps_y[i]
        out[level] = ((dx ** 2).sum(axis=0), (dx * dy[:, None]).sum(axis=0), float(dy @ dy))
    return out


def level_weights(fields, X, ok, names):
    """E2: the one-at-a-time tonnes slope of a pool is a weighted mean of its four level slopes (weight = the
    share of the spread of x at that level). For the 9 scored data sets together, and for the training pool
    of each held-out country (as in piece 06). Also the slopes of the z and c targets of the same pool, and
    the sign of the inside slope of the held-out country. Gives the level table and the variance table."""
    y_all = fields.yield_t_ha.to_numpy()
    country, data_set, cell = (fields[c].to_numpy() for c in ("country_iso3", "data_set", "cell"))
    pools = {"9 scored data sets": fields.data_set.isin(SCORED).to_numpy() & ok}
    pools.update({f"train without {c}": (country != c) & ok for c in HELD})
    lines, variance = [], []
    for pool, mask in pools.items():
        rows = np.flatnonzero(mask)
        y = y_all[rows]
        parts = four_levels(X[rows], y, country[rows], data_set[rows], cell[rows])
        S_T = sum(parts[level][0] for level in LEVELS)
        tonnes = sum(parts[level][1] for level in LEVELS) / S_T
        direct = np.array([np.polyfit(x, y, 1)[0] for x in X[rows].T])
        z = (y - group_mean(y, data_set[rows])) / group_sd(y, data_set[rows])
        z_parts = four_levels(X[rows], z, country[rows], data_set[rows], cell[rows])
        z_slope = sum(z_parts[level][1] for level in LEVELS) / S_T
        held = pool.removeprefix("train without ")
        if held in HELD:
            test = np.flatnonzero((country == held) & ok)
            inside = four_levels(X[test], y_all[test], country[test], data_set[test], cell[test])["field"]
            held_inside = inside[1] / inside[0]
        for j, name in enumerate(names):
            line = {"pool": pool, "feature": name, "fields": len(rows), "tonnes_slope": tonnes[j],
                    "rule_gap": abs(tonnes[j] - direct[j]), "z_slope": z_slope[j],
                    "c_slope": parts["field"][1][j] / parts["field"][0][j]}
            for level in LEVELS:
                line[f"weight_{level}"] = parts[level][0][j] / S_T[j]
                line[f"slope_{level}"] = parts[level][1][j] / parts[level][0][j]
            if held in HELD:
                line["held_out_inside_slope"] = held_inside[j]
                for target in ("tonnes", "z", "c"):
                    line[f"{target}_sign_as_held_out"] = bool(np.sign(line[f"{target}_slope"]) == np.sign(held_inside[j]))
            lines.append(line)
        if pool == "9 scored data sets":
            total_y = sum(parts[level][2] for level in LEVELS)
            variance.append({"variable": "yield (t/ha)", **{level: parts[level][2] / total_y for level in LEVELS}})
            for j, name in enumerate(names):
                variance.append({"variable": name, **{level: parts[level][0][j] / S_T[j] for level in LEVELS}})
    return pd.DataFrame(lines), pd.DataFrame(variance)


# ---------------------------------------------------------------- E3 why some data sets rank inside villages

def neighbours(fields):
    """For each field: metres to the nearest other field of its cell, and to the centre of its cell."""
    near, centre = np.full(len(fields), np.nan), np.full(len(fields), np.nan)
    latitude, longitude = fields.latitude.to_numpy(dtype=float), fields.longitude.to_numpy(dtype=float)
    for _, members in fields.groupby("cell").indices.items():
        lat, lon = latitude[members], longitude[members]
        xy = np.column_stack([lon * 111320 * np.cos(np.radians(lat.mean())), lat * 110574])
        xy = xy - xy.mean(axis=0)
        centre[members] = np.hypot(xy[:, 0], xy[:, 1])
        if len(members) > 1:
            near[members] = cKDTree(xy).query(xy, k=2)[0][:, 1]
    return near, centre


def within_fit(X, y, cells):
    """Inside the cells of 3 or more fields: the best slope of A1 in sample, its R2 and the adjusted R2."""
    big = scores.cell_size(cells) >= scores.MIN_CELL
    Xw, yw = X[big] - group_mean(X[big], cells[big]), y[big] - group_mean(y[big], cells[big])
    S, c = Xw.T @ Xw, Xw.T @ yw
    best = np.linalg.solve(S, c)
    r2 = float(c @ best / (yw @ yw))
    n, groups, k = int(big.sum()), len(set(cells[big])), X.shape[1]
    return {"best": best, "S": S, "Xw": Xw, "yw": yw, "r2": r2,
            "r2_adjusted": 1 - (1 - r2) * (n - groups) / (n - groups - k)}


def data_set_table(fields, X, ok, names, facts, near, centre):
    """E3: one line per data set: size and groups, where the spread of y lies, how much A1 varies inside cells,
    the A1 fit inside cells, the scores of S1+ (piece 04) and of three 06 heads, places, crops, crop cuts."""
    metrics = pd.read_csv("results/04_ladder/metrics.csv")
    s1 = metrics[(metrics.run == "new") & (metrics.arm == "S1+")].set_index("data_set")
    ranks = pd.read_csv("results/06_targets/ranks.csv").set_index(["setting", "data_set", "arm"]).rank_inside
    ceiling = pd.read_csv("results/08_why/ceiling.csv")
    ceiling = ceiling[ceiling.scope == "all"].drop_duplicates("data_set").set_index("data_set")
    lines = []
    for data_set in SCORED:
        here = (fields.data_set == data_set).to_numpy()
        rows = np.flatnonzero(here & ok)
        y, cells = fields.yield_t_ha.to_numpy()[rows], fields.cell.to_numpy()[rows]
        y_cell = group_mean(y, cells)
        size = pd.Series(cells).value_counts()
        x, x_cell = X[rows], group_mean(X[rows], cells)
        w_x = ((x - x_cell) ** 2).sum(axis=0) / ((x - x.mean(axis=0)) ** 2).sum(axis=0)
        fit = within_fit(x, y, cells)
        ndvi = names.index("ndvi_max")
        here_facts, distance = facts[here], near[here]
        line = {"data_set": data_set, "fields": int(here.sum()), "cells": int(fields.cell[here].nunique()),
                "villages": int(fields.village[here].nunique()), "fields_per_cell_mean": float(size.mean()),
                "fields_per_cell_median": float(size.median()),
                "share_in_cells_3plus": float(np.mean(scores.cell_size(cells) >= scores.MIN_CELL)),
                "s_y": float(((y_cell - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                "within_sd_y": float(np.sqrt(((y - y_cell) ** 2).sum() / (len(y) - len(size)))),
                "total_sd_y": float(y.std()), "wx_mean": float(w_x.mean()),
                **{f"wx_{name}": float(w_x[j]) for j, name in enumerate(names)},
                "within_r2_a1": fit["r2"], "within_r2_a1_adjusted": fit["r2_adjusted"],
                "within_r_ndvi_max": float(np.corrcoef(fit["yw"], fit["Xw"][:, ndvi])[0, 1])}
        for score in ("r2", "s", "r2_between", "r2_inside", "rank_inside", "rank_inside_low", "rank_inside_high"):
            line[f"S1+_{score}"] = float(s1.loc[data_set, score])
        line["rank_A1_own"] = float(ranks[("village", data_set, "A1")])
        line["rank_A1c_new"] = float(ranks[("country", data_set, "A1c")])
        line["rank_GLc_new"] = float(ranks[("country", data_set, "GLc")])
        line.update({
            "polygon_share": float((here_facts.geometry_type == "polygon").mean()),
            "location_quality": "/".join(sorted(here_facts.location_quality.dropna().unique())),
            "site_share": float(here_facts.site_unit.notna().mean()),
            "linked_to_curated_share": float((here_facts.identity_status == "linked_confident").mean()),
            "intercropped_yes_share": float(here_facts.intercropped_yes.mean()),
            "intercropped_no_answer_share": float(here_facts.intercropped_no_answer.mean()),
            "strict_share": float(fields.strict[here].mean()),
            "seasons": int((fields.season_year.astype(str) + fields.season)[here].nunique()),
            "nearest_in_cell_median_m": float(np.nanmedian(distance)),
            "share_nearest_under_1m": float(np.nanmean(distance < 1) if np.isfinite(distance).any() else np.nan),
            "share_nearest_under_10m": float(np.nanmean(distance < 10) if np.isfinite(distance).any() else np.nan),
            "share_nearest_under_20m": float(np.nanmean(distance < 20) if np.isfinite(distance).any() else np.nan),
            "cell_radius_median_m": float(np.median(centre[here])),
            "two_cut_reliability": float(ceiling.reliability.get(data_set, np.nan)),
            "two_cut_label": ceiling.label.get(data_set, ""),
            "crop_cuts_doc": DOC_FACTS[data_set][0], "plot_acres_median_doc": DOC_FACTS[data_set][1]})
        lines.append(line)
    return pd.DataFrame(lines)


CANDIDATES = ["fields", "fields_per_cell_mean", "share_in_cells_3plus", "s_y", "within_sd_y", "wx_mean",
              "wx_ndvi_max", "within_r2_a1_adjusted", "within_r_ndvi_max", "polygon_share", "intercropped_yes_share",
              "strict_share", "nearest_in_cell_median_m", "share_nearest_under_1m", "share_nearest_under_20m",
              "cell_radius_median_m",
              "plot_acres_median_doc"]


def regime_correlations(table):
    """E3: Spearman correlation over the data sets between the inside scores of S1+ and each candidate.
    n = 9 (fewer when a candidate is not known): a description, not a test."""
    lines = []
    for target in ("S1+_r2_inside", "S1+_rank_inside"):
        for column in CANDIDATES:
            known = table[[target, column]].dropna()
            if len(known) < 5 or known[column].nunique() < 2:
                continue
            rho, p = stats.spearmanr(known[target], known[column])
            lines.append({"score": target, "candidate": column, "data_sets": len(known), "spearman": float(rho),
                          "p_unadjusted": float(p)})
    return pd.DataFrame(lines)


def scale_table(fields, facts, pred06):
    """E3: the rank inside groups of four sizes (OAF site, village-season = cell, region-season, data
    set-season) for S1+ (piece 04) and the 06 heads A1, A1c, GL, GLc in a new country. A field without
    that group (no site) leaves; s = the share of the spread of y between the groups."""
    season = "|" + fields.season_year.astype(str) + "|" + fields.season
    groups = pd.DataFrame({"site": fields.data_set + "|" + facts.site_unit + season, "cell": fields.cell,
                           "region-season": fields.data_set + "|" + fields.region + season,
                           "data set-season": fields.data_set + season})
    groups.index = fields.field_season_id.to_numpy()
    ladder = pd.read_parquet("results/04_ladder/predictions.parquet")
    parts = [ladder[(ladder.run == "new") & (ladder.arm == "S1+")].assign(setting="village")]
    parts.append(pred06[(pred06.setting == "country") & pred06.arm.isin(["A1", "A1c", "GL", "GLc"])])
    lines = []
    for (setting, data_set, arm), part in pd.concat(parts).groupby(["setting", "data_set", "arm"], sort=True):
        part = part.sort_values("field_season_id")
        for scale in groups.columns:
            label = groups[scale].reindex(part.field_season_id).to_numpy(dtype=object)
            have = pd.notna(label)
            if have.sum() < 30:
                continue
            y, p, g = part.y.to_numpy()[have], part.p.to_numpy()[have], label[have].astype(str)
            lines.append({"setting": setting, "data_set": data_set, "arm": arm, "scale": scale,
                          "fields": int(have.sum()), "groups": len(set(g)),
                          "fields_in_groups_3plus": int((scores.cell_size(g) >= 3).sum()),
                          "s": scores.split_r2(y, p, g)["s"], "rank_inside": scores.rank_inside(y, p, g)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- E3b flags and the strict set

def flag_table(fields, facts):
    """E3b: per data set, what the data file says: intercropped (yes / no / no answer), strict, polygon, site,
    link to the curated release, seasons. Checks: is strict exactly 'not flagged intercropped'?"""
    lines = []
    for data_set in sorted(fields.data_set.unique()):
        here = (fields.data_set == data_set).to_numpy()
        f, strict = facts[here], fields.strict.to_numpy()[here]
        flagged = f.intercropped_flag.fillna(False).to_numpy(dtype=bool)
        lines.append({"data_set": data_set, "fields": int(here.sum()),
                      "intercropped_yes": int(f.intercropped_yes.sum()), "intercropped_no": int(f.intercropped_no.sum()),
                      "intercropped_no_answer": int(f.intercropped_no_answer.sum()), "strict": int(strict.sum()),
                      "strict_with_no_answer": int((strict & f.intercropped_no_answer.to_numpy()).sum()),
                      "strict_is_not_flagged_intercropped": bool((strict == ~flagged).all()),
                      "geometry": "/".join(sorted(f.geometry_type.dropna().unique())),
                      "location_quality": "/".join(sorted(f.location_quality.dropna().unique())),
                      "polygon_was_invalid": int(f.polygon_was_invalid.fillna(False).sum()),
                      "with_site": int(f.site_unit.notna().sum()),
                      "linked_to_curated": int((f.identity_status == "linked_confident").sum()),
                      "seasons": ", ".join(sorted(set(fields.season_year.astype(str)[here] + fields.season[here]))),
                      "crop_cuts_doc": DOC_FACTS.get(data_set, ("", np.nan))[0],
                      "plot_acres_median_doc": DOC_FACTS.get(data_set, ("", np.nan))[1]})
    return pd.DataFrame(lines)


def measurement_table():
    """E3b: the crop-cut measures of the open fields (table label_measurements): kind, unit, cut, fields.
    Counts only: no value is read."""
    return data.query("""
        select l.data_set, m.measurement, m.unit, m.cut_number, count(distinct m.field_season_id) as fields
        from label_measurements m join folds f using (field_season_id) join labels l using (field_season_id)
        where f.locked = false and f.fold between 1 and 4
        group by all order by all""")


def split_scores(fields, flags):
    """E3b: S1+ and A1 of piece 04 on the two parts ("yes", "no") of each split, for each data set with 100 or
    more fields in each part (and for each Kenya year). The splits: strict or not; a field of the same cell
    within 20 m or not (then the two fields share pixels). Each part is centred in its own cells. Both parts
    use the same re-draws of villages, so their difference (yes - no) gets an interval."""
    pred = pd.read_parquet("results/04_ladder/predictions.parquet")
    pred = pred[(pred.run == "new") & pred.arm.isin(["S1+", "A1"])]
    year_of = fields.set_index("field_season_id").season_year
    lines, differences = [], []
    for split, flag in flags.items():
        for data_set in SCORED:
            for arm in ("S1+", "A1"):
                part = pred[(pred.data_set == data_set) & (pred.arm == arm)].sort_values("field_season_id")
                yes = flag.loc[part.field_season_id].to_numpy(dtype=bool)
                if min(yes.sum(), (~yes).sum()) < 100:
                    continue
                year = year_of.loc[part.field_season_id].to_numpy()
                subsets = [("all years", np.ones(len(part), dtype=bool))]
                if data_set == "kenya_oaf":
                    subsets += [(str(y), year == y) for y in sorted(set(year))]
                for label, keep in subsets:
                    rows = np.flatnonzero(keep)
                    y, p = part.y.to_numpy()[rows], part.p.to_numpy()[rows]
                    cells, villages = part.cell.to_numpy()[rows], part.village.to_numpy()[rows]
                    W = scores.village_draws(villages, DRAWS)
                    mixed = pd.Series(yes[rows]).groupby(cells).nunique() > 1
                    found = {}
                    for name, m in (("yes", yes[rows]), ("no", ~yes[rows])):
                        drawn = scores.scores_in_draws(y[m], p[m], cells[m], W[:, m])
                        found[name] = {"r2": drawn["r2"], "r2_inside": drawn["r2_inside"],
                                       "rank_inside": rank_in_draws(y[m], p[m], cells[m], W[:, m])}
                        y_cell = scores.cell_mean(y[m], cells[m])
                        lines.append({"split": split, "data_set": data_set, "arm": arm, "years": label, "part": name,
                                      "fields": int(m.sum()), "cells": len(set(cells[m])),
                                      "fields_in_cells_3plus": int((scores.cell_size(cells[m]) >= 3).sum()),
                                      "s": float(drawn["s"][0]),
                                      "within_sd_y": float(np.sqrt(((y[m] - y_cell) ** 2).mean())),
                                      **{k: v for score in ("r2", "r2_inside", "rank_inside")
                                         for k, v in described(score, found[name][score]).items() if not k.endswith("_p")}})
                    differences.append({"split": split, "data_set": data_set, "arm": arm, "years": label,
                                        "cells_with_both": int(mixed.sum()), "cells": len(mixed),
                                        **{k: v for score in ("r2", "r2_inside", "rank_inside")
                                           for k, v in described(f"{score}_yes_minus_no",
                                                                 found["yes"][score] - found["no"][score]).items()}})
                    del W
    return pd.DataFrame(lines), pd.DataFrame(differences)


# ---------------------------------------------------------------- E4 target ladder

def centring_groups(fields):
    """The group whose mean each rung of the ladder takes out of y and x."""
    season = "|" + fields.season_year.astype(str) + "|" + fields.season
    return {"country": fields.country_iso3.to_numpy(), "data set": fields.data_set.to_numpy(),
            "data set-season": (fields.data_set + season).to_numpy(),
            "region-season": (fields.data_set + "|" + fields.region + season).to_numpy(),
            "cell": fields.cell.to_numpy()}


def fit_rung(rung, X, y, groups, train):
    """Least squares on the train rows for one rung of the ladder. Gives the slope (one number per feature).
    "cell" trains on cells with 3 or more train fields (as target c of piece 06). "z": y as a z-score per data
    set and x centred per data set; "z, x as is": the same y, x not centred (as target z of piece 06)."""
    Xt, yt = X[train], y[train]
    if rung == "tonnes":
        return least_squares(Xt - Xt.mean(axis=0), yt - yt.mean())
    if rung in ("z", "z, x as is"):
        g = groups["data set"][train]
        yz = (yt - group_mean(yt, g)) / group_sd(yt, g)
        if rung == "z, x as is":
            return least_squares(Xt - Xt.mean(axis=0), yz - yz.mean())
        return least_squares(Xt - group_mean(Xt, g), yz)
    g = groups[rung][train]
    if rung == "cell":
        big = scores.cell_size(g) >= scores.MIN_CELL
        Xt, yt, g = Xt[big], yt[big], g[big]
    return least_squares(Xt - group_mean(Xt, g), yt - group_mean(yt, g))


def alignment(fit, b):
    """Inside cells: within Pearson of the prediction X b, the ceiling (the within R of the best slope of this
    data set, in sample) and the alignment (the cosine of b and the best slope in the within metric)."""
    S, best, Xw, yw = fit["S"], fit["best"], fit["Xw"], fit["yw"]
    pearson = float(np.corrcoef(yw, Xw @ b)[0, 1])
    cosine = float(b @ S @ best / np.sqrt((b @ S @ b) * (best @ S @ best)))
    return {"within_pearson": pearson, "ceiling": np.sqrt(fit["r2"]), "alignment": cosine,
            "ceiling_x_alignment": np.sqrt(fit["r2"]) * cosine,
            "spearman_from_pearson": 6 / np.pi * np.arcsin(pearson / 2)}


def target_ladder(fields, X, names):
    """E4: for each held-out country, fit each rung on the other countries (train) and score the rank inside
    villages of each held-out data set (test), paired against tonnes on the same re-draws. To save time, the
    per-data-set intervals and the pooled mean use one re-draw stream: seed [SEED, i] for data set i."""
    groups = centring_groups(fields)
    y_all = fields.yield_t_ha.to_numpy()
    lines, pooled, slope_lines = [], {}, []
    for country in HELD:
        train, test = splits.country_split(fields, country)
        fitted = {rung: fit_rung(rung, X, y_all, groups, train) for rung in LADDER}
        slope_lines += [{"held_out": country, "rung": rung, **dict(zip(names, b))} for rung, b in fitted.items()]
        for data_set in sorted(set(fields.data_set.to_numpy()[test])):
            rows = test[fields.data_set.to_numpy()[test] == data_set]
            y, cells, villages = y_all[rows], fields.cell.to_numpy()[rows], fields.village.to_numpy()[rows]
            fit = within_fit(X[rows], y, cells)
            W = scores.village_draws(villages, DRAWS, seed=[SEED, SCORED.index(data_set)])   # one stream: per data set and pooled
            rank = {rung: rank_in_draws(y, X[rows] @ b, cells, W) for rung, b in fitted.items()}
            del W
            for rung, b in fitted.items():
                low, high = scores.interval(rank[rung])
                lines.append({"held_out": country, "data_set": data_set, "rung": rung, "fields": len(rows),
                              "rank_inside": float(rank[rung][0]), "rank_low": low, "rank_high": high,
                              **described("minus_tonnes", rank[rung] - rank["tonnes"]),
                              **alignment(fit, b), "ceiling_adjusted_r2": fit["r2_adjusted"]})
                pooled.setdefault(rung, []).append((rank[rung], rank[rung] - rank["tonnes"]))
        print(f"  E4 {country} held out: {len(train):,} train, {len(test):,} test")
    table = pd.DataFrame(lines)
    for _, index in table.groupby("rung").groups.items():
        table.loc[index, "minus_tonnes_p_holm"] = scores.holm(table.loc[index, "minus_tonnes_p"], len(SCORED))
    pooled_lines = [{"rung": rung, "data_sets": len(parts), **described("rank_mean", np.mean([a for a, _ in parts], axis=0)),
                     **described("minus_tonnes", np.mean([b for _, b in parts], axis=0))} for rung, parts in pooled.items()]
    return table, pd.DataFrame(pooled_lines), pd.DataFrame(slope_lines)


def effective_slopes(pred06, fields, X):
    """E4 side table: the 06 heads A1, A1z, A1c are Ridge on A1, so nearly linear in it. Inside the cells of
    each test data set, regress their centred prediction on the centred A1 (our scaled copy): the slope they
    carry, how linear they are (linear_r2), its alignment with the best slope, and the observed ranks."""
    index = pd.Index(fields.field_season_id)
    lines = []
    heads = pred06[pred06.arm.isin(["A1", "A1z", "A1c"])]
    for (setting, data_set, arm), part in heads.groupby(["setting", "data_set", "arm"], sort=True):
        part = part[part.field_season_id.isin(index)].sort_values("field_season_id")
        rows = index.get_indexer(part.field_season_id)
        y, p, cells = part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy()
        fit = within_fit(X[rows], y, cells)
        big = scores.cell_size(cells) >= scores.MIN_CELL
        pw = p[big] - group_mean(p[big], cells[big])
        b = least_squares(fit["Xw"], pw)
        found = alignment(fit, b)
        lines.append({"setting": setting, "data_set": data_set, "arm": arm, "fields": len(rows),
                      "linear_r2": float(1 - np.sum((pw - fit["Xw"] @ b) ** 2) / np.sum(pw ** 2)),
                      "alignment": found["alignment"], "ceiling": found["ceiling"],
                      "ceiling_x_alignment": found["ceiling_x_alignment"],
                      "within_pearson_observed": float(np.corrcoef(fit["yw"], pw)[0, 1]),
                      "rank_inside_observed": scores.rank_inside(y, p, cells)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- run

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    fields = data.load_fields()                    # open rows only: the locked fields are not in it
    with threadpool_limits(4):
        X, ok, names = a1_scaled(fields)
        facts = survey_facts(fields)
        pred06 = predictions_06()

        near, centre = neighbours(fields)

        print("E3b flags and the strict set")
        flag_table(fields, facts).to_csv(OUT / "e3b_flags.csv", index=False)
        measurement_table().to_csv(OUT / "e3b_measurements.csv", index=False)
        ids = fields.field_season_id.to_numpy()
        flags = {"strict": pd.Series(fields.strict.to_numpy(dtype=bool), index=ids),
                 "neighbour within 20 m": pd.Series(near < 20, index=ids)}       # no other field in the cell: False
        e3b, e3b_differences = split_scores(fields, flags)
        e3b.to_csv(OUT / "e3b_split_scores.csv", index=False)
        e3b_differences.to_csv(OUT / "e3b_split_differences.csv", index=False)

        print("E3 data sets")
        e3 = data_set_table(fields, X, ok, names, facts, near, centre)
        e3.to_csv(OUT / "e3_data_sets.csv", index=False)
        regime_correlations(e3).to_csv(OUT / "e3_correlations.csv", index=False)
        scale_table(fields, facts, pred06).to_csv(OUT / "e3_scales.csv", index=False)

        print("E2 level slopes")
        e2, e2_check, draws, metric = level_slopes(fields, X, ok, names)
        e2.to_csv(OUT / "e2_slopes.csv", index=False)
        e2_check.to_csv(OUT / "e2_rule_check.csv", index=False)
        heterogeneity(draws, names).to_csv(OUT / "e2_heterogeneity.csv", index=False)
        e2_cos, e2_pairs = cosines(draws, metric)
        e2_cos.to_csv(OUT / "e2_cosines.csv", index=False)
        e2_pairs.to_csv(OUT / "e2_cosine_pairs.csv", index=False)
        hausman(draws).to_csv(OUT / "e2_hausman.csv", index=False)
        e2_levels, e2_variance = level_weights(fields, X, ok, names)
        e2_levels.to_csv(OUT / "e2_levels.csv", index=False)
        e2_variance.to_csv(OUT / "e2_variance.csv", index=False)

        print("E4 target ladder")
        kept = fields[ok].reset_index(drop=True)
        e4, e4_pooled, e4_slopes = target_ladder(kept, X[ok], names)
        e4.to_csv(OUT / "e4_ladder.csv", index=False)
        e4_pooled.to_csv(OUT / "e4_pooled.csv", index=False)
        e4_slopes.to_csv(OUT / "e4_slopes.csv", index=False)
        effective_slopes(pred06, kept, X[ok]).to_csv(OUT / "e4_effective_06.csv", index=False)

        print("E1 interaction")
        e1, e1_pooled = interaction(pred06)
        e1.to_csv(OUT / "e1_interaction.csv", index=False)
        e1_pooled.to_csv(OUT / "e1_pooled.csv", index=False)

    print(e1[["data_set", "input", "target", "gain_new", "gain_own", "did", "did_low", "did_high", "did_p_holm"]].round(3))
    print(e1_pooled[["input", "target", "gain_new", "gain_own", "did", "did_low", "did_high", "did_p"]].round(3))
    print(e2_cos.round(3))
    print(e4_pooled.round(3))
