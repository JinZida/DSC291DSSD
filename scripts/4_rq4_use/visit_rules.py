"""The rules of the visit lists. Pieces 33 and 41 load them from this file (number_of, ties, at_bottom,
found_inside, village_counts, VISITS, WEAK, LIST_CELL). The run list does not start this file.

Run on its own, the file makes the tables of the old piece 09, which are not in the paper:
what is a list from a model good for? Visits to the weakest fields, and a few local cuts.

No model is fitted here. The script reads saved out-of-fold predictions (run "new"):
    11_first_ladder        S0+ (place that knows the year) and S1+ (the same + pictures), village folds
    12_foundation_models   S6+ (the same + the frozen foundation models), village folds
    31_targets             the 23 heads and controls of experiment 31, in two settings:
                           village = village folds 1-4,   country = a held-out country

1. VISITS. An extension worker can visit a share v of the fields (v = 10 %, 20 %, ..., 50 %):
   the fields with the lowest prediction first. found = the share of the truly weakest 20 %
   that is visited. Two kinds of list:
       whole    one list for all fields of the data set
       inside   one list for each village-season of 5 or more fields (tell neighbours apart)
   Equal values share their place evenly, so a list with no order finds exactly chance.
   95 % intervals: 2,000 re-draws of whole villages.
2. TESTS, at v = 20 %, Holm over the 9 data sets:
       visit_pairs        S1+ - S0+, S6+ - S0+, S6+ - S1+ (village setting)
       against_controls   each picture head A1, M, GL, GLc against each of the 14 lists with no
                          picture. It must beat every one: p = the largest p; the difference
                          shown is the one to the best control.
3. LOCAL CUTS, held-out country only. In each village-season of k + 2 or more fields, k fields
   are cut (k = 1, 2, 5, 10; 20 random picks). The other fields are scored, 3 ways to predict:
       baseline    the mean yield of the k cut fields
       zero_shot   the model as it is
       shifted     the model + its mean error on the k cut fields
   RMSE = the mean over the 20 picks. Test: shifted - baseline (below 0 = the model helps).

Writes old/results/09_use/: visits.csv, visit_pairs.csv, against_controls.csv, kshot.csv, kshot_pairs.csv
Run from the repository folder:   python scripts/4_rq4_use/visit_rules.py      (about 10 minutes; Kenya is most of it)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield import data, scores

OUT = Path("old/results/09_use")
LADDER = Path("results/11_first_ladder/predictions.parquet")                # S0+, S1+
FOUNDATION = Path("results/12_foundation_models/predictions.parquet")   # S6+
TARGETS = Path("results/31_targets/predictions.parquet")              # heads and controls

WEAK = 0.2                              # the weakest fifth is what a visit should find
VISITS = [0.1, 0.2, 0.3, 0.4, 0.5]      # shares of the fields that are visited
AT = VISITS.index(WEAK)                 # the tests use 20 % visits
LIST_CELL = 5                           # a village-season of 5 or more fields has its own list
KS = [1, 2, 5, 10]                      # local cuts per village-season
PICKS = 20                              # random picks of the cut fields
STACK_PAIRS = [("S1+", "S0+"), ("S6+", "S0+"), ("S6+", "S1+")]
HEADS = ["A1", "M", "GL", "GLc"]        # tested against the controls, and shifted to the cuts
CONTROLS = ["NP", "NPG", "TR", "SO", "W", "FL", "GEO", "NPc", "TRc", "SOc", "Wc", "FLc", "NPGc", "ZERO"]


def read_lists(data_sets):
    """The saved predictions of run "new": one row per field, list (arm) and setting."""
    stacks = pd.read_parquet(LADDER, filters=[("run", "==", "new"), ("arm", "in", ["S0+", "S1+"])])
    fm = pd.read_parquet(FOUNDATION, filters=[("run", "==", "new"), ("arm", "in", ["S6+"])])
    heads = pd.read_parquet(TARGETS, filters=[("run", "==", "new")])
    pred = pd.concat([stacks.assign(setting="village"), fm.assign(setting="village"), heads], ignore_index=True)
    return pred[pred.data_set.isin(data_sets)]


def one_column_per_list(part, fields):
    """One row per field (in the order of the field id), one column per list that has a value for
    every field. The yield, the village and the village-season come from the open copy."""
    lists = part.pivot(index="field_season_id", columns="arm", values="p").sort_index()
    lists = lists.loc[:, lists.notna().all()]
    here = fields.loc[lists.index]
    return lists, here.yield_t_ha.to_numpy(float), here.village.to_numpy(str), here.cell.to_numpy(str)


# ---------------------------------------------------------------- visits

def number_of(share, n):
    """How many fields a share of n fields is: rounded half up (not half to even), at least 1."""
    return max(1.0, float(np.floor(share * n + 0.5)))


def village_counts(villages):
    """(the village number of each row, counts): counts[i, j] = how often village j is in re-draw i.
    Re-draw 0 = each village once."""
    names, code = np.unique(villages, return_inverse=True)
    return code, scores.village_draws(names)


def ties(values):
    """Number the different values from low to high: equal values get the same number."""
    names, code = np.unique(values, return_inverse=True)
    return code, len(names)


def at_bottom(code, n_values, weight, quotas):
    """(quotas, rows): the share of each row that lies among the `quota` lowest rows, when each row
    counts `weight` times. Rows with equal values share their places evenly."""
    size = np.bincount(code, weight, n_values)
    below = np.cumsum(size) - size
    quotas = np.asarray(quotas, dtype=float)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.nan_to_num(np.clip((quotas - below) / size, 0.0, 1.0), nan=0.0)
    return share[:, code]


def found_whole(y, p, villages):
    """One list for all fields. (5 shares of visits, 1 + 2,000 re-draws): the share of the truly
    weakest 20 % that is visited. In a re-draw a field counts as often as its village is drawn."""
    y_code, y_values = ties(y)
    p_code, p_values = ties(np.round(p, 9))
    code, counts = village_counts(villages)
    found = np.zeros((len(VISITS), len(counts)))
    for i in range(len(counts)):
        w = counts[i][code]
        n = w.sum()
        n_weak = number_of(WEAK, n)
        truly = w * at_bottom(y_code, y_values, w, [n_weak])[0]
        visited = at_bottom(p_code, p_values, w, [number_of(v, n) for v in VISITS])
        found[:, i] = visited @ truly / n_weak
    return found


def found_inside(y, p, cells, villages):
    """One list per village-season of 5 or more fields. (found, chance), each (5 visits, 1 + 2,000
    re-draws): the weakest fields found by all lists, as a share of all weakest fields; chance =
    what a random list finds. A village-season is not re-drawn inside: its village is.
    The re-draws are those of the rank inside villages: the villages of village-seasons of 3 or more."""
    p = np.round(p, 9)
    in_draws = scores.cell_size(cells) >= scores.MIN_CELL
    code, counts = village_counts(villages[in_draws])
    village = np.full(len(y), -1)
    village[in_draws] = code
    found, chance = np.zeros((len(VISITS), counts.shape[1])), np.zeros((len(VISITS), counts.shape[1]))
    weakest = np.zeros(counts.shape[1])
    listed = np.flatnonzero(scores.cell_size(cells) >= LIST_CELL)
    for members in pd.Series(np.arange(len(listed))).groupby(cells[listed]).indices.values():
        rows = listed[members]                             # the fields of one village-season
        m, at, w = len(rows), village[rows[0]], np.ones(len(rows))
        n_weak = number_of(WEAK, m)
        n_visit = np.array([number_of(v, m) for v in VISITS])
        truly = at_bottom(*ties(y[rows]), w, [n_weak])[0]
        found[:, at] += at_bottom(*ties(p[rows]), w, n_visit) @ truly
        chance[:, at] += n_weak * n_visit / m
        weakest[at] += n_weak
    total = counts @ weakest
    return found @ counts.T / total, chance @ counts.T / total


def visit_lines(setting, data_set, found, chance):
    """One line per list, kind of list and share of visits: found, its 95 % interval, and chance."""
    lines = []
    for (arm, scope), values in found.items():
        for j, visit in enumerate(VISITS):
            low, high = scores.interval(values[j])
            lines.append({"setting": setting, "data_set": data_set, "arm": arm, "scope": scope, "visit": visit,
                          "found": float(values[j, 0]), "low": low, "high": high,
                          "chance": float(chance[scope][j])})
    return lines


def paired(a, b):
    """a - b on the same re-draws: the difference, its 95 % interval and its two-sided p."""
    difference = a - b
    low, high = scores.interval(difference)
    return {"difference": float(difference[0]), "low": low, "high": high, "p": scores.p_value(difference)}


def against_controls(found, head, controls, scope):
    """The list of one picture head against each list with no picture, at 20 % visits. It must beat
    every one: p = the largest p; the difference shown is the one to the best control."""
    mine = found[head, scope][AT]
    pairs = {control: paired(mine, found[control, scope][AT]) for control in controls}
    best = max(controls, key=lambda control: found[control, scope][AT][0])     # a tie: the first one
    return {"head": head, "scope": scope, "found": float(mine[0]), "best_control": best,
            "best_control_found": float(found[best, scope][AT][0]), "difference": pairs[best]["difference"],
            "low": pairs[best]["low"], "high": pairs[best]["high"], "p": max(one["p"] for one in pairs.values()),
            "smallest_difference": min(one["difference"] for one in pairs.values()), "controls": len(controls)}


# ---------------------------------------------------------------- local cuts

def pick_cuts(cells, k, pick):
    """(cut, scored): in each village-season of k + 2 or more fields, k random fields are cut;
    the other fields of these village-seasons are scored."""
    order = pd.Series(np.random.default_rng([scores.SEED, pick]).random(len(cells))).groupby(cells).rank(
        method="first").to_numpy()
    big = scores.cell_size(cells) >= k + 2
    return big & (order <= k), big & (order > k)


def mean_of_cuts(values, cells, cut, scored):
    """For each scored field: the mean of `values` over the cut fields of its village-season."""
    means = pd.Series(values[cut]).groupby(cells[cut]).mean()
    return pd.Series(cells[scored]).map(means).to_numpy(dtype="float64")


def local_cuts(y, preds, villages, cells, k):
    """RMSE of each way to predict with k cuts per village-season: the mean over the 20 picks, in
    each of 2,000 re-draws of villages. Gives {(arm, method): RMSE per re-draw} and the sizes."""
    big = scores.cell_size(cells) >= k + 2
    names, code = np.unique(villages[big], return_inverse=True)
    village = np.full(len(y), -1)
    village[big] = code
    ways = [("baseline", "baseline")] + [(arm, method) for arm in preds for method in ("zero_shot", "shifted")]
    error = {way: np.zeros((len(names), PICKS)) for way in ways}      # squared errors per village and pick
    for pick in range(PICKS):
        cut, scored = pick_cuts(cells, k, pick)
        guess = {("baseline", "baseline"): mean_of_cuts(y, cells, cut, scored)}
        for arm, p in preds.items():
            guess[arm, "zero_shot"] = p[scored]
            guess[arm, "shifted"] = p[scored] + mean_of_cuts(y - p, cells, cut, scored)
        at = village[scored]
        size = np.bincount(at, minlength=len(names)).astype(float)    # scored fields per village: the same each pick
        for way, p in guess.items():
            error[way][:, pick] = np.bincount(at, (y[scored] - p) ** 2, len(names))
    counts = scores.village_draws(np.arange(len(names)))
    n = (counts @ size)[:, None]
    rmse = {way: np.sqrt((counts @ e) / n).mean(axis=1) for way, e in error.items()}
    sizes = {"k": k, "villages": len(names), "cells": len(set(cells[big])), "scored_fields": int(size.sum())}
    return rmse, sizes


def local_cut_lines(data_set, rmse, sizes):
    """One line per way to predict (its RMSE), and one line per model: shifted - baseline."""
    lines, pairs = [], []
    for (arm, method), values in rmse.items():
        if arm.endswith("c") and method == "zero_shot":
            continue                                   # GLc has no level: as it is, it says nothing
        low, high = scores.interval(values)
        lines.append({"data_set": data_set, **sizes, "arm": arm, "method": method, "rmse": float(values[0]),
                      "rmse_low": low, "rmse_high": high})
    for arm in HEADS:
        difference = rmse[arm, "shifted"] - rmse["baseline", "baseline"]
        low, high = scores.interval(difference)
        pairs.append({"data_set": data_set, **sizes, "arm": arm, "difference": float(difference[0]),
                      "low": low, "high": high, "p": scores.p_value(difference)})
    return lines, pairs


def with_holm(table, by):
    """Holm's p over the 9 data sets of each family (the lines with the same `by`)."""
    table["p_holm"] = np.nan
    for index in table.groupby(by, sort=False).groups.values():
        table.loc[index, "p_holm"] = scores.holm(table.loc[index, "p"].to_numpy(), len(data.SCORED))
    return table


if __name__ == "__main__":
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 else data.SCORED
    fields = data.load_fields().set_index("field_season_id")
    pred = read_lists(data_sets)

    visits, stack_pairs, control_pairs, cuts, cut_pairs = [], [], [], [], []
    for setting in ["village", "country"]:
        for data_set in data_sets:
            part = pred[(pred.setting == setting) & (pred.data_set == data_set)]
            lists, y, villages, cells = one_column_per_list(part, fields)
            arms = [arm for arm in part.arm.unique() if arm in lists]

            # 1. visits: every list, both kinds, all shares of visits
            found = {}
            for arm in arms:
                p = lists[arm].to_numpy(float)
                found[arm, "whole"] = found_whole(y, p, villages)
                found[arm, "inside"], chance_inside = found_inside(y, p, cells, villages)
            chance = {"whole": np.array([number_of(v, len(y)) / len(y) for v in VISITS]),
                      "inside": chance_inside[:, 0]}
            visits += visit_lines(setting, data_set, found, chance)

            # 2. tests at 20 % visits
            for scope in ["whole", "inside"]:
                if setting == "village":
                    for a, b in STACK_PAIRS:
                        stack_pairs.append({"setting": setting, "data_set": data_set, "scope": scope, "a": a, "b": b,
                                            **paired(found[a, scope][AT], found[b, scope][AT])})
                controls = [control for control in CONTROLS if control in lists]
                for head in HEADS:
                    control_pairs.append({"setting": setting, "data_set": data_set,
                                          **against_controls(found, head, controls, scope)})

            # 3. local cuts in a held-out country
            if setting == "country":
                preds = {arm: lists[arm].to_numpy(float) for arm in HEADS}
                for k in KS:
                    lines, pairs = local_cut_lines(data_set, *local_cuts(y, preds, villages, cells, k))
                    cuts += lines
                    cut_pairs += pairs
            print(f"  {setting}: {data_set}: {len(y):,} fields, {len(arms)} lists")

    OUT.mkdir(parents=True, exist_ok=True)
    visits = pd.DataFrame(visits)
    visits.to_csv(OUT / "visits.csv", index=False)
    with_holm(pd.DataFrame(stack_pairs), ["setting", "scope", "a", "b"]).to_csv(OUT / "visit_pairs.csv", index=False)
    controls = with_holm(pd.DataFrame(control_pairs), ["setting", "scope", "head"])
    controls["beats_every_control"] = (controls.smallest_difference > 0) & (controls.p_holm < 0.05)
    controls.to_csv(OUT / "against_controls.csv", index=False)
    pd.DataFrame(cuts).to_csv(OUT / "kshot.csv", index=False)
    with_holm(pd.DataFrame(cut_pairs), ["arm", "k"]).to_csv(OUT / "kshot_pairs.csv", index=False)

    at_20 = visits[(visits.visit == WEAK) & visits.arm.isin(["S0+", "S1+", "S6+", "GL", "GLc", "ZERO"])]
    print(at_20.pivot_table(index=["setting", "scope", "data_set"], columns="arm", values="found").round(3))
