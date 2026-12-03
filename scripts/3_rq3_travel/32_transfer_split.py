"""32  RQ2 x RQ3: in a new country, does a model still find the good VILLAGES, and the good FIELDS inside them?

Piece 31 scored transfer only inside villages. Here its saved predictions are split as in RQ2:
    between villages   rank of the village-season means: does the model order the villages?
    inside villages    rank of each field minus its village mean (= piece 31's score)
and, as a diagnostic, the R2 each part could reach if a few local crop cuts fixed the level and the scale:
the squared correlation of the village means (weighted by fields) and of the field deviations. With RQ2's
exact split, R2 = s x r2_between + (1 - s) x r2_inside. The test yields are used to score, never to fit.

3 inputs (A1, M, GL) x 3 targets (tonnes, z, centred c) x home (village folds) / abroad (new country).
A centred head has no between part by design: its village means are all the same.
Combination: the village means of the z head + the field deviations of the c head.

Writes results/32_transfer_split/: scores.csv, pooled.csv, combination.csv
Run from the repository folder:   python scripts/3_rq3_travel/32_transfer_split.py      (about 10 minutes)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield import scores

PRED = Path("results/31_targets/predictions.parquet")
OUT = Path("results/32_transfer_split")
INPUTS = ["A1", "M", "GL"]
TARGETS = {"tonnes": "", "z": "z", "c": "c"}
SETTINGS = {"village": "home", "country": "abroad"}


def cell_table(part):
    """One row per village-season: its village, number of fields, mean yield and mean prediction."""
    return part.groupby("cell", sort=True).agg(village=("village", "first"), n=("y", "size"), y=("y", "mean"),
                                               p=("p", "mean"))


def rank_between_in_draws(cells, W):
    """Spearman of the village-season means, in each re-draw (a drawn village brings all its cells)."""
    times = W.astype(int)
    return np.array([scores.spearman(np.repeat(cells.y.to_numpy(), t), np.repeat(cells.p.to_numpy(), t))
                     for t in times])


def squared_corr(a, b, weights=None):
    """The R2 after the best level-and-scale fix: the squared (weighted) correlation of a and b."""
    if np.ptp(b) < 1e-6:
        return 0.0                                     # no spread: this part explains nothing
    c = np.cov(a, b, aweights=weights)
    return float(c[0, 1] ** 2 / (c[0, 0] * c[1, 1]))


def score_head(part, seed):
    """Every score of one head on one data set, plus its re-draws of the two ranks."""
    part = part.sort_values("field_season_id")
    y, p, cell = part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy()
    cells = cell_table(part)
    inside = scores.rank_inside_in_draws(y, p, cell, scores.village_draws(part.village.to_numpy(), seed=seed))
    between = rank_between_in_draws(cells, scores.village_draws(cells.village.to_numpy(), seed=seed))
    deviation_y, deviation_p = y - scores.cell_mean(y, cell), p - scores.cell_mean(p, cell)
    line = {"n_fields": len(y), "n_cells": len(cells), "s": scores.split_r2(y, p, cell)["s"],
            "rank_between": between[0], "rank_inside": inside[0],
            "r2_between_cal": squared_corr(cells.y.to_numpy(), cells.p.to_numpy(), cells.n.to_numpy()),
            "r2_inside_cal": squared_corr(deviation_y, deviation_p),
            "r2_raw": scores.r2(y, p)}
    line["rank_between_low"], line["rank_between_high"] = scores.interval(between)
    line["rank_inside_low"], line["rank_inside_high"] = scores.interval(inside)
    return line, between, inside


def pooled(draws):
    """Mean over the data sets in each re-draw, then its 95 % interval and two-sided p."""
    mean = np.nanmean(np.vstack(draws), axis=0)
    low, high = scores.interval(mean)
    return {"mean": float(mean[0]), "low": low, "high": high, "p": scores.p_value(mean)}


if __name__ == "__main__":
    pred = pd.read_parquet(PRED, columns=["run", "setting", "data_set", "arm", "field_season_id", "y", "p", "cell",
                                          "village"])
    pred = pred[pred.run == "new"]
    lines, draws = [], {}
    for k, data_set in enumerate(sorted(pred.data_set.unique())):
        print(data_set, flush=True)
        for setting, inp, (target, suffix) in [(s, i, t) for s in SETTINGS for i in INPUTS for t in TARGETS.items()]:
            part = pred[(pred.data_set == data_set) & (pred.setting == setting) & (pred.arm == inp + suffix)]
            line, between, inside = score_head(part, seed=[scores.SEED, k])
            if target == "c":                          # no between part by design
                between = np.full_like(between, np.nan)
                line.update(rank_between=np.nan, rank_between_low=np.nan, rank_between_high=np.nan, r2_between_cal=0.0)
            if target != "tonnes":                     # z and c heads are not on the t/ha scale
                line["r2_raw"] = np.nan
            line["r2_cal"] = line["s"] * line["r2_between_cal"] + (1 - line["s"]) * line["r2_inside_cal"]
            lines.append({"setting": setting, "data_set": data_set, "input": inp, "target": target, **line})
            draws[(setting, inp, target)] = draws.get((setting, inp, target), []) + [(between, inside)]
    table = pd.DataFrame(lines)

    summary = []
    for (setting, inp, target), parts in draws.items():
        for score, index in [("rank_between", 0), ("rank_inside", 1)]:
            if target != "c" or score == "rank_inside":
                summary.append({"setting": setting, "input": inp, "model": target, "score": score,
                                **pooled([d[index] for d in parts])})
    for setting in SETTINGS:                          # paired differences on the same fields and re-draws
        for inp in INPUTS:
            for a, b, score, index in [("z", "tonnes", "rank_between", 0), ("c", "tonnes", "rank_inside", 1),
                                       ("z", "tonnes", "rank_inside", 1)]:
                difference = [x[index] - y[index] for x, y in zip(draws[(setting, inp, a)], draws[(setting, inp, b)])]
                summary.append({"setting": setting, "input": inp, "model": f"{a} - {b}", "score": score,
                                **pooled(difference)})
    for inp in INPUTS:                                # abroad minus home, for each head and score
        for target in TARGETS:
            for score, index in [("rank_between", 0), ("rank_inside", 1)]:
                if target == "c" and score == "rank_between":
                    continue
                difference = [x[index] - y[index] for x, y in zip(draws[("country", inp, target)],
                                                                  draws[("village", inp, target)])]
                summary.append({"setting": "abroad - home", "input": inp, "model": target, "score": score,
                                **pooled(difference)})

    wide = table.pivot_table(index=["setting", "data_set", "input"], columns="target",
                             values=["r2_between_cal", "r2_inside_cal", "s"]).reset_index()
    combination = pd.DataFrame({"setting": wide["setting"], "data_set": wide["data_set"], "input": wide["input"],
                                "s": wide[("s", "tonnes")]})
    for target in TARGETS:
        combination[f"r2_cal_{target}"] = (combination.s * wide[("r2_between_cal", target)]
                                           + (1 - combination.s) * wide[("r2_inside_cal", target)])
    combination["r2_cal_z_between_c_inside"] = (combination.s * wide[("r2_between_cal", "z")]
                                                + (1 - combination.s) * wide[("r2_inside_cal", "c")])

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "pooled.csv", index=False)
    combination.to_csv(OUT / "combination.csv", index=False)
    show = pd.DataFrame(summary)
    print(show[~show["model"].str.contains("-")].pivot_table(index=["setting", "model"], columns=["score", "input"],
                                                          values="mean").round(3).to_string())
