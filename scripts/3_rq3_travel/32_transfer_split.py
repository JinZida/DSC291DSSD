"""32  RQ2 x RQ3: in a new country, does a model still find the good VILLAGES, and the good FIELDS inside them?

Piece 31 scored transfer only inside villages. Here its saved predictions are split as in RQ2:
    between villages   rank of the village-season means: does the model order the villages?
    inside villages    rank of each field minus its village mean (= piece 31's score)
and, as an in-sample diagnostic, the R2 after fitting a separate level and scale to each part using all test yields:
the squared correlation of the village means (weighted by fields) and of the field deviations. With RQ2's
exact split, R2 = s x r2_between + (1 - s) x r2_inside. This is an oracle calibration, separate from the
ranking results. The head and stack predictions were made without these test yields.

8 inputs (A1, M, P, GL, GB, OE, AE, TS) and their stack S x 3 targets (tonnes, z, centred c)
x home (all-year spatial folds 1–4) / abroad (new country). The stack is the unit of RQ3; each head on its own tests the math.
A centred head estimates deviations. Its between part is omitted even if preprocessing leaves small cell means.
Combination: the village means of the z head + the field deviations of the c head.
Additional paired stack contrasts compare centred with z and the centring gain abroad with the gain at home.
As a separate sensitivity, compute the rank in each village-season first, then average within and across surveys.

Writes results/32_transfer_split/: scores.csv, pooled.csv, combination.csv, local_order.csv
Run from the repository folder:   python scripts/3_rq3_travel/32_transfer_split.py      (a few minutes)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield import scores, transfer

PRED = Path("results/31_targets/predictions.parquet")
OUT = Path("results/32_transfer_split")
INPUTS = ["A1", "M", "P", "GL", "GB", "OE", "AE", "TS", "S"]       # the 8 heads and their stack (arm S, Sz, Sc)
TARGETS = {"tonnes": "", "z": "z", "c": "c"}
SETTINGS = {"village": "home", "country": "abroad"}


def cell_table(part):
    """One row per village-season: its village, number of fields, mean yield and mean prediction."""
    return part.groupby("cell", sort=True).agg(village=("village", "first"), n=("y", "size"), y=("y", "mean"),
                                               p=("p", "mean"))


def rank_between_in_draws(cells, W):
    """Spearman of the village-season means, in each re-draw (a drawn village brings all its cells)."""
    return scores.spearman_in_draws(cells.y.to_numpy(), cells.p.to_numpy(), W)


def squared_corr(a, b, weights=None):
    """The R2 after the best level-and-scale fix: the squared (weighted) correlation of a and b."""
    if np.ptp(b) < 1e-6:
        return 0.0                                     # no spread: this part explains nothing
    c = np.cov(a, b, aweights=weights)
    return float(c[0, 1] ** 2 / (c[0, 0] * c[1, 1]))


def score_head(part, seed): # the main scoring function. NOTE: a "c" head has no between part (the main loop blanks it)
    """Every score of one head on one data set, plus its re-draws of the two ranks."""
    part = part.sort_values("field_season_id")
    y, p, cell = part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy() # retrieve rows
    cells = cell_table(part)
    inside = scores.rank_inside_in_draws(y, p, cell, scores.village_draws(part.village.to_numpy(), seed=seed)) # cluster bootstrap: 2,000 random re-draws of WHOLE villages (+ the real data) -> 2,001 ranks; for the 95 % interval, not against leakage
    between = rank_between_in_draws(cells, scores.village_draws(cells.village.to_numpy(), seed=seed)) # same seed, same villages as "inside". Seed [SEED, k] = 20261029 + data set number; any fixed seed works
    deviation_y, deviation_p = y - scores.cell_mean(y, cell), p - scores.cell_mean(p, cell) # each field minus its village-season mean (the inside part)
    line = {"n_fields": len(y), "n_cells": len(cells), "s": scores.split_r2(y, p, cell)["s"],
            "rank_between": between[0], "rank_inside": inside[0], # core argument
            "r2_between_cal": squared_corr(cells.y.to_numpy(), cells.p.to_numpy(), cells.n.to_numpy()), # Only for future work not core argument
            "r2_inside_cal": squared_corr(deviation_y, deviation_p), # Not needed for the core argument
            "r2_raw": scores.r2(y, p)}
    line["rank_between_low"], line["rank_between_high"] = scores.interval(between)
    line["rank_inside_low"], line["rank_inside_high"] = scores.interval(inside)
    return line, between, inside


def pooled(draws):
    """Equal mean over all surveys in each draw. A missing survey makes that draw undefined."""
    mean = np.mean(np.vstack(draws), axis=0)
    low, high = scores.interval(mean)
    return {"mean": float(mean[0]), "low": low, "high": high, "p": scores.p_value(mean)}


def matched_heads(survey):
    """Use the same field outcomes and village clusters in every paired comparison of a survey."""
    keys = ["field_season_id", "y", "cell", "village"]
    groups = survey.groupby(["setting", "arm"], sort=False)
    reference = None
    for setting, inp, (target, suffix) in [(s, i, t) for s in SETTINGS for i in INPUTS for t in TARGETS.items()]: # every setting, input and target; the arm is input + suffix ("", "z" or "c"), e.g. GLc
        label = (setting, inp + suffix)
        part = groups.get_group(label).sort_values("field_season_id").reset_index(drop=True)
        if part.field_season_id.duplicated().any() or part[keys].isna().any().any() or not np.isfinite(part.p).all():
            raise ValueError(f"Duplicate field or missing data for {label}")
        if reference is None:
            reference = part[keys]
        elif not part[keys].equals(reference):
            raise ValueError(f"Unmatched fields or outcomes for {label}")
        yield setting, inp, target, part


def stack_contrasts(draws):
    """Paired inside ranks, subtracting within a survey and a village draw before averaging surveys."""
    def gain(setting, baseline):
        c = draws[setting, "S", "c"]
        b = draws[setting, "S", baseline]
        return np.stack([ci - bi for (_, ci), (_, bi) in zip(c, b, strict=True)])

    def row(setting, model, values):
        return {"setting": setting, "input": "S", "model": model, "score": "rank_inside", **pooled(values)}

    interaction = gain("country", "tonnes") - gain("village", "tonnes")
    return [row(s, "c - z", gain(s, "z")) for s in SETTINGS] + [row("abroad - home", "c - tonnes", interaction)]


def local_order(pred):
    """Average Spearman across eligible village-seasons within each survey, then give every survey equal weight.
    Exclude constant outcomes. Constant predictions in a cell with variable yields have zero ordering skill.
    Resample whole villages with eligible cells, pairing both predictions on every draw."""
    country = pred[(pred.setting == "country") & pred.arm.isin(["S", "Sc"])]
    counts, means = {}, {}
    for i, (name, survey) in enumerate(country.groupby("data_set", sort=True)):
        keys = ["field_season_id", "village", "cell", "y"]
        wide = survey.pivot(index=keys, columns="arm", values="p").reset_index()
        if wide[["S", "Sc"]].isna().any().any():
            raise ValueError(f"Unmatched stack predictions in {name}")
        cells, skipped = [], 0
        for (v, _), part in wide.groupby(["village", "cell"]):
            if len(part) < scores.MIN_CELL:
                continue
            y, t, c = part[["y", "S", "Sc"]].to_numpy().round(9).T
            if np.ptp(y) == 0:
                skipped += 1
                continue
            cells.append((v, scores.spearman(y, t), scores.spearman(y, c)))
        if not cells:
            raise ValueError(f"No eligible village-seasons in {name}")
        villages, t, c = zip(*cells)
        counts[name] = dict(eligible_cells=len(cells), constant_y=skipped, constant_tonnes=np.isnan(t).sum(),
                            constant_centred=np.isnan(c).sum())
        W = scores.village_draws(villages, seed=[scores.SEED, i])
        means[name] = (W @ np.nan_to_num(np.column_stack([t, c]))) / W.sum(axis=1, keepdims=True)
    counts["pooled"] = pd.DataFrame(counts).sum(axis=1).to_dict()
    means["pooled"] = np.mean(list(means.values()), axis=0)
    rows = []
    for name, ranks in means.items():
        t, c = ranks.T
        low, high = scores.interval(c - t)
        rows.append(dict(data_set=name, **counts[name], tonnes=t[0], centred=c[0], difference=c[0]-t[0],
                         low=low, high=high))
    return pd.DataFrame(rows)


def main(path=PRED):
    pred = transfer.read_predictions(path, filters=[("run", "==", "new")], # filter only for the non placebo ones
                           columns=["setting", "data_set", "arm", "field_season_id", "y", "p", "cell", "village"])
    lines, draws = [], {}
    for k, (data_set, survey) in enumerate(pred.groupby("data_set", sort=True)): # This loop: for each data set, it runs 2 settings × 9 inputs × 3 targets = 54 heads.
        print(data_set, flush=True)
        for setting, inp, target, part in matched_heads(survey): # filter the dataset
            line, between, inside = score_head(part, seed=[scores.SEED, k]) # Main scoring function -> Makes the Bootstraps as well.
            # Original note on Appendix G's idealised linear head:
            # no between part by design: all village means of a centred head are the same (Appendix G)
            # The target means vanish. Actual prediction means can vary after preprocessing or across spatial fits.
            if target == "c":
                between = np.full_like(between, np.nan)
                line.update(rank_between=np.nan, rank_between_low=np.nan, rank_between_high=np.nan, r2_between_cal=0.0) # centered does not have between
            if target != "tonnes":                     # z and c heads are not on the t/ha scale
                line["r2_raw"] = np.nan # R2 only on the t/ha scale
            # The conclusion reference in the original note below refers to an earlier draft.
            line["r2_cal"] = line["s"] * line["r2_between_cal"] + (1 - line["s"]) * line["r2_inside_cal"] # FUTURE WORK: R2 after a perfect level and scale (the earlier draft's 0.093)
            lines.append({"setting": setting, "data_set": data_set, "input": inp, "target": target, **line})
            draws[(setting, inp, target)] = draws.get((setting, inp, target), []) + [(between, inside)]
    table = pd.DataFrame(lines)

    summary = []
    for (setting, inp, target), parts in draws.items(): # This loop: for each of the 54 heads (2 settings × 9 inputs × 3 targets); parts = its 9 data sets
        for score, index in [("rank_between", 0), ("rank_inside", 1)]:
            if target != "c" or score == "rank_inside":
                summary.append({"setting": setting, "input": inp, "model": target, "score": score,
                                **pooled([d[index] for d in parts])}) # pooled -> mean() over all the datasets
    for setting in SETTINGS:                          # paired differences on the same fields and re-draws
        for inp in INPUTS:
            for a, b, score, index in [("z", "tonnes", "rank_between", 0), ("c", "tonnes", "rank_inside", 1),
                                       ("z", "tonnes", "rank_inside", 1)]:
                difference = [x[index] - y[index] for x, y in zip(draws[(setting, inp, a)], draws[(setting, inp, b)])] # the difference in each re-draw, per data set
                summary.append({"setting": setting, "input": inp, "model": f"{a} - {b}", "score": score,
                                **pooled(difference)}) # again pooled -> mean() difference over all datasets here
    # The original T1 notes used "held-out villages" for an older buffered assignment that could split a village.
    # The current all-year assignment keeps each recorded village and spatial component in one fold.
    # THE TEST OF T1 ("what travels", links RQ2 and RQ3): held-out country minus held-out villages for the same head,
    # on the same fields and villages (checked: identical in all 9 data sets), so the same seed gives paired re-draws.
    # Historical example from the previous assignment: the stack on tonnes lost -0.158 OF villages and -0.045 INSIDE.
    # home = held-out villages (setting "village"), abroad = held-out country (setting "country"). The test of T1 in the paper.
    for inp in INPUTS:                                # abroad minus home, for each head and score
        for target in TARGETS:
            for score, index in [("rank_between", 0), ("rank_inside", 1)]:
                if target == "c" and score == "rank_between":
                    continue
                difference = [x[index] - y[index] for x, y in zip(draws[("country", inp, target)],
                                                                  draws[("village", inp, target)])]
                summary.append({"setting": "abroad - home", "input": inp, "model": target, "score": score,
                                **pooled(difference)})

    summary.extend(stack_contrasts(draws))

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
    local_order(pred).to_csv(OUT / "local_order.csv", index=False)
    show = pd.DataFrame(summary)
    print(show[~show["model"].str.contains("-")].pivot_table(index=["setting", "model"], columns=["score", "input"],
                                                          values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
