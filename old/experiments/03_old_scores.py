"""03  The exact split of R2, on the saved predictions of 22 Nov.

RQ2: does the skill come from the difference between villages, or from the order inside a village?

    R2 = s * R2_between + (1 - s) * R2_inside
    s  = the share of the yield spread that lies between village-seasons

No model is fitted here. We take the saved predictions of 22 Nov from the archive repository (stacks
S0, S1 and S6, made with the old inner folds; each open field is predicted once, by the fold that
tests it) and score them with the score card of this code (crop/scores.py).

Steps:
    1. read the saved predictions: the 6 older data sets from one file, the 3 newer ones from one file each.
       The 3 newer data sets have no S6. Their S6b (S6 without MOSAIKS and fine-tuned Presto) stands in
       for it, as in the old code and the paper.
    2. add the village and the village-season of each field (from the open copy of the data file)
    3. score each data set and stack on its pooled test fields, with 95 % intervals from 2,000
       re-draws of villages
    4. three more scores: MAE, and two scores on the rule of 22 Nov for Table tab:where of the paper
       (R2 inside villages and the interval of the rank inside villages, both on cells of 3+ fields only)

Writes results/03_old_scores/metrics.csv
Run from the repository folder (C:/Dev/DSC291DSSD), with PYTHONPATH=. (or: python run_all.py NN):
    python experiments/03_old_scores.py      (about 6 minutes; Kenya takes most of it)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from crop import data, scores

ARCHIVE = Path("C:/Dev/DSC-291-Final-Project/experiments")       # the repository of 22 Nov
OUT = Path("results/03_old_scores")
NEWER = ["tanzania_oaf", "zambia_oaf", "rwanda_oaf"]
ARMS = ["S0", "S1", "S6"]            # place; place + simple pictures; + foundation models


def saved_predictions():
    """One row per field and stack: field_season_id, data_set, arm, y, p."""
    older = pd.read_parquet(ARCHIVE / "stage1_max_r2/results/bakeoff/fm_predictions.parquet",
                            columns=["field_season_id", "data_set", "arm", "y", "p", "row_set"])
    older = older[(older.row_set == "liberal") & older.arm.isin(ARMS)].drop(columns="row_set")
    tables = [older]
    for name in NEWER:
        part = pd.read_parquet(ARCHIVE / f"stage1_oaf5/results/ladder/liberal__{name}.parquet",
                               columns=["field_season_id", "arm", "y", "p"])
        part = part[part.arm.isin(["S0", "S1", "S6b"])]
        # these 3 data sets have no S6. Their S6b (S6 without MOSAIKS and fine-tuned Presto) stands in
        # for it, as in the old code and the paper.
        tables.append(part.assign(data_set=name, arm=part.arm.replace({"S6b": "S6"})))
    return pd.concat(tables, ignore_index=True)


def mae_and_old_rule(pred):
    """MAE on all fields, and two scores on the rule of 22 Nov, where only the cells of 3 or more fields count."""
    lines = []
    for (data_set, arm), part in pred.sort_values("field_season_id").groupby(["data_set", "arm"]):
        y, p = part.y.to_numpy(), part.p.to_numpy()
        cells, villages = part.cell.to_numpy(), part.village.to_numpy()
        big = scores.cell_size(cells) >= scores.MIN_CELL
        y_big, p_big, cells_big = y[big], p[big], cells[big]
        W = scores.village_draws(villages[big])            # the old rule: re-draw only the villages of these cells
        low, high = scores.interval(scores.rank_inside_in_draws(y_big, p_big, cells_big, W))
        lines.append({"data_set": data_set, "arm": arm, "mae": np.mean(np.abs(p - y)),
                      "r2_within_3plus": scores.r2(scores.centred(y_big, cells_big), scores.centred(p_big, cells_big)),
                      "rank_inside_low_old_rule": low, "rank_inside_high_old_rule": high})
    return pd.DataFrame(lines)


if __name__ == "__main__":
    fields = data.load_fields()[["field_season_id", "village", "cell"]]
    # every saved prediction is for an open field (we checked this), so this merge drops no row
    pred = saved_predictions().merge(fields, on="field_season_id")
    print(pred.groupby(["data_set", "arm"]).size().unstack())

    metrics = scores.score_table(pred, by=("data_set", "arm"))
    metrics = metrics.merge(mae_and_old_rule(pred), on=["data_set", "arm"])
    metrics["data_set"] = pd.Categorical(metrics.data_set, data.SCORED)      # the order of the paper
    metrics = metrics.sort_values(["data_set", "arm"])

    OUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    print(metrics[["data_set", "arm", "n_fields", "s", "r2_between", "r2_inside", "part_between", "part_inside",
                   "r2"]].round(3).to_string(index=False))
