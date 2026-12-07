"""11  The ladder: place models, picture models and stacks, on the fixed all-year spatial folds.

RQ1: do pictures add to a place model that knows the year?  (stack S1+ against stack S0+)

For each data set, and for each test fold k = 1, 2, 3, 4:
    1. split:   test = the fields of fold k; train = the other development folds.
                Whole spatial clusters stay together across years, with more than 2 km between folds.
    2. fit the place models, Ridge on A1 and M, and boosted trees on M on the train rows.
       Predict the test rows with each fitted model.
    3. stack:   each single model also predicts each train row, from a fit that did not see
                it (the inner folds); the stack weights are learned on these predictions
Then score the test rows of the 4 folds together.

The same run with shuffled yields is the leak test. It flags a suspiciously high R2 or
an inside-village rank far from zero.

Reads the development fields and calendar-month pictures from the shared team release.
Writes results/11_first_ladder/: predictions.parquet, metrics.csv, paired.csv, shuffle_flags.csv, two_folds.csv
Run from the repository folder:   python scripts/1_rq1_value/11_first_ladder.py      (about 20 minutes)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cropyield import data, features, ladder, scores, splits

OUT = Path("results/11_first_ladder")
PAIRS = [("S1+", "S0+"), ("S0+", "S0"), ("S1", "S0")]


def two_folds(pred):
    """Side check: some village-seasons have fields in two folds. Is the rank inside villages the
    same when such a village-season counts as one group per fold?"""
    lines = []
    first = pred.drop_duplicates(["data_set", "field_season_id"])
    folds_per_cell = first.groupby(["data_set", "cell"]).fold.nunique()
    for data_set in folds_per_cell[folds_per_cell > 1].index.get_level_values("data_set").unique():
        cells = folds_per_cell.loc[data_set]
        split_cells = cells[cells > 1].index
        for arm in ["S0+", "S1+", "A1", "M", "G"]:
            part = pred[(pred.data_set == data_set) & (pred.arm == arm)].sort_values("field_season_id")
            y, p, cell = part.y.to_numpy(), part.p.to_numpy(), part.cell.to_numpy().astype(str)
            cell_and_fold = np.array([f"{c}|{k}" for c, k in zip(cell, part.fold)], dtype=object)
            lines.append({"data set": data_set, "model": arm, "village-seasons": len(cells),
                          "in two folds": len(split_cells),
                          "fields in them": int(((first.data_set == data_set) & first.cell.isin(split_cells)).sum()),
                          "rank inside": scores.rank_inside(y, p, cell),
                          "rank inside, one group per fold": scores.rank_inside(y, p, cell_and_fold),
                          "fields in groups of 3+": int((scores.cell_size(cell) >= 3).sum()),
                          "the same, per fold": int((scores.cell_size(cell_and_fold) >= 3).sum())})
    return pd.DataFrame(lines)


if __name__ == "__main__":
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 else data.SCORED
    fields = data.load_fields()
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)

    tables = []
    with threadpool_limits(4):
        for run in ["new", "shuffled"]:
            for data_set in data_sets:
                df = fields[fields.data_set == data_set].reset_index(drop=True)
                y = df.yield_t_ha.to_numpy()
                # leak test: same pipeline, yields permuted inside the data set
                if run == "shuffled":
                    y = ladder.shuffled(y)
                X_A1 = A1.reindex(df.field_season_id).to_numpy()
                X_M = M.reindex(df.field_season_id).to_numpy()
                # test = fold k; train = the other development folds, separated by the 2 km clustering rule
                folds = [(k, *splits.village_split(df, k)) for k in splits.OPEN_FOLDS]
                pred = ladder.run_folds(df, y, ridge_inputs={"A1": X_A1, "M": X_M}, tree_inputs={"G": X_M},
                                        folds=folds)
                tables.append(pred.assign(run=run))
    pred = pd.concat(tables, ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    metrics = scores.score_table(pred, by=("run", "data_set", "arm"))
    metrics.to_csv(OUT / "metrics.csv", index=False)
    new = pred[pred.run == "new"]
    # S1+ vs S0+ is the RQ1 headline; Holm over the 9 data sets
    scores.paired_table(new, PAIRS, family=len(data.SCORED)).to_csv(OUT / "paired.csv", index=False)
    scores.shuffle_flags(metrics[metrics.run == "shuffled"]).to_csv(OUT / "shuffle_flags.csv", index=False)
    two_folds(new).to_csv(OUT / "two_folds.csv", index=False)
    print(metrics[metrics.run == "new"].pivot(index="data_set", columns="arm", values="r2").round(3))
