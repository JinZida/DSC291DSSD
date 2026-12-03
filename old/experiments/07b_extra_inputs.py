"""07b  More inputs: do weather, soil, terrain and radar add to place and simple pictures?

RQ: do inputs with no picture add to the stack of place and simple pictures?  (stack S1x+ against S1+)

Four blocks of inputs, from the open copy. W and SR are given for each SEASON month (1 to 9);
the bands of M are given for each calendar month.
    W   weather: AgERA5 air temperature and rain, CHIRPS rain        (9 months x 3)
    SO  soil: the 14 SoilGrids layers (250 m)                         (14)
    TR  terrain: elevation, slope, relief                             (3)
    SR  Sentinel-1 radar: VV and VH in dB                             (9 months x 2)
        Zimbabwe 2024 has its own radar table (10 m); the other data sets share one table.
Each value gets one more column that says "missing". Six models:
    W, SO, TR, SR   a Ridge head on each block
    XR              a Ridge head on the monthly table M and all four blocks
    XG              boosted trees on the same table

For each data set: the ladder of piece 04 (village folds 1 to 4, the 2 km gap, the inner folds),
with the six models and one more stack:   S1x+ = S1+ and W, SO, TR, SR, XR, XG.
Then score the test rows of the 4 folds together, and test S1x+ against S1+ on the same fields.
pooled.csv: one number over the data sets: the mean RMSE change of S1x+ against S1+.

Weather and soil change slowly in space, so they also tell where a field lies. A gain is a gain
over place and pictures. It is no proof of a cause.

The same run with shuffled yields is the leak test: then every score must be near 0.

Writes results/07b_extra_inputs/: predictions.parquet, metrics.csv, paired.csv, pooled.csv, shuffle_flags.csv
Run from the repository folder:   python experiments/07b_extra_inputs.py      (about 40 minutes)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from crop import data, extra, features, ladder, scores, splits

OUT = Path("results/07b_extra_inputs")
SIX = ["W", "SO", "TR", "SR", "XR", "XG"]
STACKS = {**ladder.STACKS, "S1x+": [*ladder.STACKS["S1+"], *SIX]}
RADAR = ["s1_vv_db", "s1_vh_db"]


def load_radar(fields):
    """Radar (n, 9 months, 2): VV and VH of each season month, empty where it is not valid."""
    # Zimbabwe 2024 is read from its own 10 m table, every other data set from extra_radar_s1.
    out = np.full((len(fields), extra.MONTHS, len(RADAR)), np.nan)
    zimbabwe_2024 = (fields.data_set == "zimbabwe_2024").to_numpy()
    for table, here in [("extra_radar_s1", ~zimbabwe_2024), ("extra_radar_zimbabwe2024_10m", zimbabwe_2024)]:
        radar = data.query(f"select field_season_id, season_month, s1_vv_db, s1_vh_db, s1_valid from {table}")
        ids = fields.field_season_id[here]
        out[here] = np.stack([extra.one_value_per_month(radar, ids, column, "s1_valid") for column in RADAR], axis=2)
    return out


def load_blocks(fields):
    """The four blocks for all open fields, one row per row of `fields`."""
    ids = fields.field_season_id
    return {"W": extra.load_weather(ids), "SO": extra.load_soil(ids), "TR": extra.load_terrain(ids),
            "SR": load_radar(fields)}


def six_inputs(blocks, here, X_M):
    """The inputs of the six models for one data set (rows `here` of the open fields)."""
    # XR and XG get one table. The column order is fixed: M, then W, SO, TR, SR, each block
    # followed by its "missing" flags.
    flagged = {name: extra.with_flags(values[here]) for name, values in blocks.items()}
    X_all = np.column_stack([X_M, *flagged.values()])
    return {**flagged, "XR": X_all}, {"XG": X_all}


if __name__ == "__main__":
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 else data.SCORED
    fields = data.load_fields()
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)
    blocks = load_blocks(fields)

    tables = []
    with threadpool_limits(4):
        for run in ["new", "shuffled"]:
            for data_set in data_sets:
                here = (fields.data_set == data_set).to_numpy()
                df = fields[here].reset_index(drop=True)
                y = df.yield_t_ha.to_numpy()
                if run == "shuffled":
                    y = ladder.shuffled(y)
                X_A1 = A1.reindex(df.field_season_id).to_numpy()
                X_M = M.reindex(df.field_season_id).to_numpy()
                ridge_six, trees_six = six_inputs(blocks, here, X_M)
                folds = [(k, *splits.village_split(df, k)) for k in splits.OPEN_FOLDS]
                pred = ladder.run_folds(df, y, ridge_inputs={"A1": X_A1, "M": X_M, **ridge_six},
                                        tree_inputs={"G": X_M, **trees_six}, folds=folds, stacks=STACKS)
                tables.append(pred.assign(run=run))
    pred = pd.concat(tables, ignore_index=True)
    new, mixed = pred[pred.run == "new"], pred[pred.run == "shuffled"]

    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    metrics = scores.score_table(new[new.arm.isin([*SIX, "M", "G", "S0+", "S1+", "S1x+"])])
    metrics.to_csv(OUT / "metrics.csv", index=False)
    scores.paired_table(new, [("S1x+", "S1+")], family=len(data.SCORED)).to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame([scores.pooled_effect(new, "S1x+", "S1+")]).to_csv(OUT / "pooled.csv", index=False)
    # the shuffled run needs its point scores only: 20 re-draws are enough there
    shuffled = scores.score_table(mixed[mixed.arm.isin([*SIX, "S0+", "S1+", "S1x+"])], draws=20)
    scores.shuffle_flags(shuffled).to_csv(OUT / "shuffle_flags.csv", index=False)
    print(metrics.pivot(index="data_set", columns="arm", values="r2")[["S0+", "S1+", "S1x+"]].round(3))
