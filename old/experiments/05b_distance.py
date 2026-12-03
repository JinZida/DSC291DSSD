"""05b  The distance curve: do the pictures help more when the nearest training field is far away?

RQ1, a step in space. It is the village split of 04 with a wider gap around the test fields.

For each gap d = 5, 10, 20 km, each data set, and each test fold k = 1, 2, 3, 4:
    1. split "gap":   test = the fields of fold k (the same as in 04);
                      train = the train rows of 04, minus each field nearer than d km to a test field
    2. split "size":  the control. The same test rows. Train = as many train rows of 04 as the gap
                      keeps, taken at random. It shows what a smaller train set alone costs.
    3. fit the models and stacks of 04 on each split. The inner folds keep the frozen 2 km gap:
       a model is tuned for 2 km and tested farther away.
A point (data set, d) is made only when each of the 4 folds keeps 100 train rows or more.
The 2 km point is the village split of 04 itself (read from results/04_ladder).

Then score the test rows of the 4 folds together:
    pictures.csv   S1+ against S0+ at each gap: what the pictures add (Holm over the 9 data sets of one gap)
    distance.csv   each gap against its control of the same size, for S0+ and for S1+: what the distance costs
The same run with shuffled yields is the leak test: then every score must be near 0.

Reads  results/04_ladder/predictions.parquet (the 2 km point)
Writes results/05b_distance/: predictions.parquet, kept.csv, metrics.csv, pictures.csv, distance.csv, shuffle_flags.csv
Run from the repository folder:   python experiments/05b_distance.py      (about 70 minutes)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from crop import data, features, ladder, scores, splits

OUT = Path("results/05b_distance")
LADDER = Path("results/04_ladder/predictions.parquet")
GAPS_KM = [5.0, 10.0, 20.0]
MIN_TRAIN = 100                     # a point needs this many train rows in each fold
ARMS = ["S0+", "S1+", "M"]          # the models we keep


# ---------------------------------------------------------------- the two splits of one point

def gap_split(df, k, km):
    """The village split of fold k, minus each train row nearer than `km` to a test row."""
    train, test = splits.village_split(df, k)
    points = splits.xyz(df)
    near = splits.nearest_km(points[train], points[test]) < km
    return train[~near], test


def same_size_split(df, k, km):
    """The control of gap_split: as many train rows as it keeps, taken at random from the village split."""
    train, test = splits.village_split(df, k)
    kept = len(gap_split(df, k, km)[0])
    rng = np.random.default_rng([splits.SEED, k, round(km * 1000)])     # its own seed for each fold and gap
    return np.sort(rng.choice(train, size=kept, replace=False)), test


def kept_table(df):
    """For each gap and fold: the train rows of the village split, and how many of them each split keeps."""
    points = splits.xyz(df)
    lines = []
    for km in GAPS_KM:
        for k in splits.OPEN_FOLDS:
            village_train, test = splits.village_split(df, k)
            train, _ = gap_split(df, k, km)
            control, _ = same_size_split(df, k, km)
            nearest = splits.nearest_km(points[train], points[test]).min() if len(train) else np.nan
            lines.append({"data_set": df.data_set.iloc[0], "gap_km": km, "fold": k, "test": len(test),
                          "train_village_split": len(village_train), "train_kept": len(train),
                          "train_control": len(control), "nearest_kept_km": float(nearest)})
    return pd.DataFrame(lines)


def made_points(kept):
    """The points (data set, gap km) where each fold keeps MIN_TRAIN train rows or more."""
    smallest = kept.groupby(["data_set", "gap_km"]).train_kept.min()
    return [point for point, n in smallest.items() if n >= MIN_TRAIN]


# ---------------------------------------------------------------- the fits

def fit_points(fields, M, A1, points):
    """The models of 04 on the gap split and on the size split of each point, for runs new and shuffled."""
    tables = []
    for run in ["new", "shuffled"]:
        for data_set, km in points:
            df = fields[fields.data_set == data_set].reset_index(drop=True)
            y = df.yield_t_ha.to_numpy()
            if run == "shuffled":
                y = ladder.shuffled(y)
            X_A1 = A1.reindex(df.field_season_id).to_numpy()
            X_M = M.reindex(df.field_season_id).to_numpy()
            for kind, make in [("gap", gap_split), ("size", same_size_split)]:
                folds = [(k, *make(df, k, km)) for k in splits.OPEN_FOLDS]
                pred = ladder.run_folds(df, y, ridge_inputs={"A1": X_A1, "M": X_M}, tree_inputs={"G": X_M},
                                        folds=folds)
                tables.append(pred[pred.arm.isin(ARMS)].assign(split_type=f"{kind}_{km:g}km", run=run))
    return pd.concat(tables, ignore_index=True)


def village_point(data_sets):
    """The 2 km point: the predictions of 04 on the village split (run new)."""
    village = pd.read_parquet(LADDER)
    village = village[(village.run == "new") & village.arm.isin(ARMS) & village.data_set.isin(data_sets)]
    return village.drop(columns="run").assign(split_type="gap_2km")


# ---------------------------------------------------------------- the two comparisons

def pictures_table(pred):
    """What the pictures add at each gap: S1+ against S0+, Holm over the 9 data sets of one gap."""
    tables = []
    for km in [2.0, *GAPS_KM]:
        part = pred[pred.split_type == f"gap_{km:g}km"]
        if len(part):
            found = scores.paired_table(part, [("S1+", "S0+")], family=len(data.SCORED))
            tables.append(found.assign(gap_km=km))
    return pd.concat(tables, ignore_index=True)


def distance_table(pred, points):
    """What the distance costs: the gap split against its control of the same size, for S0+ and S1+."""
    tables = []                     # one data set per call of paired_table: no Holm (p_holm = p)
    for data_set, km in sorted(points):
        part = pred[(pred.data_set == data_set) & pred.split_type.isin([f"gap_{km:g}km", f"size_{km:g}km"])]
        part = part.assign(arm=part.arm + "@" + part.split_type.str.split("_").str[0])     # "S0+@gap", ...
        found = scores.paired_table(part, [("S0+@gap", "S0+@size"), ("S1+@gap", "S1+@size")])
        tables.append(found.assign(gap_km=km, model=found.a.str.split("@").str[0]))
    return pd.concat(tables, ignore_index=True)


if __name__ == "__main__":
    data_sets = sys.argv[1].split(",") if len(sys.argv) > 1 else data.SCORED
    fields = data.load_fields()
    M = features.monthly_table(data.load_pictures())
    A1 = features.season_table(M)

    kept = pd.concat([kept_table(fields[fields.data_set == name].reset_index(drop=True)) for name in data_sets],
                     ignore_index=True)
    points = made_points(kept)
    print("points:", ", ".join(f"{name} {km:g} km" for name, km in points))
    with threadpool_limits(4):
        pred = fit_points(fields, M, A1, points)

    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    kept.to_csv(OUT / "kept.csv", index=False)
    new = pd.concat([village_point(data_sets), pred[pred.run == "new"].drop(columns="run")], ignore_index=True)
    metrics = scores.score_table(new, by=("split_type", "data_set", "arm"))
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pictures_table(new).to_csv(OUT / "pictures.csv", index=False)
    distance_table(new, points).to_csv(OUT / "distance.csv", index=False)

    shuffled = scores.score_table(pred[pred.run == "shuffled"], by=("split_type", "data_set", "arm"), draws=20)
    flags = scores.shuffle_flags(shuffled)
    flags.insert(0, "split_type", shuffled.split_type.to_numpy())
    flags.to_csv(OUT / "shuffle_flags.csv", index=False)
    print(metrics.pivot(index=["data_set", "arm"], columns="split_type", values="r2").round(3))
