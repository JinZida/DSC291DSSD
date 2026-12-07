"""Check by hand: the rules that the results of the paper stand on, made again with plain numpy, pandas and scipy.

No function of this repository is used here. So when a number below is equal to the saved number, the code of the
paper did what its text says. Read the file from top to bottom: each step is a few lines.

    1. THE LOCK     the frozen development IDs exclude every sealed field
    2. THE SPLIT    test = the fields of one fold; no training field lies within 2 km of a test field
    3. THE STACK    the weights of the top stack (L4) come from predictions and yields of TRAIN fields only
    4. THE SCORES   R2 of each rung of the ladder, and the rank inside villages of the two heads of RQ3

Run from the repository folder:   python notebook/check_by_hand.py [data set] [fold]      (default: malawi_2023 1)
It prints counts, km, weights and scores. It prints no yield.
"""
import gzip
import hashlib
import os
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import nnls

DATA_SET = sys.argv[1] if len(sys.argv) > 1 else "malawi_2023"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 1            # the test fold
only = [("data_set", "==", DATA_SET)]                        # read only the rows of this data set


def km_to_nearest(a, b):
    """For each field of table a: the km to the nearest field of table b (great circle, every pair)."""
    lat_b, lon_b = np.radians(b.latitude.to_numpy()), np.radians(b.longitude.to_numpy())
    nearest = np.full(len(a), np.inf)
    for start in range(0, len(a), 500):                      # 500 fields at a time, so that memory stays small
        lat = np.radians(a.latitude.to_numpy()[start:start + 500, None])
        lon = np.radians(a.longitude.to_numpy()[start:start + 500, None])
        h = np.sin((lat_b - lat) / 2) ** 2 + np.cos(lat) * np.cos(lat_b) * np.sin((lon_b - lon) / 2) ** 2
        nearest[start:start + 500] = (2 * 6371.0088 * np.arcsin(np.sqrt(h))).min(axis=1)
    return nearest


# ---------------------------------------------------------------- 1. the lock
freeze = Path("protocol/zida_folds.csv.gz")
assert hashlib.sha256(gzip.decompress(freeze.read_bytes())).hexdigest() == "ec1063d62cda4a7d8903760213c0dbf59eb9591e6c03129cb2f0852cfd52bfdd"
assignment = pd.read_csv(freeze)
assert assignment.field_season_id.is_unique and assignment.groupby("spatial_cluster").fold.nunique().eq(1).all()
database = os.environ.get("CROPYIELD_DATA", "data/team_data_full_v1.duckdb")
with duckdb.connect(database, read_only=True) as con:
    fields = con.execute("""
        select field_season_id, data_set, country_iso3, latitude, longitude
        from labels where keep order by field_season_id""").df()
assert set(fields.field_season_id) == set(assignment.field_season_id)
fields = fields.merge(assignment, on="field_season_id", validate="one_to_one")
is_open = fields.fold.between(1, 4)
sealed = fields.loc[fields.fold.eq(0)]
assert len(sealed) == 4509 and is_open.sum() == 31723
print(f"1. THE LOCK   {len(sealed):,} sealed fields; {is_open.sum():,} development fields")
nearest_lock = km_to_nearest(fields[is_open], sealed).min()
assert nearest_lock >= 2.
print(f"   smallest distance between a development field and a sealed field: {nearest_lock:.6f} km")

# ---------------------------------------------------------------- 2. the split
if K not in (1, 2, 3, 4):
    raise ValueError("Choose a development fold 1–4")
part = fields.loc[is_open & fields.data_set.eq(DATA_SET)].reset_index(drop=True)
train, test = part.fold.ne(K), part.fold.eq(K)
assert train.any() and test.any()
assert set(part.loc[train, "spatial_cluster"]).isdisjoint(part.loc[test, "spatial_cluster"])
to_test = km_to_nearest(part[train], part[test]).min()
assert to_test >= 2.
print(f"2. THE SPLIT   {DATA_SET}, fold {K}: {sum(train):,} train and {sum(test):,} local test fields")
print(f"   smallest training-to-test distance: {to_test:.3f} km")
for j in sorted(set(part.fold[train])):
    inner_test = train & part.fold.eq(j)
    inner_train = train & part.fold.ne(j)
    apart = km_to_nearest(part[inner_train], part[inner_test]).min()
    assert apart >= 2.
    print(f"   inner fold {j}: {sum(inner_train):,} training and {sum(inner_test):,} validation fields, {apart:.3f} km apart")


def development_predictions(path, filters):
    keys = pd.read_parquet(path, columns=["field_season_id"], filters=filters)
    if set(keys.field_season_id) != set(part.field_season_id):
        raise ValueError(f"{path} covers a different development cohort")
    return pd.read_parquet(path, filters=filters)


# ---------------------------------------------------------------- 3. the stack
# inner.parquet: what each member predicted for each TRAIN field, from a fit that did not see it (the inner folds).
inner = development_predictions("results/14_ladder/inner.parquet", only)
inner = inner[inner.fold == K]
saved = development_predictions("results/14_ladder/predictions.parquet", only)          # the test fields, all folds
saved_k = saved[saved.fold == K]
weights = pd.read_csv("results/14_ladder/weights.csv")
weights = weights[(weights.data_set == DATA_SET) & (weights.fold == K) & (weights.step == "L4")]
members = list(weights.member)

print(f"\n3. THE STACK L4 of {DATA_SET}, test fold {K}")
print(f"   the fields in inner.parquet are the training fields of step 2: "
      f"{set(inner.field_season_id) == set(part.field_season_id[train])}")
print(f"   the fields in predictions.parquet are the test fields of step 2: "
      f"{set(saved_k.field_season_id) == set(part.field_season_id[test])}")

assert set(inner.field_season_id) == set(part.field_season_id[train])
assert set(saved_k.field_season_id) == set(part.field_season_id[test])
P_train = inner.pivot(index="field_season_id", columns="arm", values="p")[members]
y_train = inner.drop_duplicates("field_season_id").set_index("field_season_id").y.reindex(P_train.index)
A, b = P_train.to_numpy(), y_train.to_numpy()
by_hand, _ = nnls(A - A.mean(axis=0), b - b.mean())          # weights of 0 or more; only train fields enter
constant = b.mean() - A.mean(axis=0) @ by_hand

P_test = saved_k[saved_k.arm.isin(members)].pivot(index="field_season_id", columns="arm", values="p")[members]
stack_by_hand = constant + P_test.to_numpy() @ by_hand
stack_saved = saved_k[saved_k.arm == "L4"].set_index("field_season_id").p.reindex(P_test.index).to_numpy()
np.testing.assert_allclose(by_hand, weights.weight, atol=1e-8)
np.testing.assert_allclose(stack_by_hand, stack_saved, atol=1e-8)
table = pd.DataFrame({"member": members, "weight by hand": by_hand.round(4), "saved weight": weights.weight.round(4).to_numpy()})
print(table[(table["weight by hand"] > 0) | (table["saved weight"] > 0)].to_string(index=False))
print(f"   members with weight 0: {int((by_hand == 0).sum())} of {len(members)}")
print(f"   largest difference of a weight: {np.abs(by_hand - weights.weight.to_numpy()).max():.1e}")
print(f"   largest difference of a test prediction (by hand - saved L4): {np.abs(stack_by_hand - stack_saved).max():.1e}")

# ---------------------------------------------------------------- 4. the scores
metrics = pd.read_csv("results/14_ladder/metrics.csv")
print(f"\n4. THE SCORES of {DATA_SET}, the test fields of the four folds together")
for step in ["L0", "L1", "L2", "L3", "L4"]:
    rows = saved[saved.arm == step]
    r2 = 1 - ((rows.y - rows.p) ** 2).sum() / ((rows.y - rows.y.mean()) ** 2).sum()
    stored = metrics[(metrics.data_set == DATA_SET) & (metrics.arm == step)].r2.iloc[0]
    np.testing.assert_allclose(r2, stored, atol=1e-10)
    print(f"   R2 of {step}: by hand {r2:.4f}, saved {stored:.4f}")

# RQ3: a head trained in the other countries. Score = one rank correlation over the fields of village-seasons
# ("cells") with 3 or more fields, after the mean of the cell is taken out of the yield and out of the prediction.
heads = development_predictions("results/31_targets/predictions.parquet",
                        filters=[*only, ("run", "==", "new"), ("setting", "==", "country")])
ranks = pd.read_csv("results/31_targets/ranks.csv")
for arm in ["GL", "GLc"]:
    rows = heads[heads.arm == arm]
    rows = rows[rows.groupby("cell").y.transform("size") >= 3]
    y_inside = (rows.y - rows.groupby("cell").y.transform("mean")).round(9)
    p_inside = (rows.p - rows.groupby("cell").p.transform("mean")).round(9)
    rank = y_inside.rank().corr(p_inside.rank())
    stored = ranks[(ranks.setting == "country") & (ranks.data_set == DATA_SET) & (ranks.arm == arm)].rank_inside.iloc[0]
    np.testing.assert_allclose(rank, stored, atol=1e-10)
    print(f"   rank inside villages of {arm:3s} (trained abroad): by hand {rank:.4f}, saved {stored:.4f}")
