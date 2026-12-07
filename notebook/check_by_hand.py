"""Check by hand: the rules that the results of the paper stand on, made again with plain numpy, pandas and scipy.

No function of this repository is used here. So when a number below is equal to the saved number, the code of the
paper did what its text says. Read the file from top to bottom: each step is a few lines.

    1. THE LOCK     no locked field has a yield in the data file that the experiments read
    2. THE SPLIT    test = the fields of one fold; no training field lies within 2 km of a test field
    3. THE STACK    the weights of the top stack (L4) come from predictions and yields of TRAIN fields only
    4. THE SCORES   R2 of each rung of the ladder, and the rank inside villages of the two heads of RQ3

Run from the repository folder:   python notebook/check_by_hand.py [data set] [fold]      (default: malawi_2023 1)
It prints counts, km, weights and scores. It prints no yield.
"""
import sys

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
con = duckdb.connect("data/team_data_open_v1.duckdb", read_only=True)
fields = con.execute("""
    select f.field_season_id, f.data_set, f.country_iso3, f.fold, f.locked, f.gap_1, f.gap_2, f.gap_3, f.gap_4,
           l.latitude, l.longitude, l.yield_t_ha is not null as has_yield
    from folds f join labels l using (field_season_id)
    order by f.field_season_id""").df()
con.close()
is_open = ~fields.locked & fields.fold.between(1, 4)
print("1. THE LOCK")
print(f"   fields in the file: {len(fields):,}; in fold 0: {int((fields.fold == 0).sum()):,}; "
      f"locked (fold 0 and each field within 2 km of it): {int(fields.locked.sum()):,}")
print(f"   locked fields with a yield in this file: {int((fields.locked & fields.has_yield).sum())}      (must be 0)")
print(f"   open fields (folds 1 to 4): {int(is_open.sum()):,}; without a yield: {int((is_open & ~fields.has_yield).sum())}")
nearest_lock = min(km_to_nearest(country[is_open[country.index]], country[country.fold == 0]).min()
                   for _, country in fields.groupby("country_iso3") if (country.fold == 0).any())
print(f"   km from an open field to the nearest field of fold 0 of its country, smallest: {nearest_lock:.3f}"
      f"      (above 2: {nearest_lock > 2})")

# ---------------------------------------------------------------- 2. the split
part = fields[is_open & (fields.data_set == DATA_SET)].reset_index(drop=True)
test = part.fold == K
in_gap = part[f"gap_{K}"].astype(bool)                       # not fold K, but within 2 km of a field of fold K
train = ~test & ~in_gap
# The 2 km rule counts every field of fold K in the country: other data sets and locked fields too.
fold_k = fields[(fields.country_iso3 == part.country_iso3.iloc[0]) & (fields.fold == K)]
print(f"\n2. THE SPLIT of {DATA_SET}, test fold {K}")
print(f"   test fields: {int(test.sum()):,}; training fields: {int(train.sum()):,}; "
      f"left out of training, too close to a field of fold {K}: {int((~test & in_gap).sum()):,}")
print(f"   no field is in both groups: {not (train & test).any()}")
to_test, to_fold = km_to_nearest(part[train], part[test]).min(), km_to_nearest(part[train], fold_k).min()
print(f"   km from a training field to the nearest test field, smallest: {to_test:.3f}      (above 2: {to_test > 2})")
print(f"   km from a training field to the nearest field of fold {K} in the country, smallest: {to_fold:.3f}"
      f"      (above 2: {to_fold > 2})")
if (~test & in_gap).any():
    left_out = km_to_nearest(part[~test & in_gap], fold_k).max()
    print(f"   km from a left-out field to the nearest field of fold {K} in the country, largest: {left_out:.3f}"
          f"      (below 2: {left_out < 2}; that is why it is left out)")
for j in sorted(set(part.fold[train])):                      # the folds inside the training fields
    inner_test = train & (part.fold == j)
    inner_train = train & (part.fold != j) & ~part[f"gap_{j}"].astype(bool)
    apart = km_to_nearest(part[inner_train], part[inner_test]).min()
    print(f"   inner fold {j}: {int(inner_train.sum()):,} fields fit, {int(inner_test.sum()):,} are predicted; "
          f"smallest km between them: {apart:.3f} (above 2: {apart > 2})")

# ---------------------------------------------------------------- 3. the stack
# inner.parquet: what each member predicted for each TRAIN field, from a fit that did not see it (the inner folds).
inner = pd.read_parquet("results/14_ladder/inner.parquet", filters=only)
inner = inner[inner.fold == K]
saved = pd.read_parquet("results/14_ladder/predictions.parquet", filters=only)          # the test fields, all folds
saved_k = saved[saved.fold == K]
weights = pd.read_csv("results/14_ladder/weights.csv")
weights = weights[(weights.data_set == DATA_SET) & (weights.fold == K) & (weights.step == "L4")]
members = list(weights.member)

print(f"\n3. THE STACK L4 of {DATA_SET}, test fold {K}")
print(f"   the fields in inner.parquet are the training fields of step 2: "
      f"{set(inner.field_season_id) == set(part.field_season_id[train])}")
print(f"   the fields in predictions.parquet are the test fields of step 2: "
      f"{set(saved_k.field_season_id) == set(part.field_season_id[test])}")

P_train = inner.pivot(index="field_season_id", columns="arm", values="p")[members]
y_train = inner.drop_duplicates("field_season_id").set_index("field_season_id").y.reindex(P_train.index)
A, b = P_train.to_numpy(), y_train.to_numpy()
by_hand, _ = nnls(A - A.mean(axis=0), b - b.mean())          # weights of 0 or more; only train fields enter
constant = b.mean() - A.mean(axis=0) @ by_hand

P_test = saved_k[saved_k.arm.isin(members)].pivot(index="field_season_id", columns="arm", values="p")[members]
stack_by_hand = constant + P_test.to_numpy() @ by_hand
stack_saved = saved_k[saved_k.arm == "L4"].set_index("field_season_id").p.reindex(P_test.index).to_numpy()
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
    print(f"   R2 of {step}: by hand {r2:.4f}, saved {stored:.4f}")

# RQ3: a head trained in the other countries. Score = one rank correlation over the fields of village-seasons
# ("cells") with 3 or more fields, after the mean of the cell is taken out of the yield and out of the prediction.
heads = pd.read_parquet("results/31_targets/predictions.parquet",
                        filters=[*only, ("run", "==", "new"), ("setting", "==", "country")])
ranks = pd.read_csv("results/31_targets/ranks.csv")
for arm in ["GL", "GLc"]:
    rows = heads[heads.arm == arm]
    rows = rows[rows.groupby("cell").y.transform("size") >= 3]
    y_inside = (rows.y - rows.groupby("cell").y.transform("mean")).round(9)
    p_inside = (rows.p - rows.groupby("cell").p.transform("mean")).round(9)
    rank = y_inside.rank().corr(p_inside.rank())
    stored = ranks[(ranks.setting == "country") & (ranks.data_set == DATA_SET) & (ranks.arm == arm)].rank_inside.iloc[0]
    print(f"   rank inside villages of {arm:3s} (trained abroad): by hand {rank:.4f}, saved {stored:.4f}")
