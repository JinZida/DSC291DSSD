"""06  The folds: which fields train and which fields test in each split, and how far apart they are.

Each model of the paper is scored on fields that it did not see. So we measure the km to its training fields.
This piece fits no model and uses no yield. It works on the open fields (folds 1 to 4).

The four splits (see src/cropyield/splits.py):
    village   test = the fields of one frozen village fold k (1-4); train = the other folds minus the 2 km gap
    region    test = the fields of one region fold r (0-4); train = the other fields, minus each field
              within 2 km of a test field of the same country
    random    test = a random fifth of each data set; no gap (a diagnostic: too easy on purpose)
    country   test = all fields of one country; train = the fields of all other countries

Here the region split runs on all open fields together. So a test field of another data set in the
same country also makes a 2 km gap. Old piece 05 (in old/) fitted the region split per data set, so its training rows
can differ. The km table comes from here, as in the old code (do not change it to one data set at a
time: that changes the km numbers of the paper).

Steps:
    1. for each split and fold: the role of each open field (test, train, or out = in the gap)
    2. for each test field: the km to the nearest training field -> the median km per data set and split
    3. the inner folds inside each training set (they choose the Ridge penalty and the stack weights):
       an inner test field must never have an inner training field within 2 km
    4. "places" = chains of fields with gaps up to 2 km, over all years: why a place cannot be a fold

Writes results/06_folds/: folds.parquet (step 1), split_audit.csv (step 2; old piece 05 read its
median_km_to_train), inner_audit.csv (step 3), places.csv (step 4)
Run from the repository folder (C:/Dev/DSC291DSSD), with PYTHONPATH=src (or: python run_all.py 06):
    python scripts/0_data/06_folds.py      (about 15 seconds)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cropyield import data, splits

OUT = Path("results/06_folds")


def all_splits(df):
    """Every fold of the four splits, as (split, fold, train rows, test rows)."""
    folds = []
    for k in splits.OPEN_FOLDS:
        train, test = splits.village_split(df, k)
        folds.append(("village", k, train, test))
    for r in range(5):
        train, test = splits.region_split(df, r)          # on all open fields together (see the top)
        folds.append(("region", r, train, test))
    for j in range(5):
        train, test = splits.random_split(df, j)
        folds.append(("random", j, train, test))
    for country in sorted(df.country_iso3.unique()):
        train, test = splits.country_split(df, country)
        folds.append(("country", country, train, test))
    return folds


# ---------------------------------------------------------------- step 1: the role of each field

def roles(df, folds):
    """One row per open field and fold: its role is test, train or out (out = in the 2 km gap)."""
    tables = []
    for split, fold, train, test in folds:
        role = np.full(len(df), "out", dtype=object)
        role[train] = "train"
        role[test] = "test"
        tables.append(pd.DataFrame({"field_season_id": df.field_season_id, "data_set": df.data_set,
                                    "split_type": split, "split_fold": str(fold), "role": role}))
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- step 2: km from test to train

def km_to_nearest(points, others):
    """Great-circle km from each point to the nearest of the `others`. No others: infinite."""
    if len(others) == 0:
        return np.full(len(points), np.inf)
    return splits.nearest_km(points, others)


def km_same_group(df, points, train, test, column):
    """For each test row: km to the nearest training row with the same value in `column`."""
    key = df[column].to_numpy()
    km = np.full(len(test), np.inf)
    for name in np.unique(key[test]):
        here_test = test[key[test] == name]
        here_train = train[key[train] == name]
        km[key[test] == name] = km_to_nearest(points[here_test], points[here_train])
    return km


def distances(df, folds):
    """One row per fold and test field: km to the nearest training field of the same country,
    of the same data set and of any data set, and how many training fields its data set has."""
    points = splits.xyz(df)
    tables = []
    for split, fold, train, test in folds:
        train_per_data_set = df.data_set.iloc[train].value_counts()
        tables.append(pd.DataFrame({
            "data_set": df.data_set.to_numpy()[test], "split_type": split, "split_fold": str(fold),
            "km_same_country": km_same_group(df, points, train, test, "country_iso3"),
            "km_same_data_set": km_same_group(df, points, train, test, "data_set"),
            "km_any": km_to_nearest(points[test], points[train]),
            "train_rows_same_data_set": df.data_set.iloc[test].map(train_per_data_set).fillna(0).to_numpy()}))
    return pd.concat(tables, ignore_index=True)


def split_audit(km_table):
    """One line per data set and split: how far are the test fields from the training fields?"""
    lines = []
    for (split, data_set), part in km_table.groupby(["split_type", "data_set"], sort=False):
        # Three distances. The 2 km rule holds per country: so min_km_to_train and share_within_2km use the
        # same country. The km of the paper is to the training fields of the same data set. In the
        # country split no field of its own data set trains: there it is the km to any training field.
        km = part.km_any if split == "country" else part.km_same_data_set
        km = km[np.isfinite(km)]
        # train_rows_mean: the training fields of this data set, one number per fold, then the mean over the folds
        lines.append({"data_set": data_set, "split": split, "test_rows": len(part),
                      "test_folds_with_rows": part.split_fold.nunique(),
                      "train_rows_mean": part.groupby("split_fold").train_rows_same_data_set.first().mean(),
                      "min_km_to_train": part.km_same_country.min(),
                      "share_within_2km": (part.km_same_country < splits.GAP_KM).mean(),
                      "median_km_to_train": np.median(km) if len(km) else np.nan})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- step 3: the inner folds

def share_within_2km(points, country, inner):
    """The share of inner test rows that have an inner training row of the same country within 2 km."""
    close, total = 0, 0
    for inner_train, inner_test in inner:
        for name in np.unique(country[inner_test]):
            here_test = inner_test[country[inner_test] == name]
            here_train = inner_train[country[inner_train] == name]
            close += splits.near(points[here_test], points[here_train], splits.GAP_KM).sum()
        total += len(inner_test)
    return close / total


def inner_audit(df, folds):
    """One line per split, fold and data set (country split: all training rows together).
    The column names keep the prefix new_ of the old file (new = the frozen folds with their gaps)."""
    points, country, data_set = splits.xyz(df), df.country_iso3.to_numpy(), df.data_set.to_numpy()
    lines = []
    for split, fold, train, test in folds:
        if split == "country":
            groups = {"all countries but one": train}
        else:
            groups = {name: train[data_set[train] == name] for name in data.SCORED}
        for group, rows in groups.items():
            if len(rows) == 0:
                continue                                   # this data set has no field in the other folds
            inner = splits.inner_folds(df, rows)
            lines.append({"split": split, "split_fold": str(fold), "data_set": group, "train_rows": len(rows),
                          "new_inner_folds": len(inner),
                          "new_share_within_2km": share_within_2km(points, country, inner),
                          "new_inner_fit_share": np.mean([len(fit) for fit, _ in inner]) / len(rows),
                          "largest_inner_fold_share": max(len(held) for _, held in inner) / len(rows)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- step 4: places

def positions_of_kept_fields():
    """Every kept field-season, the locked ones too: data set, village, fold, lock and position. No yield."""
    df = data.query("""
        select f.field_season_id, f.data_set, f.country_iso3, f.village, f.fold, f.locked, l.latitude, l.longitude
        from folds f join labels l using (field_season_id)
        order by f.field_season_id
    """)
    df["open"] = ~df.locked & df.fold.isin(splits.OPEN_FOLDS)
    return df


def chains(points):
    """A label for each point: two points within 2 km always get the same label (a chain)."""
    pairs = cKDTree(points).query_pairs(r=splits.chord(splits.GAP_KM), output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points), len(points)))
    return connected_components(graph, directed=False)[1]


def places(kept):
    """A place = a chain in one country, over all years and data sets (locked fields count with their
    position only). One line per data set: how big are its places?"""
    place = np.empty(len(kept), dtype=object)
    for country, rows in kept.groupby("country_iso3").indices.items():
        place[rows] = [f"{country}_p{label}" for label in chains(splits.xyz(kept.iloc[rows]))]
    lines = []
    for data_set, part in kept.assign(place=place)[kept.open].groupby("data_set", sort=False):
        size = part.groupby("place").size()
        lines.append({"data_set": data_set, "open_rows": len(part), "villages": part.village.nunique(),
                      "places_over_all_years": len(size), "largest_place_share": size.max() / len(part),
                      "top_five_places_share": size.nlargest(5).sum() / len(part)})
    return pd.DataFrame(lines)


if __name__ == "__main__":
    df = data.load_fields()                    # the open fields, in the order of the field id
    folds = all_splits(df)

    OUT.mkdir(parents=True, exist_ok=True)
    roles(df, folds).to_parquet(OUT / "folds.parquet", index=False)
    audit = split_audit(distances(df, folds))
    audit.to_csv(OUT / "split_audit.csv", index=False)
    inner = inner_audit(df, folds)
    inner.to_csv(OUT / "inner_audit.csv", index=False)
    chain_table = places(positions_of_kept_fields())
    chain_table.to_csv(OUT / "places.csv", index=False)

    print("median km from a test field to the nearest training field:")
    print(audit.pivot(index="data_set", columns="split", values="median_km_to_train").round(2))
    print("largest share of inner test fields with an inner training field within 2 km:",
          inner.new_share_within_2km.max())
    print(chain_table.round(3).to_string(index=False))
