"""Train/test splits. Each split gives two arrays of row numbers: `train` and `test`.

The main split, the VILLAGE SPLIT: the villages of each data set were dealt once into 5 folds
(column `fold`, frozen in the data file; we never deal them again). Fold 0 is locked for the
final test and is not in our table. Folds 1, 2, 3, 4 take turns as the test fold.

THE 2 KM GAP: a training field within 2 km of a test field could copy its neighbour's yield.
So it leaves the training rows. The frozen columns gap_1 ... gap_4 say which fields are
within 2 km of a field of fold 1 ... 4.
"""
import zlib

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SEED = 20261029
GAP_KM = 2.0
EARTH_RADIUS_KM = 6371.0088
OPEN_FOLDS = [1, 2, 3, 4]


def rows(mask):
    """The row numbers where a True/False column is True."""
    return np.flatnonzero(np.asarray(mask, dtype=bool))


# ---------------------------------------------------------------- the main split

def village_split(df, k):
    """Test = the fields of fold k. Train = the fields of the other folds, minus the 2 km gap of fold k."""
    test = df.fold == k
    train = (df.fold != k) & ~df[f"gap_{k}"]
    return rows(train), rows(test)


def inner_folds(df, train): # We do not use any function from sklearn like RIDGECV() because we need an adjusted version
    """Folds inside the training rows: to choose a Ridge penalty, or the weights of a stack. #

    The same rule one level down: for each fold j among the training rows, the inner test rows
    are the training rows of fold j, and the inner training rows are the other training rows
    minus the 2 km gap of fold j. Gives a list of (inner_train, inner_test) row numbers.
    """
    fold = df.fold.to_numpy()[train]
    folds = []
    for j in OPEN_FOLDS:
        is_test = fold == j
        if is_test.any():
            gap = df[f"gap_{j}"].to_numpy()[train]
            folds.append((train[~is_test & ~gap], train[is_test]))
    return folds


def country_inner_folds(df, train, countries=None, gap_km=GAP_KM):
    """Inner folds for a leave-one-country-out fit: each training country is held out once.

    The same idea as the outer test, one level down: the penalty is chosen for a country the
    head has not seen. A training field within 2 km of the held-out country (across a border)
    leaves the inner training rows. `countries` = the countries that may be held out
    (default: every country in `train`)."""
    country = df.country_iso3.to_numpy()[train]
    held = set(country) if countries is None else set(countries) & set(country)
    points = xyz(df)
    folds = []
    for name in sorted(held):
        inner_test, inner_train = train[country == name], train[country != name]
        if gap_km:
            inner_train = inner_train[~near(points[inner_train], points[inner_test], gap_km)]
        folds.append((inner_train, inner_test))
    return folds


# ---------------------------------------------------------------- distances

def xyz(df):
    """Each field as a point (x, y, z) in km on the sphere of the earth."""
    lat, lon = np.radians(df.latitude.to_numpy(dtype=float)), np.radians(df.longitude.to_numpy(dtype=float))
    return EARTH_RADIUS_KM * np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]


def chord(km):
    """The straight line through the earth between two points that are `km` apart on its surface."""
    return 2 * EARTH_RADIUS_KM * np.sin(km / (2 * EARTH_RADIUS_KM))


def spatial_components(points):
    """A label for each point: two points within 2 km always get the same label (a chain).

    Connected components of all great-circle links of at most GAP_KM.
    """
    pairs = cKDTree(points).query_pairs(chord(GAP_KM), output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), dtype=bool), pairs.T),
                       shape=(len(points), len(points)))
    return connected_components(graph, directed=False)[1]


def near(points, others, km):
    """For each point: is one of the `others` within `km`?"""
    if len(points) == 0 or len(others) == 0:
        return np.zeros(len(points), dtype=bool)
    distance, _ = cKDTree(others).query(points, distance_upper_bound=chord(km))
    return np.isfinite(distance)


def nearest_km(points, others):
    """Great-circle km from each point to the nearest of the `others` (infinite when there are none)."""
    if len(others) == 0:
        return np.full(len(points), np.inf)
    distance, _ = cKDTree(others).query(points)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.minimum(distance / (2 * EARTH_RADIUS_KM), 1.0))


# ---------------------------------------------------------------- other splits

def random_split(df, j, seed=SEED):
    """A plain random split into 5 folds, with no gap. A diagnostic: too easy on purpose.
    The deal is made per data set, in the order of the field id."""
    fold = np.full(len(df), -1)
    for name, index in df.groupby("data_set", sort=True).indices.items():
        order = index[np.argsort(df.field_season_id.to_numpy()[index], kind="stable")]
        rng = np.random.default_rng([seed, zlib.crc32(str(name).encode())])
        fold[order] = rng.permutation(len(order)) % 5
    return rows((fold >= 0) & (fold != j)), rows(fold == j)


def region_split(df, r, gap_km=GAP_KM):
    """Whole regions are held out (frozen column `region_fold`, values 0-4). A training field
    within 2 km of a test field of the same country leaves the training rows."""
    test = (df.region_fold == r).to_numpy()
    train = ~test
    points, country = xyz(df), df.country_iso3.to_numpy()
    for name in set(country[test]):
        here = country == name
        candidates = rows(here & train)
        train[candidates[near(points[candidates], points[here & test], gap_km)]] = False
    return rows(train), rows(test)


def country_split(df, country):
    """Leave one country out: test = its fields, train = the fields of all other countries."""
    here = (df.country_iso3 == country).to_numpy()
    return rows(~here), rows(here)
