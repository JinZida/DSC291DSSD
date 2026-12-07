"""Train/test splits. Each split gives two arrays of row numbers: `train` and `test`.

Zida's frozen assignment keeps all field-seasons joined by a 2 km chain in one
fold across years and surveys. Fold 0 is sealed. Folds 1–4 rotate for local
evaluation and inner validation. Cross-country transfer holds out the target
country on that same development cohort.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

GAP_KM = 2.0
EARTH_RADIUS_KM = 6371.0088
OPEN_FOLDS = [1, 2, 3, 4]


def rows(mask):
    """The row numbers where a True/False column is True."""
    return np.flatnonzero(np.asarray(mask, dtype=bool))


# ---------------------------------------------------------------- the main split

def village_split(df, k):
    """Hold out one complete development fold; component membership provides the 2 km gap."""
    labels = df.fold.to_numpy()
    if k not in OPEN_FOLDS or not np.isin(labels, OPEN_FOLDS).all():
        raise ValueError("Spatial fits may only use development folds 1–4")
    return rows(labels != k), rows(labels == k)


def inner_folds(df, train): # We do not use any function from sklearn like RIDGECV() because we need an adjusted version
    """Rotate Zida's fold IDs present in these training rows for penalties, epochs and stack weights."""
    train = np.asarray(train)
    if train.ndim != 1 or train.dtype.kind not in "iu" or np.any(train < 0) or np.any(train >= len(df)):
        raise ValueError("Expected valid development row positions")
    labels = df.fold.to_numpy()[train]
    present = np.unique(labels)
    if len(present) < 2 or not np.isin(present, OPEN_FOLDS).all():
        raise ValueError("Inner validation requires at least two development folds from 1–4")
    return [(train[labels != k], train[labels == k]) for k in present]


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

def country_split(df, country):
    """Leave one country out: test = its fields, train = the fields of all other countries."""
    if not df.fold.isin(OPEN_FOLDS).all():
        raise ValueError("Country transfer may only use development folds 1–4")
    here = (df.country_iso3 == country).to_numpy()
    return rows(~here), rows(here)
