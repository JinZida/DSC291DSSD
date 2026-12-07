"""The models. Each one is fitted on the training rows only and predicts the test rows.

Place models (they see no picture, only where and when a field is):
    R0    the mean yield of the training fields
    R1    the mean yield of the 10 nearest training fields
    D     the mean yield of the training fields of the same district
    RG    the mean yield of the training fields of the same region
    SY    the mean yield of the training fields of the same season
    R1S   the mean yield of the 10 nearest training fields of the same season

Picture models:
    A1    Ridge on 10 season numbers (peak and mean of 5 vegetation indices)
    M     Ridge on the monthly bands and indices
    G     boosted trees on the monthly bands and indices

Stack: a weighted sum of models (weights 0 or more), learned on predictions for training
fields that each model did not see.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import BallTree, KNeighborsRegressor

SEED = 20261029
NEIGHBOURS = 10
ALPHAS = np.logspace(-3, 5, 17)      # the Ridge penalties we try: 0.001 ... 100,000
TREE_SETTINGS = dict(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=20,
                     l2_regularization=1.0, early_stopping=False, random_state=SEED)


# ---------------------------------------------------------------- place models

def train_mean(y_train, n_test):
    return np.full(n_test, np.mean(y_train))


def nearest_mean(latlon_train, y_train, latlon_test, k=NEIGHBOURS):
    """The mean yield of the k nearest training fields (great-circle distance)."""
    knn = KNeighborsRegressor(n_neighbors=min(k, len(y_train)), metric="haversine", algorithm="ball_tree")
    return knn.fit(np.radians(latlon_train), y_train).predict(np.radians(latlon_test))


def group_mean(group_train, y_train, group_test):
    """The mean training yield of the group of each test row (a district, a region or a season).
    A group with no training field gets the mean of all training fields."""
    means = pd.Series(y_train).groupby(pd.Series(group_train, dtype=object).to_numpy()).mean()
    return pd.Series(group_test, dtype=object).map(means).fillna(np.mean(y_train)).to_numpy(dtype=float)


def nearest_mean_same_group(latlon_train, y_train, group_train, latlon_test, group_test, k=NEIGHBOURS):
    """The mean yield of the k nearest training fields of the same group (the same season)."""
    out = np.full(len(group_test), np.mean(y_train))
    for group in pd.unique(pd.Series(group_test, dtype=object)):
        have, want = group_train == group, group_test == group
        if have.any():
            tree = BallTree(np.radians(latlon_train[have]), metric="haversine")
            near = tree.query(np.radians(latlon_test[want]), k=min(k, int(have.sum())), return_distance=False)
            out[want] = y_train[have][near].mean(axis=1)
    return out


def place_models(df, y, train, test):
    """All six place models. `df` has latitude, longitude, district, region, season_year, season."""
    latlon = df[["latitude", "longitude"]].to_numpy(dtype=float)
    season = (df.season_year.astype(str) + "|" + df.season.astype(str)).to_numpy(dtype=object)
    region = df.region.to_numpy(dtype=object)
    district = df.district.to_numpy(dtype=object)
    preds = {"R0": train_mean(y[train], len(test)),
             "R1": nearest_mean(latlon[train], y[train], latlon[test])}
    if not pd.isna(district[train]).all():          # some data sets have no district
        preds["D"] = group_mean(district[train], y[train], district[test])
    preds["RG"] = group_mean(region[train], y[train], region[test])
    preds["SY"] = group_mean(season[train], y[train], season[test])
    preds["R1S"] = nearest_mean_same_group(latlon[train], y[train], season[train], latlon[test], season[test])
    return preds


# ---------------------------------------------------------------- Ridge

def prepare(X_train, X_test):
    """Fill, clip and scale both tables. Every number comes from the training rows only.
    1. an empty value gets the training median of its column (a column empty in all training rows is dropped);
    2. each column is clipped to its training 1st to 99th percentile;
    3. each column is scaled to training mean 0 and spread 1."""
    with warnings.catch_warnings():                 # a column empty in all training rows warns: it is dropped
        warnings.simplefilter("ignore", RuntimeWarning)
        median = np.nanmedian(np.where(np.isfinite(X_train), X_train, np.nan), axis=0)
    keep = ~np.isnan(median)
    X_train, X_test, median = X_train[:, keep], X_test[:, keep], median[keep]
    X_train = np.where(np.isfinite(X_train), X_train, median)
    X_test = np.where(np.isfinite(X_test), X_test, median)
    low, high = np.quantile(X_train, [0.01, 0.99], axis=0)
    X_train, X_test = np.clip(X_train, low, high), np.clip(X_test, low, high)
    mean, sd = X_train.mean(axis=0), X_train.std(axis=0)
    sd[sd == 0] = 1.0
    return (X_train - mean) / sd, (X_test - mean) / sd


def ridge_predict(X_train, y_train, X_test, alphas):
    """Ridge predictions for X_test, one row per penalty alpha.

    Ridge has a closed form. With the SVD  X_train = U diag(d) V^T :
        coefficients(alpha) = V diag(d / (d^2 + alpha)) U^T (y_train - mean(y_train))
    """
    X_train, X_test = prepare(X_train, X_test)
    y_mean = y_train.mean()
    U, d, Vt = np.linalg.svd(X_train, full_matrices=False)
    Uty = U.T @ (y_train - y_mean)
    return np.stack([X_test @ (Vt.T @ (d / (d ** 2 + alpha) * Uty)) + y_mean for alpha in alphas])


def ridge(X, y, train, test, inner_folds, alphas=ALPHAS, return_alpha=False, target_rule=None):
    """Choose the penalty on the inner folds of the training rows, then fit on all training rows.
    `inner_folds` = list of (inner_train, inner_test) row numbers, all inside `train`.
    For a transformed yield, target_rule(rows) builds the labels of a fitting set.
    target_rule(validation_rows, fitting_rows) defines the response used only for scoring."""
    if target_rule is None:
        def target_rule(rows, reference=None):
            return y[rows]
    error = np.zeros(len(alphas))
    for inner_train, inner_test in inner_folds:
        p = ridge_predict(X[inner_train], target_rule(inner_train), X[inner_test], alphas)
        error += ((p - target_rule(inner_test, inner_train)) ** 2).mean(axis=1)
    best = alphas[np.argmin(error)]
    p = ridge_predict(X[train], target_rule(train), X[test], [best])[0]
    return (p, float(best)) if return_alpha else p      # return_alpha: also give the chosen penalty


# ---------------------------------------------------------------- boosted trees

def trees(X_train, y_train, X_test):
    """Boosted trees. Empty values stay empty (the trees handle them). Constant columns are dropped.
    No early stop: it would hold back a random tenth of the rows, and those have neighbours."""
    keep = np.array([len(np.unique(column[~np.isnan(column)])) > 1 for column in X_train.T])
    model = HistGradientBoostingRegressor(**TREE_SETTINGS)
    return model.fit(X_train[:, keep], y_train).predict(X_test[:, keep])


# ---------------------------------------------------------------- stack

def stack(P_inner, y_train, P_test):
    """Weighted sum of models: weights 0 or more, plus a constant.
    P_inner = one column per model: its predictions of the training rows from fits that did not see them.
    P_test  = the same models' predictions of the test rows."""
    centre_p, centre_y = P_inner.mean(axis=0), y_train.mean()
    weights, _ = nnls(P_inner - centre_p, y_train - centre_y) # learns given the minimum distance to the target prediction.
    constant = centre_y - centre_p @ weights
    return constant + P_test @ weights, weights
