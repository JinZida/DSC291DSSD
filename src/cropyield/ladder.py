"""The ladder: fit every model on one train/test split, then the stacks on top of them.

Pieces 11, 12, 13 and 14 use this loop. Only the inputs change.

    ridge_inputs   {name: X}   one Ridge model per input table (A1, M, foundation-model vectors, ...)
    tree_inputs    {name: X}   one boosted-trees model per input table (G on the monthly table, ...)

X has one row per row of df (the open fields of one data set, in the order of the field id).
"""
import numpy as np
import pandas as pd

from cropyield import models, splits

STACKS = {
    "S0": ["R1", "D"],                                       # place
    "S1": ["R1", "D", "A1", "M", "G"],                       # place + pictures
    "S0+": ["R1", "D", "RG", "SY", "R1S"],                   # place that knows the year
    "S1+": ["R1", "D", "RG", "SY", "R1S", "A1", "M", "G"],   # place that knows the year + pictures
}
OPTIONAL = {"D", "MK"}      # a stack is still made without these (some data sets do not have them)


def single_models(df, y, ridge_inputs, tree_inputs, train, test, inner_rule=splits.inner_folds,
                  *, target_rule=None, log=None, place=True):
    """Fit each single model on the rows `train`; predict the rows `test`."""
    inner = inner_rule(df, train)                               # to choose each Ridge penalty
    if target_rule is not None and (place or tree_inputs):
        y = np.array(y, dtype=float, copy=True)
        y[train] = target_rule(train)                            # same fitting target for every model
    preds = models.place_models(df, y, train, test) if place else {}   # R0, R1, D, RG, SY, R1S
    for name, X in ridge_inputs.items():
        preds[name], alpha = models.ridge(X, y, train, test, inner, return_alpha=True, target_rule=target_rule)
        if log is not None:
            log.append({"arm": name, "alpha": alpha})
    for name, X in tree_inputs.items():
        preds[name] = models.trees(X[train], y[train], X[test])
    return preds


def add_stacks(df, y, ridge_inputs, tree_inputs, train, preds, stacks, inner_rule=splits.inner_folds,
               *, penalty_rule=None, target_rule=None, place=True):
    """Add the stacks to `preds`. Each single model first predicts each train row from a fit
    that did not see it (the inner folds). The stack weights are learned on those predictions.
    penalty_rule, if supplied, changes only how the Ridge penalties of these fits are chosen."""
    inner_preds = {name: np.full(len(df), np.nan) for name in preds}
    for inner_train, inner_test in inner_rule(df, train):
        found = single_models(df, y, ridge_inputs, tree_inputs, inner_train, inner_test, penalty_rule or inner_rule,
                              target_rule=target_rule, place=place)
        for name, p in found.items():
            inner_preds[name][inner_test] = p
    weights = {}
    for stack, members in stacks.items():
        have = [m for m in members if m in preds and np.isfinite(inner_preds[m][train]).all()]
        if set(members) - set(have) - OPTIONAL:
            continue                                            # a needed model is missing: no stack
        P_inner = np.column_stack([inner_preds[m][train] for m in have])
        P_test = np.column_stack([preds[m] for m in have])
        preds[stack], w = models.stack(P_inner, y[train], P_test)
        weights[stack] = dict(zip(have, np.round(w, 3)))
    return preds, weights


def run_folds(df, y, ridge_inputs, tree_inputs, folds, stacks=STACKS, inner_rule=splits.inner_folds):
    """Predictions of every model and stack for the test rows of each fold.
    `folds` = a list of (fold name, train rows, test rows). Gives one table row per test field and model."""
    tables = []
    for k, train, test in folds:
        if len(train) == 0 or len(test) == 0:
            continue
        preds = single_models(df, y, ridge_inputs, tree_inputs, train, test, inner_rule)
        preds, weights = add_stacks(df, y, ridge_inputs, tree_inputs, train, preds, stacks, inner_rule)
        print(f"  {df.data_set.iloc[0]} fold {k}: {len(train):,} train, {len(test):,} test")
        for name, p in preds.items():
            tables.append(pd.DataFrame({
                "field_season_id": df.field_season_id.to_numpy()[test], "data_set": df.data_set.iloc[0],
                "fold": k, "arm": name, "y": y[test], "p": p,
                "village": df.village.to_numpy()[test], "cell": df.cell.to_numpy()[test]}))
    return pd.concat(tables, ignore_index=True)


def shuffled(y):
    """The leak test: the yields of one data set dealt at random to its fields."""
    return np.random.default_rng([models.SEED, 1]).permutation(y)
