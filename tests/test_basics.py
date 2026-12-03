"""Five checks of the rules that protect the results. Run from the repository folder:

    python -m pytest tests -q          (about 1 minute)
"""
import numpy as np
import pandas as pd

from cropyield import data, features, ladder, scores, splits


def test_the_lock():
    """No locked field is in the table, and every field has a yield."""
    df = data.load_fields()
    assert set(df.fold) == {1, 2, 3, 4}                      # fold 0 is not there
    assert df.yield_t_ha.notna().all()
    locked = data.query("select count(*) as n from folds where locked or fold = 0").n[0]
    assert locked == 10_584 and len(df) == 25_648            # the counts of the paper


def test_no_training_field_within_2_km_of_a_test_field():
    df = data.load_fields()
    for data_set in data.SCORED:
        part = df[df.data_set == data_set].reset_index(drop=True)
        points = splits.xyz(part)
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(part, k)
            assert len(np.intersect1d(train, test)) == 0
            assert not splits.near(points[train], points[test], 2.0).any()
            for inner_train, inner_test in splits.inner_folds(part, train):
                assert np.isin(inner_train, train).all() and np.isin(inner_test, train).all()
                assert not splits.near(points[inner_train], points[inner_test], 2.0).any()


def test_the_split_of_r2_adds_up():
    rng = np.random.default_rng(0)
    y, p = rng.normal(2, 1, 500), rng.normal(2, 1, 500)
    cells = rng.integers(0, 60, 500).astype(str)
    part = scores.split_r2(y, p, cells)
    assert abs(scores.r2(y, p) - part["part_between"] - part["part_inside"]) < 1e-12
    assert abs(part["part_between"] - part["s"] * part["r2_between"]) < 1e-12


def test_a_test_yield_never_reaches_a_prediction():
    """The probe: change every yield outside the training rows. No prediction may move."""
    df = data.load_fields()
    df = df[df.data_set == "malawi_2023"].reset_index(drop=True)
    monthly = features.monthly_table(data.load_pictures())
    M = monthly.reindex(df.field_season_id).to_numpy()
    A1 = features.season_table(monthly).reindex(df.field_season_id).to_numpy()
    train, test = splits.village_split(df, 1)
    folds = [(1, train, test)]
    y = df.yield_t_ha.to_numpy()
    y_changed = y.copy()
    outside = np.setdiff1d(np.arange(len(df)), train)
    y_changed[outside] = 99.0
    inputs = dict(ridge_inputs={"A1": A1, "M": M}, tree_inputs={"G": M}, folds=folds)
    before = ladder.run_folds(df, y, **inputs)
    after = ladder.run_folds(df, y_changed, **inputs)
    assert np.array_equal(before.p.to_numpy(), after.p.to_numpy())


def test_shuffled_yields_give_no_skill():
    """Leak test of the main table: with the yields dealt at random, no score is far from 0."""
    flags = pd.read_csv("results/11_first_ladder/shuffle_flags.csv")
    assert not flags.flag.any()
