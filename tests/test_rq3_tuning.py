"""Boundary checks for RQ3 label construction and nested spatial tuning."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from cropyield import ladder, models, splits


def module(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/3_rq3_travel/{name}.py")
    piece = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(piece)
    return piece


def test_validation_z_uses_source_fit_moments_or_its_own_held_survey():
    target = module("31_targets").target_values
    df = pd.DataFrame({"data_set": ["a"] * 3 + ["b"] * 2})
    y = np.array([1., 3., 7., 10., 30.])
    fit, val = np.arange(2), np.arange(2, 5)
    np.testing.assert_array_equal(target(df, y, "z", fit), [-1., 1.])
    # Validation field in a uses (7 - 2) / 1. Survey b has no fitting fields.
    np.testing.assert_array_equal(target(df, y, "z", val, fit), [5., -1., 1.])
    y[val] = 9.
    np.testing.assert_array_equal(target(df, y, "z", fit), [-1., 1.])
    np.testing.assert_array_equal(target(df, y, "z", val, fit), [7., 0., 0.])


@pytest.mark.parametrize("kind", ["c", "z"])
def test_ridge_inner_fit_is_unchanged_when_only_validation_or_gap_yields_change(kind, monkeypatch):
    rq3 = module("31_targets")
    df = pd.DataFrame({"data_set": ["a"] * 7, "cell": ["v1"] * 3 + ["v2"] * 3 + ["out"]})
    y = np.array([1., 3., 10., 20., 30., 40., 50.])
    X = np.arange(7.)[:, None]
    train, test = np.arange(6), np.array([6])
    fit, valid = np.array([0, 1]), np.array([3, 4, 5])  # field 2 lost to the gap
    calls = []
    original = models.ridge_predict

    def inspect(x, labels, v, alphas):
        if len(alphas) > 1:
            calls.append(labels.copy())
        return original(x, labels, v, alphas)

    monkeypatch.setattr(models, "ridge_predict", inspect)
    for delta in [0, 100]:
        y[2:] += delta
        rows, outer = rq3.make_targets(df, y, train)[kind]
        models.ridge(X, outer, rows, test, [(fit, valid)],
                     target_rule=lambda r, ref=None: rq3.target_values(df, y, kind, r, ref))
    # Two fields survive in an outer-eligible cell. Only their yields define its fitting target.
    np.testing.assert_array_equal(calls, [[-1., 1.], [-1., 1.]])


def test_candidate_loss_uses_the_validation_cell_mean(monkeypatch):
    rq3 = module("31_targets")
    df = pd.DataFrame({"data_set": ["a"] * 7, "cell": ["v"] * 6 + ["out"]})
    y = np.array([0., 0., 0., 10., 10., 10., 100.])
    rows, outer = rq3.make_targets(df, y, np.arange(6))["c"]

    # The two candidates predict 0 and 5. Validation yields are 0 after centring in
    # the validation batch, and 5 about the mean of the outer training cell.
    def paths(x, labels, v, alphas):
        return np.stack([np.full(len(v), a) for a in alphas])

    monkeypatch.setattr(models, "ridge_predict", paths)
    args = np.arange(7.)[:, None], outer, rows, np.array([6]), [(np.arange(3), np.arange(3, 6))]
    _, chosen = models.ridge(*args, alphas=[0., 5.], return_alpha=True,
                             target_rule=lambda r, ref=None: rq3.target_values(df, y, "c", r, ref))
    assert chosen == 0.
    _, previous = models.ridge(*args, alphas=[0., 5.], return_alpha=True)
    assert previous == 5.


def test_non_ridge_models_receive_the_same_fitting_target(monkeypatch):
    rq3 = module("31_targets")
    df = pd.DataFrame({"cell": ["v"] * 3})
    y = np.array([1, 4, 50])
    train, test = np.array([0, 1]), np.array([2])
    seen = []
    def place(df, labels, rows, held):
        seen.append(labels[rows])
        return {}
    def tree(x, labels, v):
        seen.append(labels)
        return np.zeros(len(v))
    monkeypatch.setattr(models, "place_models", place)
    monkeypatch.setattr(models, "trees", tree)
    ladder.single_models(df, y, {}, {"tree": y[:, None]}, train, test, lambda *_: [],
                         target_rule=lambda r: rq3.target_values(df, y, "c", r))
    np.testing.assert_array_equal(seen, [[-1.5, 1.5], [-1.5, 1.5]])
    np.testing.assert_array_equal(y, [1, 4, 50])


def test_spatial_tuning_at_both_depths_uses_only_source_fields(monkeypatch):
    rq3 = module("31_targets")
    df = pd.DataFrame([
        {"country_iso3": c, "data_set": c, "cell": f"{c}_{k}", "fold": k,
         "latitude": 0., "longitude": n + k * .01}
        for n, c in enumerate(rq3.HELD + ["UGA", "BDI"]) for k in range(1, 5) for _ in range(3)
    ])
    rng = np.random.default_rng(23)
    y = rng.normal(size=len(df))
    X = {"A1": rng.normal(size=(len(df), 2))}
    monkeypatch.setattr(rq3, "PICTURES", ["A1"])
    train, test = splits.country_split(df, "KEN")
    original = models.ridge
    held = []

    def inspect(x, labels, a, b, inner, **kw):
        assert set(df.country_iso3.iloc[a]) == set(df.country_iso3) - {"KEN"}
        assert len(inner) == df.fold.iloc[a].nunique()
        for t, v in inner:
            assert set(t) <= set(a) and set(v) <= set(a)
            assert set(df.fold.iloc[t]).isdisjoint(df.fold.iloc[v])
            assert {"BDI", "UGA"} <= set(df.country_iso3.iloc[t])
        np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in inner])), np.sort(a))
        if not np.array_equal(b, test):
            assert set(df.fold.iloc[a]).isdisjoint(df.fold.iloc[b])
            held.extend(b)
        return original(x, labels, a, b, inner, **kw)

    monkeypatch.setattr(models, "ridge", inspect)
    def fit():
        log = []
        preds, weights = rq3.fit_all(df, y, X, X, {}, train, test, log=log)
        return np.column_stack(list(preds.values())), weights, log

    before = fit()
    np.testing.assert_array_equal(np.sort(held), np.repeat(train, 3))   # once for each recipe, including BDI/UGA
    y[test] = -10000.
    after = fit()
    np.testing.assert_array_equal(before[0], after[0])
    assert before[1:] == after[1:]


def test_one_sided_centred_response_is_rebuilt_after_an_inner_gap(monkeypatch):
    rq3 = module("33_why_centring")
    df = pd.DataFrame({"data_set": ["a"] * 7, "cell": ["v1"] * 3 + ["v2"] * 3 + ["out"]})
    y = np.array([1., 5., 999., 2., 3., 4., 5.])
    X = np.arange(7.)[:, None]
    original = models.ridge_predict
    calls = []
    def inspect(x, labels, v, alphas):
        if len(alphas) > 1:
            calls.append(labels.copy())
        return original(x, labels, v, alphas)
    monkeypatch.setattr(models, "ridge_predict", inspect)
    monkeypatch.setattr(splits, "inner_folds", lambda d, t: [(np.array([0, 1]), np.array([3, 4, 5]))])
    rq3.fit_arms(df, y, X, X, np.arange(6), np.array([6]))
    np.testing.assert_array_equal(calls, [[-2., 2.], [1., 5.]])


@pytest.mark.parametrize("rule", ["country", "typo"])
def test_retired_validation_override_cannot_silently_change_folds(monkeypatch, rule):
    monkeypatch.setenv("CROPYIELD_COUNTRY_INNER", rule)
    with pytest.raises(ValueError, match="CROPYIELD_COUNTRY_INNER"):
        module("31_targets")


def test_country_classifier_uses_the_same_development_folds_for_both_inputs(monkeypatch):
    why = module("33_why_centring")
    df = pd.DataFrame([(country, k) for country in ["A", "B"] for k in splits.OPEN_FOLDS for _ in range(2)],
                      columns=["country_iso3", "fold"])
    x = np.column_stack([np.arange(len(df)), (df.country_iso3 == "B").astype(float)])
    original = models.prepare
    tested = []

    def inspect(a, b):
        train, test = a[:, 0].astype(int), b[:, 0].astype(int)
        assert set(df.fold.iloc[train]).isdisjoint(df.fold.iloc[test])
        assert df.fold.iloc[test].nunique() == 1
        tested.extend(test)
        return original(a, b)

    monkeypatch.setattr(models, "prepare", inspect)
    result = why.place_classifier(x, x, df)
    np.testing.assert_array_equal(np.sort(tested), np.repeat(np.arange(len(df)), 2))
    assert len(result) == 2 and (result.chance == 0.5).all()


def test_equal_survey_average_retains_undefined_draws():
    scores = module("32_transfer_split").pooled([np.array([0.2, 0.4, 0.5]), np.array([np.nan, np.nan, 0.3])])
    assert np.isnan(scores["mean"])
    np.testing.assert_allclose([scores["low"], scores["high"]], 0.4)


def test_one_sided_comparison_rejects_mismatched_field_outcomes():
    why = module("33_why_centring")
    table = pd.DataFrame({"arm": why.ARMS, "field_season_id": 1, "setting": "country", "y": [1, 1, 1, 1, 2],
                          "p": 0., "village": "v", "cell": "c", "data_set": why.data.SCORED[0]})
    with pytest.raises(ValueError, match="Unmatched field outcomes"):
        why.rank_tables(table)
