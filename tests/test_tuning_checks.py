"""Checks for the fold comparisons and fixed penalty grid in piece 34."""
import importlib.util

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from cropyield import models, splits


@pytest.fixture
def grid():
    spec = importlib.util.spec_from_file_location("grid", "scripts/3_rq3_travel/34_tuning_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fields(grid):
    # Each cell spans spatial folds, so reusing a parent mean changes fitting labels.
    df = pd.DataFrame([{"country_iso3": c, "data_set": c, "cell": c, "fold": k,
                        "latitude": float(i), "longitude": float(k)}
                       for i, c in enumerate([*grid.rq3.HELD, "UGA", "BDI"])
                       for k in range(1, 5) for _ in range(3)])
    for k in splits.OPEN_FOLDS:
        df[f"gap_{k}"] = False
    rng = np.random.default_rng(112)
    x = rng.normal(size=(len(df), 3))
    df["yield_t_ha"] = x @ [1., 2., -0.4] + rng.normal(size=len(x))
    return df, x


def test_every_fixed_rate_matches_a_direct_fit_with_relearned_weights(grid, fields):
    df, x = fields
    train, test = splits.country_split(df, "KEN")
    y = df.yield_t_ha.to_numpy()
    def label(ids):
        s = df.iloc[ids]
        return (s.yield_t_ha - s.groupby("cell").yield_t_ha.transform("mean")).round(9).to_numpy()

    penalties = [0.001, 1., 1e5]
    _, target = grid.rq3.make_targets(df, y, train)["c"]
    actual = dict(grid.fixed_grid(df, y, {"head": x}, train, test, "c", target, penalties))
    assert len(actual) == 6
    for name, field in [("spatial", "fold"), ("country", "country_iso3")]:
        group = df[field].to_numpy()[train]
        for j, penalty in enumerate(penalties):
            def predict(ids, held):
                a, b = models.prepare(x[ids], x[held])
                return Ridge(alpha=penalty, solver="svd").fit(a, label(ids)).predict(b)

            inside = np.empty(len(train))
            for k in np.unique(group):
                mask = group == k
                inside[mask] = predict(train[~mask], train[mask])
            # For one head, NNLS with an intercept is the slope truncated at zero.
            slope = max(np.polyfit(inside, label(train), deg=1)[0], 0.)
            expected = label(train).mean() + slope * (predict(train, test) - inside.mean())
            np.testing.assert_allclose(actual[f"{name}_{j}"], expected, rtol=1e-10, atol=1e-12)


def test_validate_weight_folds_cover_all_seven_but_penalties_stay_spatial(grid, fields, monkeypatch):
    df, x = fields
    fit, test = splits.country_split(df, "KEN")
    y = df.yield_t_ha.to_numpy()
    held = []
    ridge = models.ridge

    def inspect(x, labels, rows, valid, folds, **kwargs):
        assert set(rows) <= set(fit)
        assert all(set(t) <= set(rows) and set(v) <= set(rows) for t, v in folds)
        for t, v in folds:
            assert set(df.fold.iloc[t]).isdisjoint(df.fold.iloc[v])
        countries = df.country_iso3.iloc[valid].unique()
        assert len(countries) == 1 and countries[0] not in set(df.country_iso3.iloc[rows])
        held.append(countries[0])
        return ridge(x, labels, rows, valid, folds, **kwargs)

    monkeypatch.setattr(models, "ridge", inspect)
    def predict(y):
        rows, target = grid.rq3.make_targets(df, y, fit)["c"]
        return grid.alternative(df, y, {"x": x}, rows, test, "c", target, "country_weights")

    a = predict(y)
    assert sorted(held) == sorted(df.country_iso3.unique())   # outer + seven sources
    perturbed = y.copy()
    perturbed[test] = 10000.
    np.testing.assert_array_equal(a, predict(perturbed))


def test_two_implementations_of_felixs_rule_agree(grid, fields, monkeypatch):
    df, x = fields
    rq3 = grid.rq3
    X, xc = {"A": x}, {"A": rq3.centre_in_cells(x, df.cell.to_numpy())}
    y = df.yield_t_ha.to_numpy()
    train, test = splits.country_split(df, "KEN")
    monkeypatch.setattr(rq3, "PICTURES", ["A"])
    main, _ = rq3.fit_all(df, y, X, xc, {}, train, test, rq3.country_penalty_folds)
    for kind in ["", "c"]:
        rows, target = rq3.make_targets(df, y, train)[kind]
        p = grid.alternative(df, y, xc if kind else X, rows, test, kind, target, "felix")
        np.testing.assert_array_equal(p, main["S" + kind])


def test_strict_field_pairing(grid):
    fields = pd.DataFrame(index=[1, 2])
    shuffled = pd.DataFrame({"pred": [3., 1.]}, index=[2, 1])
    np.testing.assert_array_equal(grid.add_predictions(fields, shuffled).pred, [1., 3.])
    for index in ([1], [1, 3], [1, 1]):
        with pytest.raises(ValueError):
            grid.add_predictions(fields, pd.DataFrame({"pred": 1}, index=index))
    with pytest.raises(ValueError):
        grid.add_predictions(fields, shuffled * np.nan)
