"""Checks for the label-timing comparison and fixed penalty grid in piece 34."""
import importlib.util
from functools import partial
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from cropyield import ladder, models, splits


@pytest.fixture
def grid():
    spec = importlib.util.spec_from_file_location("grid", "scripts/3_rq3_travel/34_tuning_checks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fields(grid):
    # Each village-season occupies a single development fold, as in the published assignment.
    df = pd.DataFrame([{"country_iso3": c, "data_set": c, "cell": f"{c}_{k}", "fold": k,
                        "latitude": float(i), "longitude": float(k)}
                       for i, c in enumerate([*grid.rq3.HELD, "UGA", "BDI"])
                       for k in range(1, 5) for _ in range(3)])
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
    assert len(actual) == len(penalties)
    group = df.fold.to_numpy()[train]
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
        np.testing.assert_allclose(actual[f"spatial_{j}"], expected, rtol=1e-10, atol=1e-12)


def test_frozen_target_uses_spatial_folds_at_both_depths_and_excludes_destination(grid, fields, monkeypatch):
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
        if not np.array_equal(valid, test):
            assert set(df.fold.iloc[valid]).isdisjoint(df.fold.iloc[rows])
            held.extend(valid)
        return ridge(x, labels, rows, valid, folds, **kwargs)

    monkeypatch.setattr(models, "ridge", inspect)
    def predict(y):
        rows, target = grid.rq3.make_targets(df, y, fit)["c"]
        return grid.frozen_target(df, {"x": x}, rows, test, target)

    a = predict(y)
    np.testing.assert_array_equal(np.sort(held), fit)
    perturbed = y.copy()
    perturbed[test] = 10000.
    np.testing.assert_array_equal(a, predict(perturbed))


def test_frozen_and_nested_centring_agree_for_intact_cells(grid, fields, monkeypatch):
    df, x = fields
    rq3 = grid.rq3
    X, xc = {"A": x}, {"A": rq3.centre_in_cells(x, df.cell.to_numpy())}
    y = df.yield_t_ha.to_numpy()
    train, test = splits.country_split(df, "KEN")
    monkeypatch.setattr(rq3, "PICTURES", ["A"])
    main, _ = rq3.fit_all(df, y, X, xc, {}, train, test)
    for kind in ["", "c"]:
        rows, target = rq3.make_targets(df, y, train)[kind]
        p = grid.frozen_target(df, xc if kind else X, rows, test, target)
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


def test_excluding_two_countries_keeps_their_labels_out_of_every_head_and_penalty(grid, fields, monkeypatch):
    df, x = fields
    countries = df.country_iso3.to_numpy()
    excluded = ("KEN", "MWI")
    allowed = set(np.flatnonzero(~np.isin(countries, excluded)))
    original = models.ridge

    def inspect(x, y, train, valid, folds, **kwargs):
        assert set(train) <= allowed and set(valid).isdisjoint(allowed)
        assert {tuple(df.fold.iloc[v].unique()) for _, v in folds} == {(1,), (2,), (3,), (4,)}
        for t, v in folds:
            assert set(t) | set(v) == set(train)
            assert set(df.fold.iloc[t]).isdisjoint(df.fold.iloc[v])
        return original(x, y, train, valid, folds, **kwargs)

    monkeypatch.setattr(models, "ridge", inspect)
    inputs = {"A": x}
    centred = {"A": grid.rq3.centre_in_cells(x, df.cell.to_numpy())}
    valid, before, audit = grid.predict_source_pair(df, inputs, centred, excluded)
    altered = df.copy()
    altered.loc[valid, "yield_t_ha"] = np.linspace(-1e6, 1e6, len(valid))
    _, after, altered_audit = grid.predict_source_pair(altered, inputs, centred, excluded)
    assert audit == altered_audit
    for arm in grid.ARMS:
        np.testing.assert_array_equal(before[arm], after[arm])
    altered.loc[valid[0], "fold"] = 0  # reject a sealed field even when it would only be predicted
    with pytest.raises(ValueError, match="development folds"):
        grid.predict_source_pair(altered, inputs, centred, excluded)


def test_shared_pair_fits_match_separate_nested_stacks_for_each_destination(grid, fields):
    df, x = fields
    df["field_season_id"] = [f"f{i}" for i in range(len(df))]
    df.loc[df.index[::12], "cell"] = df.field_season_id.iloc[::12]  # singleton cells enter tonnes only
    df["village"] = df.cell
    inputs = {"A": x[:, :2], "B": x[:, 2:]}
    centred = {k: grid.rq3.centre_in_cells(v, df.cell.to_numpy()) for k, v in inputs.items()}
    destinations = ["KEN", "MWI"]
    pairs = [p for p in combinations(sorted(df.country_iso3.unique()), 2) if set(p) & set(destinations)]
    predictions = {p: grid.predict_source_pair(df, inputs, centred, p) for p in pairs}
    outer_heads, expected = [], {}
    y = df.yield_t_ha.to_numpy()
    countries = df.country_iso3.to_numpy()
    for dest in destinations:
        train, test = splits.country_split(df, dest)
        targets = grid.rq3.make_targets(df, y, train)
        frame = pd.DataFrame(index=df.field_season_id.iloc[test])
        for arm, kind in grid.ARMS.items():
            rows, labels = targets[kind]
            rule = partial(grid.rq3.target_values, df, y, kind)
            X = centred if kind else inputs
            heads = ladder.single_models(df, labels, X, {}, rows, test, target_rule=rule, place=False)
            for head, p in heads.items():
                frame[head + kind] = p
            def leave_source_out(df, rows):
                return [(rows[countries[rows] != s], rows[countries[rows] == s]) for s in set(countries[rows])]
            found, _ = ladder.add_stacks(df, labels, X, {}, rows, heads, {"S": list(X)}, leave_source_out,
                                         penalty_rule=splits.inner_folds, target_rule=rule, place=False)
            expected[dest, arm] = found["S"]
        outer_heads.append(frame)
    table, weights = grid.country_weight_stacks(df, predictions, pd.concat(outer_heads), list(inputs), destinations)
    for (dest, arm), value in expected.items():
        ids = df.loc[df.country_iso3 == dest, "field_season_id"]
        np.testing.assert_allclose(table.loc[ids, f"country_weights_{arm}"], value, rtol=1e-11, atol=1e-12)
    assert len(weights) == len(expected) * len(inputs) and (weights.weight >= 0).all()
