"""End-to-end boundaries of the matched-cohort cluster sensitivity."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from cropyield import models


def script():
    spec = importlib.util.spec_from_file_location("study", "scripts/3_rq3_travel/35_cluster_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_uses_cluster_folds_at_every_inner_level_and_keeps_outer_country_blind(monkeypatch):
    g = script()
    rng = np.random.default_rng(37)
    df = pd.DataFrame([{"country_iso3": c, "data_set": c + "_survey", "village": f"{c}_{k}",
                        "cell": f"{c}_{k}", "cluster_fold": k, "fold": 1 + i % 4}
                       for c in ["KEN", "MWI", "BDI"] for k in range(5) for i in range(4)])
    df["field_season_id"] = [f"field_{i}" for i in range(len(df))]
    df["yield_t_ha"] = rng.normal(size=len(df))
    X = {"h": rng.normal(size=(len(df), 2))}
    xc = {"h": g.rq3.centre_in_cells(X["h"], df.cell.to_numpy())}
    native = models.ridge
    observed = []

    def inspect(x, y, tr, te, inner, **kwargs):
        assert not np.intersect1d(tr, te).size
        for a, b in inner:
            assert set(a) <= set(tr) and set(b) <= set(tr)
            assert not set(df.cluster_fold.iloc[a]) & set(df.cluster_fold.iloc[b])
        observed.append((tr, te))
        return native(x, y, tr, te, inner, **kwargs)

    monkeypatch.setattr(models, "ridge", inspect)
    foreign = g.predict_unit(df, X, xc, "KEN")
    assert all("KEN" not in set(df.country_iso3.iloc[tr]) for tr, _ in observed)
    assert set(foreign.index) == set(df.field_season_id[df.country_iso3 == "KEN"])
    df.loc[df.country_iso3 == "KEN", "yield_t_ha"] = 1600.
    np.testing.assert_array_equal(foreign[["T", "Z", "C"]], g.predict_unit(df, X, xc, "KEN")[["T", "Z", "C"]])
    observed.clear()
    local = g.predict_unit(df, X, xc, "MWI_survey")
    assert all(not set(df.cluster_fold.iloc[tr]) & set(df.cluster_fold.iloc[te]) for tr, te in observed)
    assert local.index.is_unique and set(local.index) == set(df.field_season_id[df.country_iso3 == "MWI"])


def test_change_in_the_transfer_gain_is_paired_with_the_local_gain():
    g = script()
    # The improvement abroad is .09, but it is .05 locally on the very same draw.
    arms = {f"clusters_{s}_{a}": np.array([v, v + .1]) for s, points in
            [("abroad", (.2, .25, .29)), ("home", (.25, .28, .30))]
            for a, v in zip(["T", "Z", "C"], points)}
    actual = g.estimates(arms, "clusters")
    np.testing.assert_allclose(actual["abroad - home"]["C-T"], [.04, .04])
    np.testing.assert_allclose(actual["abroad"]["C-Z"], [.04, .04])


def test_coverage_counts_original_locks_independently_of_the_new_fold_id():
    g = script()
    meta = pd.DataFrame({"field_season_id": [1, 2, 3, 4], "data_set": "a", "fold": [0, 0, 4, 4],
                         "spatial_cluster": [8, 8, 6, 7], "nearest_any_survey_km": [2.8, 2.7, 2.1, 3.7]})
    table = g.fold_counts(meta, meta.iloc[[0, 1, 3]]).set_index("cluster_fold")
    assert list(table.original_open) == [2, 1]
    assert list(table.original_locked) == [0, 1]
    assert list(table.clusters) == [1, 2]
    assert list(table.minimum_separation_km) == [2.7, 2.1]


def test_cluster_check_refuses_different_crop_cut_yields(tmp_path):
    g = script()
    table = pd.DataFrame({"field_season_id": [1], "data_set": ["a"], "cell": ["x"],
                          "village": ["v"], "y": [1.]}).set_index("field_season_id")
    stale = pd.concat([table.assign(arm=arm, run="new", setting=setting, p=.1, y=9.)
                       for setting in ["country", "village"] for arm in ["S", "Sz", "Sc"]])
    file = tmp_path / "pred.parquet"
    stale.reset_index().to_parquet(file)
    with pytest.raises(ValueError, match="identical fields"):
        g.add_primary(table, file)
