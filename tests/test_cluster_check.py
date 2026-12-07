"""Exercise the sealed-ID guard and the metadata-only coverage audit on small parquet files."""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from cropyield import data, transfer


def script():
    spec = importlib.util.spec_from_file_location("study", "scripts/3_rq3_travel/35_cluster_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest():
    return pd.DataFrame({"field_season_id": [11, 12, 13, 14, 15], "data_set": data.SCORED[0],
                         "country_iso3": "KEN", "fold": [0, 1, 1, 1, 3], "spatial_cluster": [8, 9, 9, 9, 7],
                         "village": ["s", "x", "x", "x", "y"], "season_year": 2020, "season": "",
                         "nearest_any_survey_km": [2.8, 2.7, 2.1, 3.7, 2.4]})


def test_every_retained_field_is_accounted_for_and_empty_folds_remain_visible():
    g = script()
    meta = manifest()
    table = g.fold_counts(meta).set_index("fold")
    assert table.retained.tolist() == [1, 3, 0, 1, 0]
    assert table.sealed.tolist() == [1, 0, 0, 0, 0]
    assert table.development.tolist() == [0, 3, 0, 1, 0]
    assert table.clusters.tolist() == [1, 1, 0, 1, 0]
    assert table.rank_fields.tolist() == [0, 3, 0, 0, 0]
    assert table.minimum_separation_km.min() == 2.1 and np.isnan(table.loc[2, "minimum_separation_km"])
    meta.loc[2, "fold"] = 2
    with pytest.raises(ValueError, match="split village/component"):
        g.fold_counts(meta)


def test_stale_file_is_rejected_using_only_id_before_pandas_can_read_an_outcome(monkeypatch, tmp_path):
    path = tmp_path / "pred.parquet"
    meta = manifest()
    monkeypatch.setattr(data, "field_metadata", lambda: meta)
    pd.DataFrame({"field_season_id": [12, 13, 14, 15, 11], "run": ["new"] * 4 + ["stale"], "y": 1}).to_parquet(path)
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: pytest.fail("Outcome-bearing read attempted"))
    with pytest.raises(ValueError, match="development fields"):
        transfer.read_predictions(path, filters=[("run", "==", "new")])


@pytest.mark.parametrize("change", ["none", "duplicate", "missing", "sealed", "arm", "fold", "country", "survey", "run"])
def test_prediction_coverage_checks_every_field_arm_and_outer_fold_without_outcome_columns(tmp_path, change):
    g, meta = script(), manifest()
    rows = []
    for rec in meta[meta.fold != 0].itertuples():
        for setting in ["country", "village"]:
            for run in ["new", "shuffled"]:
                fold = "KEN" if setting == "country" else str(rec.fold)
                for arm in ["S", "Sc"]:
                    rows.append(dict(field_season_id=rec.field_season_id, data_set=rec.data_set, setting=setting,
                                     run=run, fold=fold, arm=arm))
    part = pd.DataFrame(rows)
    if change == "duplicate":
        part = pd.concat([part, part.iloc[[1]]])
    if change == "missing":
        part = part.iloc[1:]
    if change == "sealed":
        part.loc[0, "field_season_id"] = 11
    if change == "arm":
        part.loc[0, "arm"] = "Sz"
    if change == "fold":
        part.loc[part.index[part.setting == "village"][0], "fold"] = "4"
    if change == "country":
        part.loc[0, "fold"] = "MWI"
    if change == "survey":
        part.loc[0, "data_set"] = "another_survey"
    if change == "run":
        part.loc[0, "run"] = "other"
    path = tmp_path / "pred.parquet"
    part.to_parquet(path, index=False)
    if change != "none":
        with pytest.raises(ValueError, match="coverage|setting or run"):
            g.prediction_coverage(path, 31, meta, ["S", "Sc"])
    else:
        result = g.prediction_coverage(path, 31, meta, ["S", "Sc"])
        assert len(result) == 4 and result.sealed_fields.sum() == 0
        assert (result.expected_fields == 4).all() and (result.records == 8).all()


def test_complete_grid_schema_is_required_before_any_data_read(tmp_path):
    g, meta = script(), manifest()
    path = tmp_path / "grid.parquet"
    pd.DataFrame({"field_season_id": [12, 13, 14, 15], "data_set": data.SCORED[0], "spatial_T": 0.}).to_parquet(path)
    with pytest.raises(ValueError, match="both arms"):
        g.prediction_coverage(path, 34, meta, [])


def test_country_weight_coverage_checks_every_scored_field_and_both_rules(tmp_path):
    g, meta = script(), manifest()
    path = tmp_path / "paired.parquet"
    table = meta.loc[meta.fold.ne(0), ["field_season_id", "data_set"]].copy()
    for arm in ("country_weights_T", "country_weights_C", "spatial_T", "spatial_C"):
        table[arm] = .1
    table.to_parquet(path, index=False)
    counts = g.prediction_coverage(path, 34, meta, [], country_weights=True)
    assert counts.run.tolist() == ["country_weights"] and counts.observed_fields.tolist() == [4]
    table.drop(columns="country_weights_C").to_parquet(path, index=False)
    with pytest.raises(ValueError, match="both arms"):
        g.prediction_coverage(path, 34, meta, [], country_weights=True)
    pd.concat([table, table.iloc[[0]]]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="coverage failed"):
        g.prediction_coverage(path, 34, meta, [], country_weights=True)
