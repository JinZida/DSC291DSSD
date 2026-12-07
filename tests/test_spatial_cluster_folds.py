"""All-year clustering and cross-survey spatial separation."""
import gzip
import hashlib
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from cropyield import data, spatial_cluster_folds, splits
from cropyield.spatial_cluster_folds import assign, verify


class AllYearSpatialFolds(unittest.TestCase):
    def test_time_chains_across_survey_boundaries(self):
        # At the equator these 0.012-degree steps are about 1.33 km each.
        records = [("a", "A", 2020, 0.), ("b", "A", 2021, .012), ("c", "A", 2022, .024),
                   ("d", "B", 2020, .036), ("e", "A", 2023, .048)]
        for i in range(7):
            records.extend([(f"A{i}", "A", 2019, 1.+i), (f"B{i}", "B", 2023, -1.-i)])
        rows = pd.DataFrame(records, columns=["field_season_id", "data_set", "season_year", "longitude"])
        rows = rows.assign(latitude=0., village=rows.field_season_id, country_iso3="XXX")
        fields = verify(assign(rows))
        pd.testing.assert_frame_equal(fields, verify(assign(rows.sample(frac=1, random_state=1))))
        chain = fields.set_index("field_season_id").loc[list("abcde")]
        self.assertEqual(chain.loc[list("abc")].survey_cluster.nunique(), 1)
        self.assertNotEqual(chain.loc["a","survey_cluster"], chain.loc["e","survey_cluster"])
        self.assertEqual(chain.spatial_cluster.nunique(), 1)
        self.assertEqual(chain.fold.nunique(), 1)
        self.assertTrue(np.all(fields.nearest_any_survey_km >= 2))
        self.assertTrue(fields.groupby("data_set").fold.nunique().eq(5).all())


@pytest.fixture
def cluster_data(tmp_path, monkeypatch):
    # Give the source a different historical fold to prove model readers use the pinned map.
    fields = pd.DataFrame({"field_season_id": [f"id-{i:02d}" for i in range(20)],
                           "data_set": "survey", "country_iso3": "AAA", "season_year": 2020,
                           "latitude": 0.0, "longitude": np.arange(20) / 10,
                           "village": [f"village-{i:02d}" for i in range(20)], "season": "A",
                           "district": "d", "region": "r", "strict": True, "keep": True})
    assigned = assign(fields)[["field_season_id", "spatial_cluster", "fold"]]
    raw = assigned.to_csv(index=False, lineterminator="\n").encode()
    frozen = tmp_path / "freeze.csv.gz"
    frozen.write_bytes(gzip.compress(raw, mtime=0))
    monkeypatch.setattr(data, "PUBLISHED_FOLDS", frozen)
    monkeypatch.setattr(data, "FOLD_SHA256", hashlib.sha256(raw).hexdigest())
    fields["yield_t_ha"] = np.where(assigned.fold.eq(0), 999., np.arange(len(fields)))
    fields["fold"] = (assigned.fold + 1) % 5
    database = tmp_path / "team.duckdb"
    with duckdb.connect(str(database)) as con:
        con.execute("create table labels as select * from fields")
        con.execute("create table folds as select * exclude (yield_t_ha) from fields")
        con.execute("create schema raw_v1")
        con.execute("create schema raw_oaf5")
        con.execute("create table raw_v1.label_measurements as select field_season_id, 'cut' as measurement, "
                    "yield_t_ha as value from fields")
        con.execute("create table raw_oaf5.label_measurements as select * from raw_v1.label_measurements limit 0")
    monkeypatch.setattr(data, "DATA_FILE", str(database))
    monkeypatch.setattr(data, "SOURCE_SHA256", hashlib.sha256(database.read_bytes()).hexdigest())
    monkeypatch.setattr(spatial_cluster_folds, "MANIFEST", tmp_path / "clusters" / "folds.parquet")
    return assigned


def test_model_inputs_and_measurements_use_pinned_development_ids(cluster_data):
    df = data.load_fields()
    expected = cluster_data[cluster_data.fold.ne(0)].reset_index(drop=True)
    pd.testing.assert_frame_equal(df[expected.columns], expected, check_dtype=False)
    cuts = data.load_measurements(df.field_season_id, ["cut"])
    assert set(cuts.field_season_id) == set(df.field_season_id)
    assert 999 not in set(df.yield_t_ha) | set(cuts.value)
    sealed = cluster_data.loc[cluster_data.fold.eq(0), "field_season_id"].iloc[0]
    for requested in ([sealed], [df.field_season_id.iloc[0], sealed], ["unknown"]):
        with pytest.raises(ValueError, match="development"):
            data.load_measurements(requested, ["cut"])
    with pytest.raises(ValueError, match="development"):
        splits.country_split(cluster_data.assign(country_iso3="AAA"), "AAA")
    with pytest.raises(ValueError, match="development"):
        splits.village_split(cluster_data, 1)
    with pytest.raises(ValueError, match="development"):
        splits.village_split(df, 0)


def test_a_modified_spatial_freeze_is_rejected_before_outcomes(cluster_data):
    changed = cluster_data.copy()
    changed.loc[0, "fold"] = (changed.loc[0, "fold"] + 1) % 5
    data.PUBLISHED_FOLDS.write_bytes(gzip.compress(changed.to_csv(index=False).encode()))
    with pytest.raises(ValueError, match="frozen release"):
        data.load_fields()


def test_cluster_manifest_detects_a_changed_file(cluster_data):
    original = spatial_cluster_folds.load_manifest()
    corrupt = original.copy()
    corrupt.loc[0, "fold"] = (corrupt.loc[0, "fold"] + 1) % 5
    corrupt.to_parquet(spatial_cluster_folds.MANIFEST, index=False)
    with pytest.raises(AssertionError):
        spatial_cluster_folds.load_manifest()
    pd.testing.assert_frame_equal(pd.read_parquet(spatial_cluster_folds.MANIFEST), corrupt)


def test_concurrent_builders_return_the_same_complete_manifest(cluster_data):
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(spatial_cluster_folds.load_manifest) for _ in range(2)]
        first, second = [job.result() for job in jobs]
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first, pd.read_parquet(spatial_cluster_folds.MANIFEST))


def test_inner_cluster_folds_partition_only_the_supplied_rows():
    fields = pd.DataFrame({"fold": [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]})
    rows = np.array([9, 1, 7, 4, 6])
    folds = splits.inner_folds(fields, rows)
    assert [[*test] for _, test in folds] == [[1, 6], [7], [9, 4]]
    for train, test in folds:
        assert not set(train) & set(test)
        assert set(train) | set(test) == set(rows)
        assert not set(fields.fold.iloc[train]) & set(fields.fold.iloc[test])
    with pytest.raises(ValueError, match="at least two"):
        splits.inner_folds(fields, np.array([4, 9]))
    with pytest.raises(ValueError, match="development"):
        splits.inner_folds(fields, np.array([0, 1, 2]))


def test_fold_audit_counts_neighbours_across_borders_and_rejects_missing_fields():
    import runpy

    audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/0_data/06_folds.py"))
    df = pd.DataFrame({"field_season_id": ["one", "two"], "data_set": ["a", "b"],
                       "country_iso3": ["AAA", "BBB"], "latitude": [0., 0.], "longitude": [0., .005]})
    train, test = np.array([0]), np.array([1])
    folds = [("country", "BBB", train, test)]
    assert list(audit["roles"](df, folds).role) == ["train", "test"]
    with pytest.raises(ValueError, match="partition"):
        audit["roles"](df, [("country", "BBB", train, train)])
    summary = audit["split_audit"](audit["distances"](df, folds)).iloc[0]
    assert 0 < summary.min_km_to_train < 1 and summary.share_within_2km == 1
    assert audit["share_within_2km"](splits.xyz(df), [(train, test)]) == 1


if __name__ == "__main__":
    unittest.main()
