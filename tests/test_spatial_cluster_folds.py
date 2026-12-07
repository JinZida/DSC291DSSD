"""All-year clustering and cross-survey spatial separation."""
import unittest
from concurrent.futures import ThreadPoolExecutor

import duckdb
import numpy as np
import pandas as pd
import pytest

from cropyield import data, spatial_cluster_folds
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
    # The metadata-only database has a historical lock in fold 0 and a buffered lock in fold 1.
    fields = pd.DataFrame({
        "field_season_id": [f"id-{i:02d}" for i in range(20)],
        "data_set": "survey", "country_iso3": "AAA", "season_year": 2020,
        "latitude": 0.0, "longitude": np.arange(20) / 10,
        "village": [f"village-{i:02d}" for i in range(20)], "season": "A",
        "region_fold": np.arange(20) % 5, "fold": np.arange(20) % 4 + 1, "locked": False,
        **{f"gap_{k}": False for k in range(1, 5)},
    })
    fields.loc[0, "fold"] = 0
    fields.loc[1, "fold"] = 1
    fields.loc[[0, 1], "locked"] = True
    database = tmp_path / "open.duckdb"
    with duckdb.connect(str(database)) as con:
        con.execute("create table labels as select field_season_id, data_set, country_iso3, season_year,"
                    " latitude, longitude, true as keep from fields")
        con.execute("create table folds as select * from fields")
    monkeypatch.setattr(data, "DATA_FILE", str(database))
    monkeypatch.setattr(spatial_cluster_folds, "MANIFEST", tmp_path / "clusters" / "folds.parquet")
    return fields


def test_cluster_overlay_preserves_the_original_open_cohort(cluster_data):
    original = cluster_data[~cluster_data.locked].sample(frac=1, random_state=93)
    original = original.assign(yield_t_ha=np.arange(len(original)))
    combined = spatial_cluster_folds.attach(original)
    pd.testing.assert_frame_equal(combined.drop(columns="cluster_fold"), original)
    assert set(combined.cluster_fold) == set(range(5))
    saved = pd.read_parquet(spatial_cluster_folds.MANIFEST)
    assert set(saved.field_season_id) == set(cluster_data.field_season_id)
    assert "yield_t_ha" not in saved
    expected = saved.set_index("field_season_id").loc[original.field_season_id].fold
    np.testing.assert_array_equal(combined.cluster_fold, expected)
    pd.testing.assert_frame_equal(spatial_cluster_folds.attach(combined), combined)

    for i in (0, 1):
        with pytest.raises(ValueError, match="original open cohort"):
            spatial_cluster_folds.attach(cluster_data.iloc[[i]])
    for name in ("longitude", "fold", "season_year", "gap_2", "cluster_fold"):
        altered = combined.copy()
        row = altered.index[0]
        altered.loc[row, name] = (not altered.loc[row, name]) if name == "gap_2" else altered.loc[row, name] + 1
        with pytest.raises(ValueError, match=f"disagree in {name}"):
            spatial_cluster_folds.attach(altered)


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
    fields = pd.DataFrame({"cluster_fold": [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]})
    rows = np.array([9, 0, 7, 4, 5])
    folds = spatial_cluster_folds.inner_folds(fields, rows)
    assert [[*test] for _, test in folds] == [[0, 5], [7], [9, 4]]
    for train, test in folds:
        assert not set(train) & set(test)
        assert set(train) | set(test) == set(rows)
        assert not set(fields.cluster_fold.iloc[train]) & set(fields.cluster_fold.iloc[test])
    with pytest.raises(ValueError, match="at least two"):
        spatial_cluster_folds.inner_folds(fields, np.array([0, 5]))


if __name__ == "__main__":
    unittest.main()
