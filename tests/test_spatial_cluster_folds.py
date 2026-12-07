"""All-year clustering and cross-survey spatial separation."""
import unittest

import numpy as np
import pandas as pd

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


if __name__ == "__main__":
    unittest.main()
