"""As-of rules of the feature table (no look-ahead)."""

import unittest

import pandas as pd

from data_pipeline.config import DATA_ROOT
from modeling.cutoffs import CUTOFFS, Cutoff


class CutoffRules(unittest.TestCase):
    def test_cutoff_time_across_dst(self):
        # D-1 12:00 for delivery 2026-10-26 is 2026-10-25 12:00 CET (after the switch)
        self.assertEqual(Cutoff(1, 12).at(pd.Timestamp("2026-10-26")).utcoffset(), pd.Timedelta(hours=1))
        self.assertEqual(Cutoff(3, 12).at(pd.Timestamp("2026-10-27")).utcoffset(), pd.Timedelta(hours=2))

    def test_load_forecast_and_icon_rules(self):
        with_load = {c.name for c in CUTOFFS if c.has_load_forecast}
        self.assertEqual(with_load, {"D-1_1100", "D-1_1200"})
        self.assertEqual({c.name for c in CUTOFFS if c.uses_icon} & {"D-2_1200", "D-3_1200"}, set())


@unittest.skipUnless((DATA_ROOT / "market" / "prices_da.parquet").is_file(), "needs local data store")
class FeatureTableNoLookahead(unittest.TestCase):
    def test_all_cutoffs(self):
        from modeling import features

        for cutoff in CUTOFFS:
            fs = features.build(cutoff, 5, "2026-10-20", "2026-10-30")
            features.check_no_lookahead(fs, cutoff)
            # the target itself must never be a feature
            self.assertFalse(any(c.startswith("y_") for c in fs.rows.columns))


if __name__ == "__main__":
    unittest.main()
