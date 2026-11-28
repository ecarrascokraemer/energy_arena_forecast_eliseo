"""Offline checks for the data pipeline helpers (no network)."""

import unittest

import numpy as np
import pandas as pd

from data_pipeline import clusters
from data_pipeline.icon_d2 import compute_step_flux


class ClusterTests(unittest.TestCase):
    def test_overlap_weights_rows_sum_to_one(self):
        for target in (1, 5, 25):
            weights = clusters.overlap_weights(25, target)
            self.assertEqual(weights.shape, (target, 25))
            np.testing.assert_allclose(weights.sum(axis=1), 1.0)

    def test_identity_aggregation(self):
        values = np.random.default_rng(0).normal(size=(4, 25))
        np.testing.assert_allclose(clusters.aggregate_from_source(values, 25, 25), values)

    def test_aggregation_ignores_missing_sources(self):
        values = np.ones((1, 25))
        values[0, 3] = np.nan
        np.testing.assert_allclose(clusters.aggregate_from_source(values, 25, 1), [[1.0]])

    def test_representative_points_lie_in_their_cluster(self):
        points = clusters.representative_points(25)
        self.assertEqual(len(points), 25)
        found = clusters.cluster_for_points(points["lon"], points["lat"], 25)
        np.testing.assert_array_equal(found, points["cluster_id"].to_numpy())

    def test_outside_domain_is_minus_one(self):
        self.assertEqual(clusters.cluster_for_points([-30.0], [10.0], 5)[0], -1)


class SolarFluxTests(unittest.TestCase):
    def test_constant_flux_is_recovered(self):
        times = pd.date_range("2026-06-01 06:00", periods=5, freq="15min")
        # 'average since run start' of a constant 400 W/m2 starting at t0
        flux = compute_step_flux(times, [0, 400, 400, 400, 400])
        np.testing.assert_allclose(flux[1:], 400)

    def test_step_change(self):
        times = pd.date_range("2026-06-01 06:00", periods=3, freq="1h")
        # 100 W/m2 in hour 1, 300 W/m2 in hour 2 -> running means 100, 200
        flux = compute_step_flux(times, [0, 100, 200])
        np.testing.assert_allclose(flux[1:], [100, 300])


if __name__ == "__main__":
    unittest.main()
