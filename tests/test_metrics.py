import unittest

import numpy as np

from neuralop_pde.metrics import (
    paired_bootstrap_interval,
    relative_l2,
    spatial_mean_abs_error,
    summarise_errors,
)


class MetricTests(unittest.TestCase):
    def test_relative_l2_matches_hand_computation(self):
        target = np.array([[3.0, 4.0], [0.0, 5.0]])
        pred = np.array([[0.0, 0.0], [0.0, 0.0]])
        err = relative_l2(pred, target)
        np.testing.assert_allclose(err, [1.0, 1.0])

        pred = target * 0.5
        err = relative_l2(pred, target)
        np.testing.assert_allclose(err, [0.5, 0.5])

        huge = np.array([[1e20, -1e20]])
        small = np.array([[1.0, -1.0]])
        err = relative_l2(huge, small)
        self.assertTrue(np.isfinite(err).all())
        self.assertGreater(float(err[0]), 1e19)

    def test_relative_l2_is_nan_when_target_vanishes(self):
        pred = np.array([[0.1, -0.1]])
        target = np.array([[0.0, 0.0]])
        err = relative_l2(pred, target)
        self.assertTrue(np.isnan(err[0]))
        exact = relative_l2(target, target)
        self.assertEqual(float(exact[0]), 0.0)

    def test_relative_l2_is_per_field(self):
        target = np.array([[1.0, 0.0], [0.0, 2.0]])
        pred = np.array([[1.0, 0.0], [0.0, 1.0]])
        err = relative_l2(pred, target)
        np.testing.assert_allclose(err, [0.0, 0.5])

    def test_spatial_mean_abs_error(self):
        pred = np.array([[1.0, 3.0], [0.0, 0.0]])
        target = np.array([[0.0, 0.0], [1.0, 1.0]])
        np.testing.assert_allclose(spatial_mean_abs_error(pred, target), [2.0, 1.0])

    def test_summary_averages_fits_then_reports_percentiles(self):
        errors = np.array(
            [
                [0.10, 0.20, 0.30, 0.40],
                [0.20, 0.20, 0.20, 0.20],
            ]
        )
        summary = summarise_errors(errors)
        self.assertAlmostEqual(summary["mean_rel_l2"], 0.225)
        self.assertEqual(summary["n_fits"], 2)
        self.assertEqual(summary["n_fields"], 4)
        self.assertGreaterEqual(summary["p95_rel_l2"], summary["mean_rel_l2"])

    def test_paired_bootstrap_interval_covers_the_mean(self):
        diffs = np.linspace(-0.02, 0.04, 64)
        mean, lo, hi = paired_bootstrap_interval(diffs, n_samples=500, seed=0)
        self.assertAlmostEqual(mean, float(diffs.mean()))
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)
        self.assertLess(hi - lo, 0.05)


if __name__ == "__main__":
    unittest.main()
