from __future__ import annotations

import math
import random
import statistics
import unittest

from sme_credit_calibrator.online_covar import (
    OnlineCovarianceEngine,
    OnlineUnivariateStats,
    SegmentStatsRegistry,
)


class TestOnlineCovar(unittest.TestCase):
    def test_resilient_to_huge_constant_revenue_offset(self) -> None:
        offset = 1e11
        deltas = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        values = [offset + d for d in deltas]
        stats = OnlineUnivariateStats()
        stats.update_batch(values)
        snap = stats.summary(ddof=0)

        expected_var = statistics.pvariance(deltas)
        expected_mean = offset + statistics.mean(deltas)
        self.assertAlmostEqual(snap.variance, expected_var, places=9)
        self.assertAlmostEqual(snap.mean, expected_mean, places=5)
        self.assertFalse(snap.is_constant)

    def test_order_and_partition_merge_invariance(self) -> None:
        rng = random.Random(42)
        base = 5e10
        values = [base + rng.gauss(0.0, 15.0) for _ in range(300)]

        seq = OnlineUnivariateStats()
        seq.update_batch(values)
        seq_snap = seq.summary(ddof=1)

        shuffled = list(values)
        rng.shuffle(shuffled)
        part_a = OnlineUnivariateStats()
        part_b = OnlineUnivariateStats()
        part_c = OnlineUnivariateStats()
        part_a.update_batch(shuffled[:73])
        part_b.update_batch(shuffled[73:199])
        part_c.update_batch(shuffled[199:])

        merged = part_a.merge(part_b).merge(part_c)
        merged_snap = merged.summary(ddof=1)
        self.assertAlmostEqual(merged_snap.mean, seq_snap.mean, places=6)
        self.assertAlmostEqual(merged_snap.variance, seq_snap.variance, places=7)
        self.assertEqual(merged_snap.count, seq_snap.count)

    def test_zero_variance_constant_segment_handled_cleanly(self) -> None:
        stats = OnlineUnivariateStats()
        stats.update_batch([888888.0] * 50)
        snap = stats.summary(ddof=0)
        self.assertTrue(snap.is_constant)
        self.assertEqual(snap.variance, 0.0)
        self.assertEqual(snap.std, 0.0)
        self.assertEqual(stats.standardize(888888.0), 0.0)
        self.assertEqual(stats.standardize(999999.0, zero_std_cap=3.5), 3.5)

    def test_bivariate_covariance_and_merge_with_large_offset(self) -> None:
        xs = [1e10 + i * 2.0 for i in range(40)]
        ys = [2e10 + i * 3.0 + (i % 3) * 0.5 for i in range(40)]

        full = OnlineCovarianceEngine()
        for x, y in zip(xs, ys):
            full.update(x, y)
        full_snap = full.summary(ddof=0)

        left = OnlineCovarianceEngine()
        right = OnlineCovarianceEngine()
        for x, y in zip(xs[:15], ys[:15]):
            left.update(x, y)
        for x, y in zip(xs[15:], ys[15:]):
            right.update(x, y)
        merged_snap = left.merge(right).summary(ddof=0)

        self.assertAlmostEqual(merged_snap.covariance, full_snap.covariance, places=7)
        self.assertAlmostEqual(merged_snap.correlation, full_snap.correlation, places=9)
        self.assertGreater(full_snap.correlation, 0.99)
        self.assertFalse(full_snap.degenerate)

    def test_bivariate_constant_variable_marks_degenerate(self) -> None:
        cov = OnlineCovarianceEngine()
        for i in range(25):
            cov.update(1000.0, float(i))
        snap = cov.summary(ddof=0)
        self.assertTrue(snap.degenerate)
        self.assertEqual(snap.covariance, 0.0)
        self.assertEqual(snap.correlation, 0.0)

    def test_weighted_updates_and_non_finite_rejection(self) -> None:
        stats = OnlineUnivariateStats()
        stats.update(10.0, weight=2.0)
        stats.update(20.0, weight=6.0)
        snap = stats.summary(ddof=0)
        self.assertAlmostEqual(snap.mean, 17.5, places=9)
        self.assertEqual(snap.weight_sum, 8.0)

        with self.assertRaises(ValueError):
            stats.update(math.nan)
        with self.assertRaises(ValueError):
            stats.update(5.0, weight=0.0)

    def test_registry_merge_and_covariance_matrix(self) -> None:
        reg1 = SegmentStatsRegistry()
        reg2 = SegmentStatsRegistry()
        for i in range(20):
            reg1.record_feature("seg_a", "rev", 100.0 + i)
            reg1.record_feature("seg_a", "debt", 20.0 + i * 0.5)
            reg1.record_pair("seg_a", "rev", "debt", 100.0 + i, 20.0 + i * 0.5)
        for i in range(20, 40):
            reg2.record_feature("seg_a", "rev", 100.0 + i)
            reg2.record_feature("seg_a", "debt", 20.0 + i * 0.5)
            reg2.record_pair("seg_a", "rev", "debt", 100.0 + i, 20.0 + i * 0.5)
        reg1.merge_from(reg2)
        mat = reg1.segment_covariance_matrix("seg_a", ["rev", "debt"])
        self.assertEqual(len(mat), 2)
        self.assertAlmostEqual(mat[0][1], mat[1][0], places=9)
        self.assertGreater(mat[0][0], 0.0)
        self.assertGreater(mat[0][1], 0.0)


if __name__ == "__main__":
    unittest.main()
