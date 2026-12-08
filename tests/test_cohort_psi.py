from __future__ import annotations

import math
import random
import unittest

from sme_credit_calibrator.cohort_psi import CohortPsiMonitor, DriftSeverity, PsiConfig


class TestCohortPsi(unittest.TestCase):
    def test_identical_distribution_has_near_zero_psi(self) -> None:
        rng = random.Random(101)
        baseline = [rng.gauss(-2.5, 0.9) for _ in range(200)]
        mon = CohortPsiMonitor(PsiConfig(num_bins=10, min_baseline_samples=20))
        mon.establish_baseline("c_stable", baseline)
        for s in baseline:
            mon.observe("c_stable", s, defaulted=False)
        report = mon.evaluate("c_stable")
        self.assertEqual(report.severity, DriftSeverity.NORMAL)
        self.assertLess(report.psi_value, 0.02)

    def test_empty_bins_produce_finite_psi_and_trigger_hold(self) -> None:
        rng = random.Random(202)
        baseline = [rng.gauss(-3.0, 0.6) for _ in range(100)]
        mon = CohortPsiMonitor(PsiConfig(num_bins=10, min_baseline_samples=20))
        mon.establish_baseline("c_sparse", baseline)
        # All recent scores fall in the extreme right tail, leaving 9 bins completely empty.
        for _ in range(40):
            mon.observe("c_sparse", 12.0, defaulted=False)
        report = mon.evaluate("c_sparse")
        self.assertTrue(math.isfinite(report.psi_value))
        self.assertGreater(report.empty_bin_count, 5)
        self.assertEqual(report.severity, DriftSeverity.HOLD)

    def test_all_non_default_window_flagged_without_collapse(self) -> None:
        mon = CohortPsiMonitor(PsiConfig(num_bins=8, min_baseline_samples=20))
        base = [-3.0 + i * 0.1 for i in range(40)]
        mon.establish_baseline("c_zero_def", base)
        for s in base[:25]:
            mon.observe("c_zero_def", s, defaulted=False)
        report = mon.evaluate("c_zero_def")
        self.assertTrue(report.all_non_default_window)
        self.assertEqual(report.recent_default_count, 0)
        self.assertEqual(report.recent_default_rate, 0.0)
        self.assertTrue(math.isfinite(report.psi_value))

    def test_constant_baseline_scores_create_valid_edges(self) -> None:
        mon = CohortPsiMonitor(PsiConfig(num_bins=6, min_baseline_samples=10))
        mon.establish_baseline("c_const", [-2.0] * 25)
        for _ in range(15):
            mon.observe("c_const", 5.0, defaulted=None)
        report = mon.evaluate("c_const")
        self.assertTrue(math.isfinite(report.psi_value))
        self.assertGreater(report.psi_value, 0.25)
        self.assertEqual(report.severity, DriftSeverity.HOLD)

    def test_sliding_window_evicts_old_drift_when_cohort_recovers(self) -> None:
        mon = CohortPsiMonitor(PsiConfig(num_bins=8, window_size=40, min_baseline_samples=20))
        base = [-3.0 + i * 0.1 for i in range(40)]
        mon.establish_baseline("c_recover", base)
        for _ in range(40):
            mon.observe("c_recover", 8.0, defaulted=True)
        self.assertEqual(mon.evaluate("c_recover").severity, DriftSeverity.HOLD)

        # Feed 40 baseline-like scores so drifted scores slide completely out of the window.
        for s in base:
            mon.observe("c_recover", s, defaulted=False)
        recovered = mon.evaluate("c_recover")
        self.assertEqual(recovered.recent_count, 40)
        self.assertLess(recovered.psi_value, 0.05)

    def test_insufficient_baseline_and_version_binding(self) -> None:
        mon = CohortPsiMonitor(PsiConfig(min_baseline_samples=20))
        for i in range(5):
            mon.observe("c_warmup", -2.0 + i * 0.1)
        warmup = mon.evaluate("c_warmup")
        self.assertEqual(warmup.severity, DriftSeverity.INSUFFICIENT_BASELINE)

        mon.bind_version("sc_v4", 4, warn_threshold=0.10, hold_threshold=0.22)
        after = mon.evaluate("c_warmup")
        self.assertEqual(after.scorecard_version, "sc_v4")
        self.assertEqual(after.scorecard_revision, 4)


if __name__ == "__main__":
    unittest.main()
