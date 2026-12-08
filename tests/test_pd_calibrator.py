from __future__ import annotations

import math
import unittest

from sme_credit_calibrator.app_collector import CurrencyUnit, FinancialState
from sme_credit_calibrator.feature_aligner import AlignedFeatureVector
from sme_credit_calibrator.pd_calibrator import (
    CalibrationParams,
    OodTag,
    PdCalibrator,
    stable_log_loss,
    stable_sigmoid,
)


def _aligned(
    app_id: str,
    raw_logit: float,
    *,
    version_id: str = "sc_v1",
    revision: int = 1,
    rev_z: float = 0.2,
    debt_z: float = 0.1,
    logit_z: float = 0.3,
    state: FinancialState = FinancialState.OBSERVED,
) -> AlignedFeatureVector:
    return AlignedFeatureVector(
        application_id=app_id,
        cohort_id="cohort_pd",
        industry="precision_mfg",
        scorecard_version=version_id,
        scorecard_revision=revision,
        raw_logit=raw_logit,
        revenue_cny=None if state == FinancialState.MISSING_FINANCIAL else 5_000_000.0,
        debt_cny=None if state == FinancialState.MISSING_FINANCIAL else (0.0 if state == FinancialState.ZERO_LIABILITY else 1_000_000.0),
        debt_to_revenue=None if state == FinancialState.MISSING_FINANCIAL else (0.0 if state == FinancialState.ZERO_LIABILITY else 0.2),
        revenue_z=rev_z,
        debt_ratio_z=debt_z,
        logit_z=logit_z,
        financial_state=state,
        has_financial_data=state != FinancialState.MISSING_FINANCIAL,
        is_zero_liability=state == FinancialState.ZERO_LIABILITY,
        is_writeoff_anomaly=state == FinancialState.WRITEOFF_ANOMALY,
        unit_converted_from=CurrencyUnit.CNY_WAN,
    )


class TestPdCalibrator(unittest.TestCase):
    def test_stable_sigmoid_and_log_loss_under_extreme_logits(self) -> None:
        for z in (-1e6, -1000.0, -750.0, -50.0, 0.0, 50.0, 750.0, 1000.0, 1e6):
            p = stable_sigmoid(z)
            self.assertTrue(math.isfinite(p))
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)
            loss0 = stable_log_loss(z, 0.0)
            loss1 = stable_log_loss(z, 1.0)
            self.assertTrue(math.isfinite(loss0))
            self.assertTrue(math.isfinite(loss1))
        self.assertEqual(stable_sigmoid(1e6), 1.0)
        self.assertEqual(stable_sigmoid(-1e6), 0.0)
        self.assertAlmostEqual(stable_sigmoid(0.0), 0.5, places=12)

    def test_extreme_logit_borrower_tagged_ood_without_overflow(self) -> None:
        cal = PdCalibrator(CalibrationParams(version_id="sc_v1", revision=1))
        res_hi = cal.calibrate(_aligned("HI", 1200.0))
        res_lo = cal.calibrate(_aligned("LO", -1200.0))

        self.assertEqual(res_hi.calibrated_pd, 1.0)
        self.assertEqual(res_lo.calibrated_pd, 0.0)
        self.assertTrue(res_hi.is_ood)
        self.assertIn(OodTag.EXTREME_LOGIT_OOD, res_hi.ood_tags)
        self.assertIn(OodTag.EXTREME_LOGIT_OOD, res_lo.ood_tags)

    def test_feature_ood_and_writeoff_ood_tagging(self) -> None:
        cal = PdCalibrator(CalibrationParams(version_id="sc_v1", revision=1, ood_z_threshold=4.0))
        feat_ood = cal.calibrate(_aligned("F-OOD", -2.0, rev_z=5.5, debt_z=2.0))
        wo_ood = cal.calibrate(
            _aligned("W-OOD", -2.0, state=FinancialState.WRITEOFF_ANOMALY)
        )
        self.assertIn(OodTag.FEATURE_OOD, feat_ood.ood_tags)
        self.assertIn(OodTag.WRITEOFF_OOD, wo_ood.ood_tags)
        self.assertGreater(wo_ood.calibrated_pd, feat_ood.calibrated_pd)

    def test_tri_state_ordering_zero_liability_lt_missing_lt_writeoff(self) -> None:
        cal = PdCalibrator(CalibrationParams(version_id="sc_v1", revision=1))
        r_zero = cal.calibrate(_aligned("Z", -2.5, state=FinancialState.ZERO_LIABILITY))
        r_miss = cal.calibrate(_aligned("M", -2.5, state=FinancialState.MISSING_FINANCIAL))
        r_wo = cal.calibrate(_aligned("W", -2.5, state=FinancialState.WRITEOFF_ANOMALY))
        self.assertLess(r_zero.calibrated_pd, r_miss.calibrated_pd)
        self.assertLess(r_miss.calibrated_pd, r_wo.calibrated_pd)

    def test_online_brier_and_ece_tracking(self) -> None:
        cal = PdCalibrator(CalibrationParams(version_id="sc_v1", revision=1))
        for i in range(40):
            is_def = i >= 36
            logit = 1.5 if is_def else -3.5
            cal.calibrate(_aligned(f"M-{i}", logit), observed_default=is_def)
        metrics = cal.metrics()
        self.assertEqual(metrics.labeled_count, 40)
        self.assertGreaterEqual(metrics.brier_score, 0.0)
        self.assertLess(metrics.brier_score, 0.08)
        self.assertGreaterEqual(metrics.ece, 0.0)
        self.assertLess(metrics.ece, 0.15)

    def test_version_mismatch_rejected(self) -> None:
        cal = PdCalibrator(CalibrationParams(version_id="sc_v2", revision=2))
        with self.assertRaises(ValueError):
            cal.calibrate(_aligned("BAD-VER", -2.0, version_id="sc_v1", revision=1))

    def test_platt_fitter_recovers_positive_slope_and_negative_intercept(self) -> None:
        logits = [-4.0 + i * 0.25 for i in range(32)]
        defaults = [z > 0.5 for z in logits]
        slope, intercept = PdCalibrator.fit_platt_parameters(logits, defaults)
        self.assertGreater(slope, 0.2)
        self.assertLess(intercept, 0.0)


if __name__ == "__main__":
    unittest.main()
