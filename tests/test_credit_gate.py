from __future__ import annotations

import unittest

from sme_credit_calibrator.app_collector import ApplicationRecord, CurrencyUnit, FinancialState
from sme_credit_calibrator.cohort_psi import CohortDriftReport, DriftSeverity
from sme_credit_calibrator.credit_gate import (
    CreditGateArbiter,
    DecisionStatus,
    GatePolicyConfig,
    UnderwritingVerdict,
)
from sme_credit_calibrator.pd_calibrator import CalibratedPdResult, OodTag


def _rec(
    app_id: str,
    *,
    thin_file: bool = False,
    state: FinancialState = FinancialState.OBSERVED,
) -> ApplicationRecord:
    return ApplicationRecord(
        application_id=app_id,
        cohort_id="cohort_gate",
        industry="wholesale_trade",
        origination_ts=1730419200,
        fold_id=1,
        raw_logit=-2.8,
        revenue_amount=None if state == FinancialState.MISSING_FINANCIAL else 500.0,
        debt_amount=None if state == FinancialState.MISSING_FINANCIAL else 100.0,
        currency_unit=CurrencyUnit.CNY_WAN,
        financial_state=state,
        approval_propensity=0.6,
        thin_file=thin_file,
    )


def _cal(
    app_id: str,
    pd_val: float,
    *,
    version: str = "sc_v1",
    revision: int = 1,
    ood_tags: tuple[OodTag, ...] = (OodTag.IN_DISTRIBUTION,),
) -> CalibratedPdResult:
    return CalibratedPdResult(
        application_id=app_id,
        cohort_id="cohort_gate",
        scorecard_version=version,
        scorecard_revision=revision,
        raw_logit=-2.5,
        adjusted_logit=-2.7,
        calibrated_pd=pd_val,
        ipw_logit_adjustment=0.0,
        ood_tags=ood_tags,
        is_ood=ood_tags != (OodTag.IN_DISTRIBUTION,),
        feature_radius=1.1,
    )


def _drift(
    severity: DriftSeverity,
    *,
    psi: float = 0.05,
    version: str = "sc_v1",
    revision: int = 1,
) -> CohortDriftReport:
    return CohortDriftReport(
        cohort_id="cohort_gate",
        scorecard_version=version,
        scorecard_revision=revision,
        psi_value=psi,
        severity=severity,
        baseline_count=100,
        recent_count=40,
        recent_labeled_count=20,
        recent_default_count=0,
        recent_default_rate=0.0,
        all_non_default_window=True,
        empty_bin_count=0,
        bin_details=(),
    )


class TestCreditGate(unittest.TestCase):
    def test_standard_borrower_band_verdicts(self) -> None:
        gate = CreditGateArbiter(GatePolicyConfig(version_id="sc_v1", revision=1))
        d_app = gate.evaluate(_rec("G1"), _cal("G1", 0.025), _drift(DriftSeverity.NORMAL))
        d_rev = gate.evaluate(_rec("G2"), _cal("G2", 0.075), _drift(DriftSeverity.NORMAL))
        d_dec = gate.evaluate(_rec("G3"), _cal("G3", 0.16), _drift(DriftSeverity.NORMAL))
        self.assertEqual(d_app.verdict, UnderwritingVerdict.APPROVE)
        self.assertEqual(d_rev.verdict, UnderwritingVerdict.MANUAL_REVIEW)
        self.assertEqual(d_dec.verdict, UnderwritingVerdict.DECLINE)

    def test_drift_hold_blocks_standard_but_preserves_prime_thin_file_carveout(self) -> None:
        gate = CreditGateArbiter(GatePolicyConfig(version_id="sc_v1", revision=1))
        hold = _drift(DriftSeverity.HOLD, psi=0.38)

        d_std = gate.evaluate(_rec("STD-1", thin_file=False), _cal("STD-1", 0.02), hold)
        self.assertEqual(d_std.verdict, UnderwritingVerdict.DRIFT_HOLD)

        # High-risk thin-file still held under drift
        d_thin_risky = gate.evaluate(_rec("THIN-RISK", thin_file=True), _cal("THIN-RISK", 0.06), hold)
        self.assertEqual(d_thin_risky.verdict, UnderwritingVerdict.DRIFT_HOLD)

        # Ultra-prime thin-file gets carveout instead of blanket lockdown
        d_thin_prime = gate.evaluate(_rec("THIN-PRIME", thin_file=True), _cal("THIN-PRIME", 0.015), hold)
        self.assertIn(
            d_thin_prime.verdict,
            (UnderwritingVerdict.APPROVE, UnderwritingVerdict.MANUAL_REVIEW),
        )
        self.assertTrue(
            any("THIN_FILE_PRIME_CARVEOUT" in code for code in d_thin_prime.reason_codes)
        )

    def test_thin_file_preserved_under_normal_and_warn(self) -> None:
        gate = CreditGateArbiter(GatePolicyConfig(version_id="sc_v1", revision=1))
        d_norm = gate.evaluate(
            _rec("TF-N", thin_file=True, state=FinancialState.MISSING_FINANCIAL),
            _cal("TF-N", 0.052),
            _drift(DriftSeverity.NORMAL),
        )
        d_warn = gate.evaluate(
            _rec("TF-W", thin_file=True),
            _cal("TF-W", 0.038),
            _drift(DriftSeverity.WARN, psi=0.16),
        )
        self.assertEqual(d_norm.verdict, UnderwritingVerdict.APPROVE)
        self.assertEqual(d_warn.verdict, UnderwritingVerdict.APPROVE)

    def test_writeoff_anomaly_always_declined_and_ood_escalated(self) -> None:
        gate = CreditGateArbiter(GatePolicyConfig(version_id="sc_v1", revision=1))
        d_wo = gate.evaluate(
            _rec("WO-1", state=FinancialState.WRITEOFF_ANOMALY),
            _cal("WO-1", 0.02),
            _drift(DriftSeverity.NORMAL),
        )
        d_ood = gate.evaluate(
            _rec("OOD-1"),
            _cal("OOD-1", 0.02, ood_tags=(OodTag.FEATURE_OOD,)),
            _drift(DriftSeverity.NORMAL),
        )
        self.assertEqual(d_wo.verdict, UnderwritingVerdict.DECLINE)
        self.assertEqual(d_ood.verdict, UnderwritingVerdict.MANUAL_REVIEW)

    def test_version_mismatch_between_calibrator_drift_and_policy_raises(self) -> None:
        gate = CreditGateArbiter(GatePolicyConfig(version_id="sc_v2", revision=2))
        with self.assertRaises(ValueError):
            gate.evaluate(
                _rec("VM-1"),
                _cal("VM-1", 0.02, version="sc_v1", revision=1),
                _drift(DriftSeverity.NORMAL, version="sc_v2", revision=2),
            )
        with self.assertRaises(ValueError):
            gate.evaluate(
                _rec("VM-2"),
                _cal("VM-2", 0.02, version="sc_v2", revision=2),
                _drift(DriftSeverity.NORMAL, version="sc_v1", revision=1),
            )

    def test_supersede_decision_and_outcome_summary(self) -> None:
        gate = CreditGateArbiter(GatePolicyConfig(version_id="sc_v1", revision=1))
        dec = gate.evaluate(_rec("S1", thin_file=True), _cal("S1", 0.03), _drift(DriftSeverity.NORMAL))
        stale = gate.supersede_decision(dec, status=DecisionStatus.SUPERSEDED_STALE)
        self.assertEqual(stale.status, DecisionStatus.SUPERSEDED_STALE)
        self.assertIn("SCORECARD_VERSION_ROLLBACK", stale.reason_codes)

        summary = gate.summary()
        self.assertEqual(summary.total_evaluated, 1)
        self.assertEqual(summary.thin_file_approved, 1)
        self.assertEqual(summary.thin_file_approval_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
