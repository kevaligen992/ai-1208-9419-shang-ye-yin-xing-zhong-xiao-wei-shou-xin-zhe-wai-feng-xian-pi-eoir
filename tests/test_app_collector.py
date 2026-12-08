from __future__ import annotations

import unittest

from sme_credit_calibrator.app_collector import (
    ApplicationCollector,
    CollectorErrorCode,
    CurrencyUnit,
    FinancialState,
    PerformanceRestatement,
)


def _sample_payload(
    app_id: str,
    *,
    origination_ts: int = 1730419200,
    fold_id: int = 1,
    revenue: float | None = 500.0,
    debt: float | None = 120.0,
    state: str = FinancialState.OBSERVED.value,
    outcome_ts: int | None = None,
    defaulted: bool | None = None,
) -> dict[str, object]:
    return {
        "application_id": app_id,
        "cohort_id": "mfg_east",
        "industry": "precision_mfg",
        "origination_ts": origination_ts,
        "fold_id": fold_id,
        "raw_logit": -2.5,
        "revenue_amount": revenue,
        "debt_amount": debt,
        "currency_unit": CurrencyUnit.CNY_WAN.value,
        "financial_state": state,
        "approval_propensity": 0.65,
        "thin_file": False,
        "outcome_ts": outcome_ts,
        "defaulted": defaulted,
    }


class TestAppCollector(unittest.TestCase):
    def test_tri_state_missing_never_coerced_to_zero(self) -> None:
        collector = ApplicationCollector()
        res_missing = collector.ingest(
            _sample_payload("A-MISS", revenue=None, debt=None, state="MISSING_FINANCIAL")
        )
        res_zero = collector.ingest(
            _sample_payload("A-ZERO", revenue=420.0, debt=0.0, state="ZERO_LIABILITY")
        )
        res_writeoff = collector.ingest(
            _sample_payload("A-WO", revenue=300.0, debt=280.0, state="WRITEOFF_ANOMALY")
        )
        self.assertTrue(res_missing.accepted)
        self.assertTrue(res_zero.accepted)
        self.assertTrue(res_writeoff.accepted)
        assert res_missing.record is not None
        assert res_zero.record is not None
        assert res_writeoff.record is not None
        self.assertIsNone(res_missing.record.revenue_amount)
        self.assertIsNone(res_missing.record.debt_amount)
        self.assertEqual(res_zero.record.debt_amount, 0.0)
        self.assertEqual(res_writeoff.record.financial_state, FinancialState.WRITEOFF_ANOMALY)

    def test_zero_liability_conflicts_with_positive_debt(self) -> None:
        collector = ApplicationCollector()
        res = collector.ingest(
            _sample_payload("A-BAD", revenue=400.0, debt=50.0, state="ZERO_LIABILITY")
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.error_code, CollectorErrorCode.INVALID_FINANCIAL_STATE)

    def test_rejects_outcome_before_origination_temporal_leakage(self) -> None:
        collector = ApplicationCollector()
        res = collector.ingest(
            _sample_payload(
                "A-LEAK",
                origination_ts=1730500000,
                outcome_ts=1730400000,
                defaulted=True,
            )
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.error_code, CollectorErrorCode.TEMPORAL_LEAKAGE)
        self.assertEqual(collector.snapshot().leakage_quarantined_count, 1)

    def test_oof_slice_excludes_target_fold_and_future_outcomes(self) -> None:
        collector = ApplicationCollector()
        t0 = 1730419200
        # Eligible: fold 1, outcome observable at t0 + 100
        collector.ingest(
            _sample_payload("F1-OK", origination_ts=t0, fold_id=1, outcome_ts=t0 + 100, defaulted=False)
        )
        # Future label leakage candidate: fold 1, outcome occurs AFTER cutoff (t0 + 500)
        collector.ingest(
            _sample_payload("F1-FUTURE", origination_ts=t0 + 10, fold_id=1, outcome_ts=t0 + 900, defaulted=True)
        )
        # Same fold as target: fold 2
        collector.ingest(
            _sample_payload("F2-SAME", origination_ts=t0 + 20, fold_id=2, outcome_ts=t0 + 120, defaulted=False)
        )
        labeled_slice = collector.extract_oof_training_slice(
            "mfg_east", target_fold_id=2, as_of_ts=t0 + 500, require_labeled=True
        )
        self.assertEqual([r.application_id for r in labeled_slice], ["F1-OK"])

        unlabeled_slice = collector.extract_oof_training_slice(
            "mfg_east", target_fold_id=2, as_of_ts=t0 + 500, require_labeled=False
        )
        by_id = {r.application_id: r for r in unlabeled_slice}
        self.assertIn("F1-FUTURE", by_id)
        self.assertIsNone(by_id["F1-FUTURE"].defaulted)
        self.assertIsNone(by_id["F1-FUTURE"].outcome_ts)

    def test_duplicate_application_suppressed_idempotently(self) -> None:
        collector = ApplicationCollector()
        first = collector.ingest(_sample_payload("A-DUP"))
        second = collector.ingest(_sample_payload("A-DUP"))
        self.assertTrue(first.accepted)
        self.assertFalse(second.accepted)
        self.assertEqual(second.error_code, CollectorErrorCode.DUPLICATE_APPLICATION)
        self.assertEqual(collector.snapshot().duplicate_count, 1)

    def test_bounded_buffer_and_late_watermark_drop(self) -> None:
        collector = ApplicationCollector(max_buffer_size=3, watermark_lag_seconds=100)
        base = 1730419200
        for i in range(5):
            res = collector.ingest(_sample_payload(f"A-{i}", origination_ts=base + i * 20))
            self.assertTrue(res.accepted)
        snap = collector.snapshot()
        self.assertEqual(snap.buffer_size, 3)
        self.assertEqual(snap.evicted_count, 2)

        late = collector.ingest(_sample_payload("A-LATE", origination_ts=base - 500))
        self.assertFalse(late.accepted)
        self.assertEqual(late.error_code, CollectorErrorCode.LATE_WATERMARK_DROP)

    def test_performance_restatement_updates_record_and_flags_writeoff(self) -> None:
        collector = ApplicationCollector()
        t0 = 1730419200
        collector.ingest(_sample_payload("A-REST", origination_ts=t0))
        bad_rest = collector.apply_performance_restatement(
            PerformanceRestatement(
                application_id="A-REST",
                cohort_id="mfg_east",
                outcome_ts=t0 - 10,
                defaulted=True,
                is_writeoff_restatement=True,
            )
        )
        self.assertFalse(bad_rest.accepted)
        self.assertEqual(bad_rest.error_code, CollectorErrorCode.TEMPORAL_LEAKAGE)

        good_rest = collector.apply_performance_restatement(
            PerformanceRestatement(
                application_id="A-REST",
                cohort_id="mfg_east",
                outcome_ts=t0 + 3600,
                defaulted=True,
                is_writeoff_restatement=True,
                reason="post_audit_writeoff",
            )
        )
        self.assertTrue(good_rest.accepted)
        assert good_rest.record is not None
        self.assertTrue(good_rest.record.defaulted)
        self.assertEqual(good_rest.record.financial_state, FinancialState.WRITEOFF_ANOMALY)


if __name__ == "__main__":
    unittest.main()
