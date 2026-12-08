from __future__ import annotations

import unittest

from sme_credit_calibrator.app_collector import ApplicationRecord, CurrencyUnit, FinancialState
from sme_credit_calibrator.feature_aligner import FeatureAligner, UnitScaleTable


def _make_record(
    app_id: str,
    revenue: float | None,
    debt: float | None,
    unit: CurrencyUnit,
    *,
    state: FinancialState = FinancialState.OBSERVED,
    cohort_id: str = "cohort_a",
    raw_logit: float = -2.4,
) -> ApplicationRecord:
    return ApplicationRecord(
        application_id=app_id,
        cohort_id=cohort_id,
        industry="precision_mfg",
        origination_ts=1730419200,
        fold_id=1,
        raw_logit=raw_logit,
        revenue_amount=revenue,
        debt_amount=debt,
        currency_unit=unit,
        financial_state=state,
        approval_propensity=0.7,
        thin_file=False,
    )


class TestFeatureAligner(unittest.TestCase):
    def test_currency_unit_harmonization_equivalence(self) -> None:
        aligner = FeatureAligner()
        baseline_records = [
            _make_record(f"B-{i}", 500.0 + i * 50.0, 120.0 + i * 10.0, CurrencyUnit.CNY_WAN)
            for i in range(15)
        ]
        aligner.fit_cohort_baseline("cohort_a", baseline_records)

        rec_yuan = _make_record("EQ-1", 8_500_000.0, 2_125_000.0, CurrencyUnit.CNY_YUAN)
        rec_wan = _make_record("EQ-2", 850.0, 212.5, CurrencyUnit.CNY_WAN)
        rec_mil = _make_record("EQ-3", 8.5, 2.125, CurrencyUnit.CNY_MILLION)

        v_yuan = aligner.align(rec_yuan, update_stats=False)
        v_wan = aligner.align(rec_wan, update_stats=False)
        v_mil = aligner.align(rec_mil, update_stats=False)

        self.assertAlmostEqual(v_yuan.revenue_cny or 0.0, v_wan.revenue_cny or 0.0, places=6)
        self.assertAlmostEqual(v_wan.revenue_cny or 0.0, v_mil.revenue_cny or 0.0, places=6)
        self.assertAlmostEqual(v_yuan.revenue_z, v_wan.revenue_z, places=9)
        self.assertAlmostEqual(v_wan.revenue_z, v_mil.revenue_z, places=9)
        self.assertAlmostEqual(v_yuan.debt_to_revenue or 0.0, v_mil.debt_to_revenue or 0.0, places=9)

    def test_affine_scale_and_translation_invariance(self) -> None:
        series = [120.0, 240.0, 360.0, 480.0, 600.0, 720.0]
        z_base = FeatureAligner.standardize_series(series)
        for scale, shift in ((10000.0, 0.0), (0.01, 5e8), (7.2, -1e6)):
            z_aff = FeatureAligner.standardize_series([scale * x + shift for x in series])
            for a, b in zip(z_base, z_aff):
                self.assertAlmostEqual(a, b, places=7)

    def test_missing_financial_does_not_pollute_cohort_mean(self) -> None:
        aligner = FeatureAligner()
        records = [
            _make_record("R1", 400.0, 100.0, CurrencyUnit.CNY_WAN),
            _make_record("R2", 600.0, 150.0, CurrencyUnit.CNY_WAN),
            _make_record("R3", None, None, CurrencyUnit.CNY_WAN, state=FinancialState.MISSING_FINANCIAL),
        ]
        baseline = aligner.fit_cohort_baseline("cohort_a", records)
        self.assertAlmostEqual(baseline.revenue_mean_cny, 5_000_000.0, places=3)

        vec_miss = aligner.align(records[2], update_stats=False)
        self.assertFalse(vec_miss.has_financial_data)
        self.assertIsNone(vec_miss.revenue_cny)
        self.assertIsNone(vec_miss.debt_to_revenue)
        self.assertIn("MISSING_REVENUE", vec_miss.missing_indicators)

    def test_zero_liability_distinct_from_missing_financial(self) -> None:
        aligner = FeatureAligner()
        aligner.fit_cohort_baseline(
            "cohort_a",
            [
                _make_record("B1", 400.0, 100.0, CurrencyUnit.CNY_WAN),
                _make_record("B2", 600.0, 180.0, CurrencyUnit.CNY_WAN),
            ],
        )
        zero_rec = _make_record("Z1", 500.0, 0.0, CurrencyUnit.CNY_WAN, state=FinancialState.ZERO_LIABILITY)
        vec = aligner.align(zero_rec, update_stats=False)
        self.assertTrue(vec.has_financial_data)
        self.assertTrue(vec.is_zero_liability)
        self.assertEqual(vec.debt_cny, 0.0)
        self.assertEqual(vec.debt_to_revenue, 0.0)

    def test_constant_segment_baseline_avoids_div_zero(self) -> None:
        aligner = FeatureAligner()
        records = [_make_record(f"C-{i}", 500.0, 100.0, CurrencyUnit.CNY_WAN) for i in range(10)]
        baseline = aligner.fit_cohort_baseline("cohort_a", records)
        self.assertTrue(baseline.constant_revenue)
        self.assertEqual(baseline.revenue_std_cny, 0.0)

        same = aligner.align(_make_record("S1", 500.0, 100.0, CurrencyUnit.CNY_WAN), update_stats=False)
        shifted = aligner.align(_make_record("S2", 900.0, 100.0, CurrencyUnit.CNY_WAN), update_stats=False)
        self.assertEqual(same.revenue_z, 0.0)
        self.assertGreater(shifted.revenue_z, 0.0)

    def test_version_binding_propagates_fx_and_version_tags(self) -> None:
        aligner = FeatureAligner()
        custom_fx = {
            CurrencyUnit.CNY_YUAN.value: 1.0,
            CurrencyUnit.CNY_WAN.value: 10000.0,
            CurrencyUnit.CNY_MILLION.value: 1000000.0,
            CurrencyUnit.USD_K.value: 7500.0,
            CurrencyUnit.HKD_WAN.value: 9500.0,
        }
        aligner.bind_version(UnitScaleTable(version_id="sc_v2", revision=2, fx_to_cny_yuan=custom_fx))
        rec = _make_record("FX-1", 100.0, 20.0, CurrencyUnit.USD_K)
        vec = aligner.align(rec)
        self.assertEqual(vec.scorecard_version, "sc_v2")
        self.assertEqual(vec.scorecard_revision, 2)
        self.assertAlmostEqual(vec.revenue_cny or 0.0, 750_000.0, places=3)


if __name__ == "__main__":
    unittest.main()
