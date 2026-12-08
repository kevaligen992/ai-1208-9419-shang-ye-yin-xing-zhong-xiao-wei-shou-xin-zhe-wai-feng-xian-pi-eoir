from __future__ import annotations

import math
import unittest

from sme_credit_calibrator.app_collector import ApplicationRecord, CurrencyUnit, FinancialState
from sme_credit_calibrator.ipw_debiaser import DebiasConfig, IpwDebiaser


def _app(
    app_id: str,
    industry: str,
    propensity: float,
    defaulted: bool | None,
) -> ApplicationRecord:
    return ApplicationRecord(
        application_id=app_id,
        cohort_id="cohort_ipw",
        industry=industry,
        origination_ts=1730419200,
        fold_id=1,
        raw_logit=-2.2,
        revenue_amount=500.0,
        debt_amount=120.0,
        currency_unit=CurrencyUnit.CNY_WAN,
        financial_state=FinancialState.OBSERVED,
        approval_propensity=propensity,
        thin_file=False,
        outcome_ts=1733011200 if defaulted is not None else None,
        defaulted=defaulted,
    )


class TestIpwDebiaser(unittest.TestCase):
    def test_propensity_clipping_prevents_weight_explosion(self) -> None:
        debiaser = IpwDebiaser(DebiasConfig(propensity_floor=0.10, propensity_ceiling=0.95))
        obs_tiny = debiaser.observe(_app("T1", "logistics", 1e-5, True))
        obs_huge = debiaser.observe(_app("T2", "logistics", 1.0, False))

        self.assertTrue(obs_tiny.was_clipped)
        self.assertAlmostEqual(obs_tiny.clipped_propensity, 0.10, places=9)
        self.assertAlmostEqual(obs_tiny.ipw_weight, 10.0, places=9)
        self.assertTrue(obs_huge.was_clipped)
        self.assertAlmostEqual(obs_huge.clipped_propensity, 0.95, places=9)

    def test_selection_bias_upweights_underfunded_high_risk_segment(self) -> None:
        debiaser = IpwDebiaser(DebiasConfig(propensity_floor=0.1, industry_prior_weight=2.0))
        # High-propensity safe borrowers funded frequently
        for i in range(40):
            debiaser.observe(_app(f"SAFE-{i}", "retail", 0.90, False))
        # Low-propensity risky borrowers rarely funded, yet default when funded
        for i in range(6):
            debiaser.observe(_app(f"RISK-{i}", "retail", 0.15, True))

        summary = debiaser.summarize_industry("retail")
        self.assertGreater(summary.ipw_default_rate, summary.raw_default_rate * 2.0)
        self.assertGreater(summary.logit_bias_adjustment, 0.0)

    def test_low_sample_industry_shrinks_toward_portfolio_prior(self) -> None:
        debiaser = IpwDebiaser(
            DebiasConfig(
                propensity_floor=0.1,
                industry_prior_weight=20.0,
                prior_default_rate=0.05,
            )
        )
        # Large baseline industry with ~5% default rate
        for i in range(100):
            debiaser.observe(_app(f"BASE-{i}", "mfg", 0.70, i < 5))
        # Tiny niche industry with 1/1 = 100% observed default
        debiaser.observe(_app("NICHE-1", "niche_crafts", 0.50, True))

        niche = debiaser.summarize_industry("niche_crafts")
        self.assertEqual(niche.raw_default_rate, 1.0)
        # Shrinkage pulls 100% down sharply toward ~5% portfolio prior
        self.assertLess(niche.shrunk_default_rate, 0.18)

    def test_unlabeled_rejected_applications_contribute_reject_inference_uplift(self) -> None:
        deb_low_rej = IpwDebiaser(DebiasConfig(industry_prior_weight=2.0, reject_uplift_factor=1.5))
        deb_high_rej = IpwDebiaser(DebiasConfig(industry_prior_weight=2.0, reject_uplift_factor=1.5))

        for i in range(20):
            y = i < 2
            deb_low_rej.observe(_app(f"L-{i}", "ecom", 0.6, y))
            deb_high_rej.observe(_app(f"H-{i}", "ecom", 0.6, y))
        for i in range(40):
            deb_high_rej.observe(_app(f"REJ-{i}", "ecom", 0.25, None))

        s_low = deb_low_rej.summarize_industry("ecom")
        s_high = deb_high_rej.summarize_industry("ecom")
        self.assertEqual(s_high.unlabeled_count, 40)
        self.assertGreater(s_high.shrunk_default_rate, s_low.shrunk_default_rate)

    def test_unseen_industry_returns_finite_prior_without_error(self) -> None:
        debiaser = IpwDebiaser()
        summary = debiaser.summarize_industry("brand_new_sector")
        self.assertEqual(summary.labeled_count, 0)
        self.assertEqual(summary.logit_bias_adjustment, 0.0)
        self.assertTrue(math.isfinite(summary.shrunk_default_rate))

    def test_version_binding_and_portfolio_report(self) -> None:
        debiaser = IpwDebiaser()
        debiaser.bind_version("sc_v3", 3, config=DebiasConfig(propensity_floor=0.12))
        debiaser.observe(_app("P1", "mfg", 0.5, False))
        debiaser.observe(_app("P2", "trade", 0.4, True))
        report = debiaser.portfolio_report()
        self.assertEqual(report.scorecard_version, "sc_v3")
        self.assertEqual(report.scorecard_revision, 3)
        self.assertEqual(report.total_applications, 2)
        self.assertIn("mfg", report.industry_summaries)
        self.assertIn("trade", report.industry_summaries)


if __name__ == "__main__":
    unittest.main()
