from __future__ import annotations

import math
from typing import Iterable, Sequence

from sme_credit_calibrator.app_collector import ApplicationRecord, CurrencyUnit, FinancialState
from sme_credit_calibrator.feature_aligner.contracts import (
    AlignedFeatureVector,
    DEFAULT_FX_TO_CNY_YUAN,
    SegmentBaseline,
    UnitScaleTable,
)
from sme_credit_calibrator.online_covar import OnlineUnivariateStats, SegmentStatsRegistry

_REVENUE_EPS_CNY = 1e-6
_CONSTANT_SHIFT_Z = 3.5


class FeatureAligner:
    """Currency/unit harmonizer and affine-invariant segment feature standardizer."""

    def __init__(self, scale_table: UnitScaleTable | None = None) -> None:
        table = scale_table or UnitScaleTable(
            version_id="default_v1",
            revision=1,
            fx_to_cny_yuan=dict(DEFAULT_FX_TO_CNY_YUAN),
        )
        table.validate()
        self._scale_table = table
        self._registry = SegmentStatsRegistry()
        self._frozen_baselines: dict[str, SegmentBaseline] = {}

    @property
    def version_id(self) -> str:
        return self._scale_table.version_id

    @property
    def revision(self) -> int:
        return self._scale_table.revision

    def bind_version(self, scale_table: UnitScaleTable, *, reset_baselines: bool = False) -> None:
        scale_table.validate()
        self._scale_table = scale_table
        if reset_baselines:
            self._frozen_baselines.clear()
            self._registry = SegmentStatsRegistry()

    def to_base_cny(self, amount: float | None, unit: CurrencyUnit) -> float | None:
        if amount is None:
            return None
        if not math.isfinite(amount):
            raise ValueError("amount must be finite")
        rate = self._scale_table.fx_to_cny_yuan.get(unit.value)
        if rate is None or rate <= 0.0:
            raise ValueError(f"unsupported currency unit: {unit.value}")
        return amount * rate

    def compute_debt_to_revenue(
        self,
        revenue_cny: float | None,
        debt_cny: float | None,
        financial_state: FinancialState,
    ) -> float | None:
        if financial_state == FinancialState.MISSING_FINANCIAL:
            return None
        if financial_state == FinancialState.ZERO_LIABILITY:
            return 0.0
        if revenue_cny is None or debt_cny is None:
            return None
        if revenue_cny <= _REVENUE_EPS_CNY:
            return 0.0 if debt_cny <= _REVENUE_EPS_CNY else min(debt_cny / _REVENUE_EPS_CNY, 100.0)
        return min(debt_cny / revenue_cny, 100.0)

    def fit_cohort_baseline(
        self,
        cohort_id: str,
        records: Iterable[ApplicationRecord],
    ) -> SegmentBaseline:
        rev_stats = OnlineUnivariateStats()
        ratio_stats = OnlineUnivariateStats()
        logit_stats = OnlineUnivariateStats()
        count = 0

        for rec in records:
            if rec.cohort_id != cohort_id:
                continue
            count += 1
            logit_stats.update(rec.raw_logit)
            if rec.financial_state == FinancialState.MISSING_FINANCIAL:
                continue
            rev_cny = self.to_base_cny(rec.revenue_amount, rec.currency_unit)
            debt_cny = self.to_base_cny(rec.debt_amount, rec.currency_unit)
            if rev_cny is not None:
                rev_stats.update(rev_cny)
            ratio = self.compute_debt_to_revenue(rev_cny, debt_cny, rec.financial_state)
            if ratio is not None:
                ratio_stats.update(ratio)

        rev_snap = rev_stats.summary(ddof=0)
        ratio_snap = ratio_stats.summary(ddof=0)
        logit_snap = logit_stats.summary(ddof=0)

        baseline = SegmentBaseline(
            cohort_id=cohort_id,
            version_id=self._scale_table.version_id,
            revenue_mean_cny=rev_snap.mean,
            revenue_std_cny=rev_snap.std,
            debt_ratio_mean=ratio_snap.mean,
            debt_ratio_std=ratio_snap.std,
            logit_mean=logit_snap.mean,
            logit_std=logit_snap.std,
            sample_count=count,
            constant_revenue=rev_snap.is_constant,
            constant_debt_ratio=ratio_snap.is_constant,
        )
        self._frozen_baselines[cohort_id] = baseline
        return baseline

    def get_baseline(self, cohort_id: str) -> SegmentBaseline | None:
        frozen = self._frozen_baselines.get(cohort_id)
        if frozen is not None and frozen.version_id == self._scale_table.version_id:
            return frozen
        rev_snap = self._registry.get_univariate(cohort_id, "revenue_cny").summary(ddof=0)
        ratio_snap = self._registry.get_univariate(cohort_id, "debt_ratio").summary(ddof=0)
        logit_snap = self._registry.get_univariate(cohort_id, "raw_logit").summary(ddof=0)
        if logit_snap.count == 0:
            return None
        return SegmentBaseline(
            cohort_id=cohort_id,
            version_id=self._scale_table.version_id,
            revenue_mean_cny=rev_snap.mean,
            revenue_std_cny=rev_snap.std,
            debt_ratio_mean=ratio_snap.mean,
            debt_ratio_std=ratio_snap.std,
            logit_mean=logit_snap.mean,
            logit_std=logit_snap.std,
            sample_count=logit_snap.count,
            constant_revenue=rev_snap.is_constant,
            constant_debt_ratio=ratio_snap.is_constant,
        )

    @staticmethod
    def _safe_z(
        value: float | None,
        mean: float,
        std: float,
        is_constant: bool,
        sample_count: int,
    ) -> float:
        if value is None or sample_count < 2:
            return 0.0
        if is_constant or std <= 1e-12:
            diff = value - mean
            if abs(diff) <= 1e-9:
                return 0.0
            return math.copysign(_CONSTANT_SHIFT_Z, diff)
        return (value - mean) / std

    def align(
        self,
        record: ApplicationRecord,
        *,
        update_stats: bool = True,
    ) -> AlignedFeatureVector:
        state = record.financial_state
        missing_flags: list[str] = []

        if state == FinancialState.MISSING_FINANCIAL:
            rev_cny = None
            debt_cny = None
            ratio = None
            missing_flags.extend(["MISSING_REVENUE", "MISSING_DEBT"])
        else:
            rev_cny = self.to_base_cny(record.revenue_amount, record.currency_unit)
            debt_cny = self.to_base_cny(record.debt_amount, record.currency_unit)
            if rev_cny is None:
                missing_flags.append("MISSING_REVENUE")
            if debt_cny is None:
                missing_flags.append("MISSING_DEBT")
            ratio = self.compute_debt_to_revenue(rev_cny, debt_cny, state)
            if state == FinancialState.WRITEOFF_ANOMALY:
                missing_flags.append("WRITEOFF_ANOMALY")

        baseline = self.get_baseline(record.cohort_id)
        if baseline is not None:
            rev_z = self._safe_z(
                rev_cny,
                baseline.revenue_mean_cny,
                baseline.revenue_std_cny,
                baseline.constant_revenue,
                baseline.sample_count,
            )
            ratio_z = self._safe_z(
                ratio,
                baseline.debt_ratio_mean,
                baseline.debt_ratio_std,
                baseline.constant_debt_ratio,
                baseline.sample_count,
            )
            logit_z = self._safe_z(
                record.raw_logit,
                baseline.logit_mean,
                baseline.logit_std,
                baseline.logit_std <= 1e-12,
                baseline.sample_count,
            )
        else:
            rev_z = 0.0
            ratio_z = 0.0
            logit_z = 0.0

        if update_stats and record.cohort_id not in self._frozen_baselines:
            self._registry.record_feature(record.cohort_id, "raw_logit", record.raw_logit)
            if state != FinancialState.MISSING_FINANCIAL:
                if rev_cny is not None:
                    self._registry.record_feature(record.cohort_id, "revenue_cny", rev_cny)
                if ratio is not None:
                    self._registry.record_feature(record.cohort_id, "debt_ratio", ratio)
                if rev_cny is not None and ratio is not None:
                    self._registry.record_pair(record.cohort_id, "revenue_cny", "debt_ratio", rev_cny, ratio)

        return AlignedFeatureVector(
            application_id=record.application_id,
            cohort_id=record.cohort_id,
            industry=record.industry,
            scorecard_version=self._scale_table.version_id,
            scorecard_revision=self._scale_table.revision,
            raw_logit=record.raw_logit,
            revenue_cny=rev_cny,
            debt_cny=debt_cny,
            debt_to_revenue=ratio,
            revenue_z=rev_z,
            debt_ratio_z=ratio_z,
            logit_z=logit_z,
            financial_state=state,
            has_financial_data=state != FinancialState.MISSING_FINANCIAL and rev_cny is not None,
            is_zero_liability=state == FinancialState.ZERO_LIABILITY,
            is_writeoff_anomaly=state == FinancialState.WRITEOFF_ANOMALY,
            unit_converted_from=record.currency_unit,
            missing_indicators=tuple(missing_flags),
        )

    @staticmethod
    def standardize_series(values: Sequence[float]) -> list[float]:
        """Affine-invariant standardization of a homogeneous numeric sequence."""
        if not values:
            return []
        tracker = OnlineUnivariateStats()
        tracker.update_batch(values)
        snap = tracker.summary(ddof=0)
        if snap.is_constant or snap.std <= 0.0:
            return [0.0 for _ in values]
        return [(v - snap.mean) / snap.std for v in values]

    def cohort_feature_correlation(self, cohort_id: str) -> float:
        pair = self._registry.get_bivariate(cohort_id, "revenue_cny", "debt_ratio")
        return pair.summary(ddof=0).correlation
