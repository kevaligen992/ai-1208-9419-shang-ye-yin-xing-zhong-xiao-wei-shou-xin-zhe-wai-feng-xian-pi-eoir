from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

from sme_credit_calibrator.app_collector import CurrencyUnit, FinancialState

DEFAULT_FX_TO_CNY_YUAN: dict[str, float] = {
    CurrencyUnit.CNY_YUAN.value: 1.0,
    CurrencyUnit.CNY_WAN.value: 10000.0,
    CurrencyUnit.CNY_MILLION.value: 1000000.0,
    CurrencyUnit.USD_K.value: 7200.0,
    CurrencyUnit.HKD_WAN.value: 9200.0,
}


class AlignerErrorCode(str, Enum):
    UNSUPPORTED_UNIT = "UNSUPPORTED_UNIT"
    INVALID_FX_RATE = "INVALID_FX_RATE"
    VERSION_MISMATCH = "VERSION_MISMATCH"
    INVALID_BASELINE = "INVALID_BASELINE"


@dataclass(frozen=True)
class UnitScaleTable:
    version_id: str
    revision: int
    fx_to_cny_yuan: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FX_TO_CNY_YUAN))

    def validate(self) -> None:
        if not self.version_id:
            raise ValueError("version_id must be non-empty")
        if self.revision < 1:
            raise ValueError("revision must be >= 1")
        for unit in CurrencyUnit:
            rate = self.fx_to_cny_yuan.get(unit.value)
            if rate is None or not math.isfinite(rate) or rate <= 0.0:
                raise ValueError(f"invalid fx rate for unit {unit.value}: {rate}")


@dataclass(frozen=True)
class SegmentBaseline:
    cohort_id: str
    version_id: str
    revenue_mean_cny: float
    revenue_std_cny: float
    debt_ratio_mean: float
    debt_ratio_std: float
    logit_mean: float
    logit_std: float
    sample_count: int
    constant_revenue: bool
    constant_debt_ratio: bool


@dataclass(frozen=True)
class AlignedFeatureVector:
    application_id: str
    cohort_id: str
    industry: str
    scorecard_version: str
    scorecard_revision: int
    raw_logit: float
    revenue_cny: float | None
    debt_cny: float | None
    debt_to_revenue: float | None
    revenue_z: float
    debt_ratio_z: float
    logit_z: float
    financial_state: FinancialState
    has_financial_data: bool
    is_zero_liability: bool
    is_writeoff_anomaly: bool
    unit_converted_from: CurrencyUnit
    missing_indicators: tuple[str, ...] = ()
