from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math


class FinancialState(str, Enum):
    OBSERVED = "OBSERVED"
    MISSING_FINANCIAL = "MISSING_FINANCIAL"
    ZERO_LIABILITY = "ZERO_LIABILITY"
    WRITEOFF_ANOMALY = "WRITEOFF_ANOMALY"


class CurrencyUnit(str, Enum):
    CNY_YUAN = "CNY_YUAN"
    CNY_WAN = "CNY_WAN"
    CNY_MILLION = "CNY_MILLION"
    USD_K = "USD_K"
    HKD_WAN = "HKD_WAN"


class CollectorErrorCode(str, Enum):
    INVALID_PAYLOAD = "INVALID_PAYLOAD"
    DUPLICATE_APPLICATION = "DUPLICATE_APPLICATION"
    TEMPORAL_LEAKAGE = "TEMPORAL_LEAKAGE"
    LATE_WATERMARK_DROP = "LATE_WATERMARK_DROP"
    INVALID_FINANCIAL_STATE = "INVALID_FINANCIAL_STATE"
    UNKNOWN_APPLICATION = "UNKNOWN_APPLICATION"


@dataclass(frozen=True)
class ApplicationRecord:
    application_id: str
    cohort_id: str
    industry: str
    origination_ts: int
    fold_id: int
    raw_logit: float
    revenue_amount: float | None
    debt_amount: float | None
    currency_unit: CurrencyUnit
    financial_state: FinancialState
    approval_propensity: float
    thin_file: bool
    outcome_ts: int | None = None
    defaulted: bool | None = None

    def validate(self) -> None:
        if not self.application_id or not self.application_id.strip():
            raise ValueError("application_id must be non-empty")
        if not self.cohort_id or not self.cohort_id.strip():
            raise ValueError("cohort_id must be non-empty")
        if not self.industry or not self.industry.strip():
            raise ValueError("industry must be non-empty")
        if self.origination_ts <= 0:
            raise ValueError("origination_ts must be positive")
        if self.fold_id < 0:
            raise ValueError("fold_id must be non-negative")
        if not math.isfinite(self.raw_logit):
            raise ValueError("raw_logit must be finite")
        if not math.isfinite(self.approval_propensity) or not (0.0 < self.approval_propensity <= 1.0):
            raise ValueError("approval_propensity must be in (0, 1]")
        if self.revenue_amount is not None and not math.isfinite(self.revenue_amount):
            raise ValueError("revenue_amount must be finite when provided")
        if self.debt_amount is not None and not math.isfinite(self.debt_amount):
            raise ValueError("debt_amount must be finite when provided")
        if self.outcome_ts is not None and self.outcome_ts < self.origination_ts:
            raise ValueError("outcome_ts cannot precede origination_ts")

    def to_dict(self) -> dict[str, object]:
        return {
            "application_id": self.application_id,
            "cohort_id": self.cohort_id,
            "industry": self.industry,
            "origination_ts": self.origination_ts,
            "fold_id": self.fold_id,
            "raw_logit": self.raw_logit,
            "revenue_amount": self.revenue_amount,
            "debt_amount": self.debt_amount,
            "currency_unit": self.currency_unit.value,
            "financial_state": self.financial_state.value,
            "approval_propensity": self.approval_propensity,
            "thin_file": self.thin_file,
            "outcome_ts": self.outcome_ts,
            "defaulted": self.defaulted,
        }


@dataclass(frozen=True)
class PerformanceRestatement:
    application_id: str
    cohort_id: str
    outcome_ts: int
    defaulted: bool
    is_writeoff_restatement: bool = False
    reason: str = ""


@dataclass(frozen=True)
class IntakeResult:
    accepted: bool
    record: ApplicationRecord | None
    error_code: CollectorErrorCode | None = None
    evicted_ids: tuple[str, ...] = ()
    quarantined_outcome: bool = False
    detail: str = ""


@dataclass
class FoldBoundary:
    fold_id: int
    min_origination_ts: int
    max_origination_ts: int
    sample_count: int = 0
    sealed: bool = False


@dataclass(frozen=True)
class CollectorSnapshot:
    buffer_size: int
    max_buffer_size: int
    watermark_ts: int
    accepted_count: int
    duplicate_count: int
    late_dropped_count: int
    leakage_quarantined_count: int
    evicted_count: int
    tri_state_counts: dict[str, int] = field(default_factory=dict)
