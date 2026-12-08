from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class DebiasConfig:
    propensity_floor: float = 0.08
    propensity_ceiling: float = 0.98
    industry_prior_weight: float = 12.0
    prior_default_rate: float = 0.045
    max_logit_adjustment: float = 1.25
    reject_uplift_factor: float = 1.25

    def validate(self) -> None:
        if not (0.0 < self.propensity_floor < self.propensity_ceiling <= 1.0):
            raise ValueError("propensity bounds must satisfy 0 < floor < ceiling <= 1")
        if not math.isfinite(self.industry_prior_weight) or self.industry_prior_weight < 0.0:
            raise ValueError("industry_prior_weight must be non-negative and finite")
        if not (0.0 < self.prior_default_rate < 1.0):
            raise ValueError("prior_default_rate must be strictly in (0, 1)")
        if not math.isfinite(self.max_logit_adjustment) or self.max_logit_adjustment <= 0.0:
            raise ValueError("max_logit_adjustment must be positive")
        if not math.isfinite(self.reject_uplift_factor) or self.reject_uplift_factor < 1.0:
            raise ValueError("reject_uplift_factor must be >= 1.0")


@dataclass(frozen=True)
class WeightedObservation:
    application_id: str
    cohort_id: str
    industry: str
    raw_propensity: float
    clipped_propensity: float
    ipw_weight: float
    was_clipped: bool
    is_labeled: bool
    observed_default: bool | None
    reject_share_weight: float


@dataclass(frozen=True)
class IndustryDebiasSummary:
    industry: str
    scorecard_version: str
    scorecard_revision: int
    total_applications: int
    labeled_count: int
    unlabeled_count: int
    raw_default_rate: float
    ipw_default_rate: float
    shrunk_default_rate: float
    effective_sample_size: float
    clipped_count: int
    logit_bias_adjustment: float


@dataclass(frozen=True)
class PortfolioDebiasReport:
    scorecard_version: str
    scorecard_revision: int
    portfolio_prior_rate: float
    total_applications: int
    total_labeled: int
    effective_sample_size: float
    industry_summaries: dict[str, IndustryDebiasSummary] = field(default_factory=dict)
