from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math


class OodTag(str, Enum):
    IN_DISTRIBUTION = "IN_DISTRIBUTION"
    FEATURE_OOD = "FEATURE_OOD"
    EXTREME_LOGIT_OOD = "EXTREME_LOGIT_OOD"
    WRITEOFF_OOD = "WRITEOFF_OOD"


@dataclass(frozen=True)
class CalibrationParams:
    version_id: str = "default_v1"
    revision: int = 1
    slope: float = 0.92
    intercept: float = -0.35
    ood_z_threshold: float = 4.2
    extreme_logit_threshold: float = 15.0
    missing_financial_penalty: float = 0.22
    writeoff_penalty: float = 1.15
    zero_liability_credit: float = -0.10
    debt_ratio_weight: float = 0.08
    calibration_bins: int = 10

    def validate(self) -> None:
        if not self.version_id:
            raise ValueError("version_id must be non-empty")
        if self.revision < 1:
            raise ValueError("revision must be >= 1")
        if not math.isfinite(self.slope) or self.slope <= 0.0:
            raise ValueError("slope must be positive and finite")
        if not math.isfinite(self.intercept):
            raise ValueError("intercept must be finite")
        if not math.isfinite(self.ood_z_threshold) or self.ood_z_threshold <= 0.0:
            raise ValueError("ood_z_threshold must be positive")
        if self.calibration_bins < 2:
            raise ValueError("calibration_bins must be >= 2")


@dataclass(frozen=True)
class CalibratedPdResult:
    application_id: str
    cohort_id: str
    scorecard_version: str
    scorecard_revision: int
    raw_logit: float
    adjusted_logit: float
    calibrated_pd: float
    ipw_logit_adjustment: float
    ood_tags: tuple[OodTag, ...]
    is_ood: bool
    feature_radius: float
    brier_contribution: float | None = None


@dataclass(frozen=True)
class CalibrationMetrics:
    scorecard_version: str
    scorecard_revision: int
    scored_count: int
    labeled_count: int
    brier_score: float
    ece: float
    mean_predicted_pd: float
    observed_default_rate: float
    ood_count: int
    extreme_logit_count: int
