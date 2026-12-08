from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class DriftSeverity(str, Enum):
    INSUFFICIENT_BASELINE = "INSUFFICIENT_BASELINE"
    NORMAL = "NORMAL"
    WARN = "WARN"
    HOLD = "HOLD"


@dataclass(frozen=True)
class PsiConfig:
    num_bins: int = 10
    window_size: int = 500
    min_baseline_samples: int = 20
    smoothing_alpha: float = 0.5
    warn_threshold: float = 0.12
    hold_threshold: float = 0.25

    def validate(self) -> None:
        if self.num_bins < 2:
            raise ValueError("num_bins must be >= 2")
        if self.window_size < 10:
            raise ValueError("window_size must be >= 10")
        if self.min_baseline_samples < 5:
            raise ValueError("min_baseline_samples must be >= 5")
        if self.smoothing_alpha <= 0.0:
            raise ValueError("smoothing_alpha must be > 0")
        if not (0.0 < self.warn_threshold < self.hold_threshold):
            raise ValueError("warn_threshold must be positive and strictly less than hold_threshold")


@dataclass(frozen=True)
class BinDriftDetail:
    bin_index: int
    lower_bound: float
    upper_bound: float
    expected_count: int
    actual_count: int
    expected_ratio: float
    actual_ratio: float
    psi_contribution: float


@dataclass(frozen=True)
class CohortDriftReport:
    cohort_id: str
    scorecard_version: str
    scorecard_revision: int
    psi_value: float
    severity: DriftSeverity
    baseline_count: int
    recent_count: int
    recent_labeled_count: int
    recent_default_count: int
    recent_default_rate: float
    all_non_default_window: bool
    empty_bin_count: int
    bin_details: tuple[BinDriftDetail, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "cohort_id": self.cohort_id,
            "scorecard_version": self.scorecard_version,
            "scorecard_revision": self.scorecard_revision,
            "psi_value": round(self.psi_value, 6),
            "severity": self.severity.value,
            "baseline_count": self.baseline_count,
            "recent_count": self.recent_count,
            "recent_labeled_count": self.recent_labeled_count,
            "recent_default_count": self.recent_default_count,
            "recent_default_rate": round(self.recent_default_rate, 6),
            "all_non_default_window": self.all_non_default_window,
            "empty_bin_count": self.empty_bin_count,
            "bins": [
                {
                    "bin_index": b.bin_index,
                    "lower_bound": None if b.lower_bound == float("-inf") else round(b.lower_bound, 6),
                    "upper_bound": None if b.upper_bound == float("inf") else round(b.upper_bound, 6),
                    "expected_count": b.expected_count,
                    "actual_count": b.actual_count,
                    "expected_ratio": round(b.expected_ratio, 6),
                    "actual_ratio": round(b.actual_ratio, 6),
                    "psi_contribution": round(b.psi_contribution, 6),
                }
                for b in self.bin_details
            ],
        }
