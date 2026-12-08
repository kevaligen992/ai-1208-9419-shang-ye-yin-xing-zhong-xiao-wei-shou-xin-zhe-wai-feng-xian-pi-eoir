from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math


class UnderwritingVerdict(str, Enum):
    APPROVE = "APPROVE"
    MANUAL_REVIEW = "MANUAL_REVIEW"
    DECLINE = "DECLINE"
    DRIFT_HOLD = "DRIFT_HOLD"


class DecisionStatus(str, Enum):
    ACTIVE = "ACTIVE"
    SUPERSEDED_STALE = "SUPERSEDED_STALE"
    QUARANTINED_RESTATEMENT = "QUARANTINED_RESTATEMENT"


class PolicyErrorCode(str, Enum):
    VERSION_MISMATCH = "VERSION_MISMATCH"
    STALE_REVISION = "STALE_REVISION"
    INVALID_CUTOFFS = "INVALID_CUTOFFS"


@dataclass(frozen=True)
class GatePolicyConfig:
    version_id: str = "default_v1"
    revision: int = 1
    approve_pd_cutoff: float = 0.045
    manual_review_pd_cutoff: float = 0.11
    thin_file_pd_cutoff: float = 0.058
    thin_file_drift_carveout_pd: float = 0.025
    thin_file_min_approval_floor: float = 0.35
    allow_thin_file_under_warn: bool = True

    def validate(self) -> None:
        if not self.version_id:
            raise ValueError("version_id must be non-empty")
        if self.revision < 1:
            raise ValueError("revision must be >= 1")
        for field_name, val in (
            ("approve_pd_cutoff", self.approve_pd_cutoff),
            ("manual_review_pd_cutoff", self.manual_review_pd_cutoff),
            ("thin_file_pd_cutoff", self.thin_file_pd_cutoff),
            ("thin_file_drift_carveout_pd", self.thin_file_drift_carveout_pd),
        ):
            if not math.isfinite(val) or not (0.0 < val < 1.0):
                raise ValueError(f"{field_name} must be strictly in (0, 1)")
        if self.approve_pd_cutoff >= self.manual_review_pd_cutoff:
            raise ValueError("approve_pd_cutoff must be < manual_review_pd_cutoff")
        if self.thin_file_pd_cutoff > self.manual_review_pd_cutoff:
            raise ValueError("thin_file_pd_cutoff must be <= manual_review_pd_cutoff")


@dataclass(frozen=True)
class UnderwritingDecision:
    decision_id: str
    application_id: str
    cohort_id: str
    scorecard_version: str
    scorecard_revision: int
    calibrated_pd: float
    verdict: UnderwritingVerdict
    status: DecisionStatus
    drift_severity: str
    psi_value: float
    thin_file: bool
    is_ood: bool
    reason_codes: tuple[str, ...]
    decided_ts: int

    def to_dict(self) -> dict[str, object]:
        return {
            "decision_id": self.decision_id,
            "application_id": self.application_id,
            "cohort_id": self.cohort_id,
            "scorecard_version": self.scorecard_version,
            "scorecard_revision": self.scorecard_revision,
            "calibrated_pd": round(self.calibrated_pd, 6),
            "verdict": self.verdict.value,
            "status": self.status.value,
            "drift_severity": self.drift_severity,
            "psi_value": round(self.psi_value, 6),
            "thin_file": self.thin_file,
            "is_ood": self.is_ood,
            "reason_codes": list(self.reason_codes),
            "decided_ts": self.decided_ts,
        }


@dataclass(frozen=True)
class PolicyOutcomeSummary:
    scorecard_version: str
    scorecard_revision: int
    total_evaluated: int
    verdict_counts: dict[str, int] = field(default_factory=dict)
    thin_file_total: int = 0
    thin_file_approved: int = 0
    thin_file_approval_rate: float = 0.0
    drift_held_count: int = 0
