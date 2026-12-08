from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math


class DbErrorCode(str, Enum):
    REVISION_CONFLICT = "REVISION_CONFLICT"
    VERSION_NOT_FOUND = "VERSION_NOT_FOUND"
    INVALID_ROLLBACK = "INVALID_ROLLBACK"
    DUPLICATE_VERSION = "DUPLICATE_VERSION"


class RevisionConflictError(RuntimeError):
    def __init__(self, expected_revision: int, actual_revision: int) -> None:
        self.error_code = DbErrorCode.REVISION_CONFLICT
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__(
            f"optimistic revision conflict: expected={expected_revision}, actual={actual_revision}"
        )


@dataclass(frozen=True)
class ScorecardVersion:
    version_id: str
    revision: int
    calibration_slope: float
    calibration_intercept: float
    approve_pd_cutoff: float
    manual_review_pd_cutoff: float
    thin_file_pd_cutoff: float
    drift_warn_psi: float
    drift_hold_psi: float
    ood_z_threshold: float
    propensity_floor: float
    propensity_ceiling: float
    industry_prior_weight: float
    fx_to_cny_yuan: dict[str, float] = field(default_factory=dict)
    is_active: bool = True
    created_ts: int = 0
    notes: str = ""

    def validate(self) -> None:
        if not self.version_id or not self.version_id.strip():
            raise ValueError("version_id must be non-empty")
        if self.revision < 1:
            raise ValueError("revision must be >= 1")
        if not math.isfinite(self.calibration_slope) or self.calibration_slope <= 0.0:
            raise ValueError("calibration_slope must be positive and finite")
        if not math.isfinite(self.calibration_intercept):
            raise ValueError("calibration_intercept must be finite")
        if not (0.0 < self.approve_pd_cutoff < self.manual_review_pd_cutoff < 1.0):
            raise ValueError("cutoffs must satisfy 0 < approve < manual_review < 1")
        if not (0.0 < self.thin_file_pd_cutoff <= self.manual_review_pd_cutoff):
            raise ValueError("thin_file_pd_cutoff must be in (0, manual_review_pd_cutoff]")
        if not (0.0 < self.drift_warn_psi < self.drift_hold_psi):
            raise ValueError("drift thresholds must satisfy 0 < warn < hold")
        if not (0.0 < self.propensity_floor < self.propensity_ceiling <= 1.0):
            raise ValueError("propensity bounds must satisfy 0 < floor < ceiling <= 1")

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "revision": self.revision,
            "calibration_slope": self.calibration_slope,
            "calibration_intercept": self.calibration_intercept,
            "approve_pd_cutoff": self.approve_pd_cutoff,
            "manual_review_pd_cutoff": self.manual_review_pd_cutoff,
            "thin_file_pd_cutoff": self.thin_file_pd_cutoff,
            "drift_warn_psi": self.drift_warn_psi,
            "drift_hold_psi": self.drift_hold_psi,
            "ood_z_threshold": self.ood_z_threshold,
            "propensity_floor": self.propensity_floor,
            "propensity_ceiling": self.propensity_ceiling,
            "industry_prior_weight": self.industry_prior_weight,
            "fx_to_cny_yuan": dict(self.fx_to_cny_yuan),
            "is_active": self.is_active,
            "created_ts": self.created_ts,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class AuditEvent:
    event_id: int
    event_type: str
    scorecard_version: str
    revision: int
    affected_decisions: int
    detail: str
    created_ts: int

    def to_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "scorecard_version": self.scorecard_version,
            "revision": self.revision,
            "affected_decisions": self.affected_decisions,
            "detail": self.detail,
            "created_ts": self.created_ts,
        }


@dataclass(frozen=True)
class RollbackResult:
    previous_version: str
    active_version: str
    active_revision: int
    superseded_count: int
    audit_event_id: int

    def to_dict(self) -> dict[str, object]:
        return {
            "previous_version": self.previous_version,
            "active_version": self.active_version,
            "active_revision": self.active_revision,
            "superseded_count": self.superseded_count,
            "audit_event_id": self.audit_event_id,
        }
