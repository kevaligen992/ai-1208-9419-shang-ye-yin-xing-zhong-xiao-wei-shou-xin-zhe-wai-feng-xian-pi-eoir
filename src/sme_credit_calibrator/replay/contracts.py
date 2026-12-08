"""Contracts for period-sealed credit replay and correction arbitration.

The replay subsystem implements the restatement lifecycle required by the
SME credit calibrator:

* correction batches are durable and idempotent (retry applies once);
* periods (OOF folds / cutoff windows) can be sealed into immutable backtests;
* late write-off corrections whose event time precedes a sealed cutoff are
  routed to the *current* calibration board and never rewrite sealed reports;
* every replay run pins one immutable correction basis so all period figures in
  a single result share one 口径 (calibration basis);
* the arbiter decides which in-flight results may still be delivered when a
  correction commits while a replay is running.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class PeriodStatus(str, Enum):
    OPEN = "OPEN"
    SEALED = "SEALED"


class DeliveryVerdict(str, Enum):
    """Arbitration verdict for a completed replay lease."""

    DELIVERED = "DELIVERED"
    # The run was computed against a pinned basis that is no longer the latest
    # generation, but the basis snapshot is internally consistent: the result is
    # still deliverable as a point-in-time (audit) report.
    DELIVERED_BASIS_PINNED = "DELIVERED_BASIS_PINNED"
    WITHDRAWN = "WITHDRAWN"


class BatchStatus(str, Enum):
    RECEIVED = "RECEIVED"
    IN_PROGRESS = "IN_PROGRESS"
    APPLIED = "APPLIED"


class LeaseStatus(str, Enum):
    IN_FLIGHT = "IN_FLIGHT"
    COMPLETED = "COMPLETED"
    WITHDRAWN = "WITHDRAWN"


class CorrectionErrorCode(str, Enum):
    INVALID_CORRECTION = "INVALID_CORRECTION"
    TEMPORAL_LEAKAGE = "TEMPORAL_LEAKAGE"
    UNKNOWN_APPLICATION = "UNKNOWN_APPLICATION"
    BATCH_INTERRUPTED = "BATCH_INTERRUPTED"


@dataclass(frozen=True)
class CorrectionItem:
    """One write-off / overdue correction belonging to a correction batch."""

    application_id: str
    outcome_ts: int
    defaulted: bool
    cohort_id: str = ""
    is_writeoff_restatement: bool = True
    reason: str = ""
    industry: str = ""
    approval_propensity: float | None = None
    raw_logit: float | None = None
    origination_ts: int = 0
    event_key: str | None = None

    @classmethod
    def from_any(cls, item: Any, *, default_cohort: str = "") -> "CorrectionItem":
        """Normalize a mapping or an ``ApplicationCollector`` restatement."""
        # Lazy import keeps the contracts module free of package coupling.
        from sme_credit_calibrator.app_collector.contracts import PerformanceRestatement

        if isinstance(item, CorrectionItem):
            return item
        if isinstance(item, PerformanceRestatement):
            return cls(
                application_id=item.application_id,
                outcome_ts=int(item.outcome_ts),
                defaulted=bool(item.defaulted),
                cohort_id=item.cohort_id or default_cohort,
                is_writeoff_restatement=bool(item.is_writeoff_restatement),
                reason=item.reason,
            )
        if isinstance(item, dict):
            flag = item.get(
                "is_writeoff_restatement",
                item.get("is_writeoff", item.get("writeoff", True)),
            )
            propensity = item.get("approval_propensity")
            raw_logit = item.get("raw_logit")
            return cls(
                application_id=str(item["application_id"]),
                outcome_ts=int(item["outcome_ts"]),
                defaulted=bool(item["defaulted"]),
                cohort_id=str(item.get("cohort_id") or default_cohort),
                is_writeoff_restatement=bool(flag),
                reason=str(item.get("reason", "")),
                industry=str(item.get("industry", "") or ""),
                approval_propensity=(
                    None if propensity is None else float(propensity)
                ),
                raw_logit=None if raw_logit is None else float(raw_logit),
                origination_ts=int(item.get("origination_ts", 0) or 0),
                event_key=None if item.get("event_key") is None else str(item["event_key"]),
            )
        raise TypeError(f"unsupported correction item type: {type(item)!r}")

    def validate(self) -> None:
        if not self.application_id or not self.application_id.strip():
            raise ValueError("correction application_id must be non-empty")
        if self.outcome_ts <= 0:
            raise ValueError("correction outcome_ts must be positive")


@dataclass(frozen=True)
class CorrectionEvent:
    """Durable, globally ordered correction fact."""

    event_key: str
    batch_id: str
    seq: int
    application_id: str
    cohort_id: str
    industry: str
    origination_ts: int
    outcome_ts: int
    defaulted: bool
    is_writeoff: bool
    reason: str
    period_id: str
    routes_to_sealed: bool
    before_cutoff: bool
    cutoff_ts: int | None
    propensity: float | None
    raw_logit: float | None
    applied_ts: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_key": self.event_key,
            "batch_id": self.batch_id,
            "seq": self.seq,
            "application_id": self.application_id,
            "cohort_id": self.cohort_id,
            "industry": self.industry,
            "origination_ts": self.origination_ts,
            "outcome_ts": self.outcome_ts,
            "defaulted": self.defaulted,
            "is_writeoff_restatement": self.is_writeoff,
            "reason": self.reason,
            "period_id": self.period_id,
            "routes_to_sealed_period": self.routes_to_sealed,
            "outcome_before_cutoff": self.before_cutoff,
            "cutoff_ts": self.cutoff_ts,
            "applied_ts": self.applied_ts,
        }


@dataclass(frozen=True)
class ReplayBasis:
    """Immutable point-in-time correction basis pinned by a replay run."""

    generation: int
    basis_id: str
    facts: dict[str, CorrectionEvent] = field(default_factory=dict)

    @property
    def label_overrides(self) -> dict[str, CorrectionEvent]:
        return self.facts


@dataclass(frozen=True)
class PeriodCalibration:
    """Per-period out-of-fold calibration reconciliation row."""

    period_id: str
    cutoff_ts: int
    status: str
    basis_generation: int
    n_applications: int
    n_labeled: int
    default_count: int
    observed_default_rate: float
    mean_predicted_pd: float
    brier_score: float
    ece: float
    sealed: bool = False
    sealed_generation: int | None = None
    frozen_metrics: dict[str, Any] | None = None
    frozen_unchanged: bool | None = None
    blocked_late_corrections: int = 0
    cutoff_source: str = "explicit"
    industry_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)

    def metrics_dict(self) -> dict[str, Any]:
        """Compact frozen payload used by the seal registry."""
        return {
            "period_id": self.period_id,
            "cutoff_ts": self.cutoff_ts,
            "basis_generation": self.basis_generation,
            "n_applications": self.n_applications,
            "n_labeled": self.n_labeled,
            "default_count": self.default_count,
            "observed_default_rate": self.observed_default_rate,
            "mean_predicted_pd": self.mean_predicted_pd,
            "brier_score": self.brier_score,
            "ece": self.ece,
            "industry_breakdown": self.industry_breakdown,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "period_id": self.period_id,
            "cutoff_ts": self.cutoff_ts,
            "status": self.status,
            "basis_generation": self.basis_generation,
            "n_applications": self.n_applications,
            "n_labeled": self.n_labeled,
            "default_count": self.default_count,
            "observed_default_rate": round(self.observed_default_rate, 8),
            "mean_predicted_pd": round(self.mean_predicted_pd, 8),
            "brier_score": round(self.brier_score, 8),
            "ece": round(self.ece, 8),
            "sealed": self.sealed,
            "sealed_generation": self.sealed_generation,
            "frozen_metrics": self.frozen_metrics,
            "frozen_unchanged": self.frozen_unchanged,
            "blocked_late_corrections": self.blocked_late_corrections,
            "cutoff_source": self.cutoff_source,
            "industry_breakdown": self.industry_breakdown,
        }


@dataclass(frozen=True)
class ArbitrationDecision:
    run_id: str
    verdict: DeliveryVerdict
    deliverable: bool
    basis_generation: int
    current_generation: int
    basis_advanced: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "verdict": self.verdict.value,
            "deliverable": self.deliverable,
            "basis_generation": self.basis_generation,
            "current_generation": self.current_generation,
            "basis_advanced_during_run": self.basis_advanced,
            "reason": self.reason,
        }


@dataclass
class ReplayLease:
    run_id: str
    cohort_id: str
    basis_generation: int
    basis_id: str
    acquired_ts: int
    status: LeaseStatus = LeaseStatus.IN_FLIGHT
    basis_advanced: bool = False
    revoked: bool = False


@dataclass
class ReplayReport:
    run_id: str
    cohort_id: str
    basis_generation: int
    basis_id: str
    consistent: bool
    delivery: str
    elapsed_ms: float
    periods: list[PeriodCalibration]
    arbitration: dict[str, Any]
    cohort_default_rate: float | None
    industry_calibration: dict[str, dict[str, Any]]
    counts: dict[str, int] = field(default_factory=dict)
    scorecard_version: str = ""
    scorecard_revision: int = 1
    notes: list[str] = field(default_factory=list)
    current_board_snapshot: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "cohort_id": self.cohort_id,
            "scorecard_version": self.scorecard_version,
            "scorecard_revision": self.scorecard_revision,
            "basis_generation": self.basis_generation,
            "basis_id": self.basis_id,
            "basis_consistent": self.consistent,
            "delivery_status": self.delivery,
            "elapsed_ms": round(self.elapsed_ms, 3),
            # Headline rates are aggregated from the pinned-basis period pass,
            # so every number in this report shares one 口径.
            "cohort_default_rate": (
                None
                if self.cohort_default_rate is None
                else round(self.cohort_default_rate, 8)
            ),
            "industry_calibration": self.industry_calibration,
            "periods": [p.to_dict() for p in self.periods],
            "arbitration": self.arbitration,
            "counts": dict(self.counts),
            "notes": list(self.notes),
            # Live correction board (current generation) - operational view,
            # explicitly separate from the pinned replay basis.
            "current_board_snapshot": self.current_board_snapshot,
        }


@dataclass
class BatchApplyResult:
    batch_id: str
    cohort_id: str
    status: BatchStatus
    received_count: int
    applied_count: int
    idempotent_replay: bool
    resumed: bool
    routed_sealed_count: int
    collector_updated_count: int
    quarantined_decisions: int
    generation: int
    rejected: list[dict[str, str]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    interrupted: bool = False
    interrupt_after: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "cohort_id": self.cohort_id,
            "status": self.status.value,
            "received_count": self.received_count,
            "applied_count": self.applied_count,
            "idempotent_replay": self.idempotent_replay,
            "resumed": self.resumed,
            "resumed_after_interruption": self.resumed,
            "routed_to_sealed_periods": self.routed_sealed_count,
            "routed_sealed_count": self.routed_sealed_count,
            "collector_updated_count": self.collector_updated_count,
            "quarantined_decisions": self.quarantined_decisions,
            "correction_generation": self.generation,
            "generation": self.generation,
            "rejected": list(self.rejected),
            "events": list(self.events),
            "interrupted": self.interrupted,
            "interrupt_after": self.interrupt_after,
        }

    def legacy_restatement_dict(self) -> dict[str, Any]:
        """Shape consumed by the pre-existing ``restate_chargeoffs`` contract."""
        return {
            "cohort_id": self.cohort_id,
            "batch_id": self.batch_id,
            "restated_count": self.applied_count,
            "collector_updated_count": self.collector_updated_count,
            "quarantined_decisions": self.quarantined_decisions,
            "rejected": list(self.rejected),
            "idempotent_replay": self.idempotent_replay,
            "resumed_after_interruption": self.resumed,
            "routed_to_sealed_periods": self.routed_sealed_count,
            "correction_generation": self.generation,
            "status": self.status.value,
        }


class BatchInterruptedError(RuntimeError):
    """Raised by fault injection to simulate a mid-batch interruption."""

    def __init__(self, batch_id: str, applied: int, total: int) -> None:
        self.batch_id = batch_id
        self.applied = applied
        self.total = total
        super().__init__(
            f"correction batch {batch_id!r} interrupted after {applied}/{total} events"
        )
