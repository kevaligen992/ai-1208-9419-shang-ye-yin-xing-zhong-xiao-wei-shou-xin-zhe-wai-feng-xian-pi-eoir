"""Arbitration of in-flight replay results under correction concurrency.

A replay pins a :class:`~sme_credit_calibrator.replay.contracts.ReplayBasis`
generation when its lease is acquired and computes exclusively from that
immutable snapshot.  When a correction batch commits, every in-flight lease is
flagged that the basis has advanced.  At completion the arbiter rules whether
the result may be delivered:

* ``DELIVERED`` - basis still current;
* ``DELIVERED_BASIS_PINNED`` - computed on a consistent older basis (valid as a
  point-in-time / audit result, explicitly labelled with its basis id);
* ``WITHDRAWN`` - the caller's delivery policy requires the newest basis, the
  lease was revoked, or the report failed the single-basis consistency check.

Every delivered result therefore carries one uniform 口径 (basis generation).
"""

from __future__ import annotations

import itertools
import threading
import time
from typing import Any

from sme_credit_calibrator.replay.contracts import (
    ArbitrationDecision,
    DeliveryVerdict,
    LeaseStatus,
    ReplayLease,
    ReplayReport,
)


class ReplayArbiter:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._leases: dict[str, ReplayLease] = {}
        self._counter = itertools.count(1)

    def acquire(
        self,
        cohort_id: str,
        basis_generation: int,
        *,
        run_id: str | None = None,
    ) -> ReplayLease:
        with self._lock:
            run_id = run_id or f"replay-{int(time.time() * 1000)}-{next(self._counter)}"
            lease = ReplayLease(
                run_id=run_id,
                cohort_id=cohort_id,
                basis_generation=int(basis_generation),
                basis_id=f"basis-g{int(basis_generation)}",
                acquired_ts=int(time.time()),
            )
            self._leases[run_id] = lease
            return lease

    def note_correction_committed(self, new_generation: int) -> list[str]:
        """Mark all in-flight leases whose pinned basis is now behind."""
        advanced: list[str] = []
        with self._lock:
            for lease in self._leases.values():
                if lease.status != LeaseStatus.IN_FLIGHT:
                    continue
                if lease.basis_generation < int(new_generation):
                    lease.basis_advanced = True
                    advanced.append(lease.run_id)
            return advanced

    def revoke(self, run_id: str, reason: str = "revoked_by_system") -> ArbitrationDecision:
        with self._lock:
            lease = self._leases.get(run_id)
            if lease is None:
                raise KeyError(f"unknown replay lease: {run_id}")
            lease.revoked = True
            lease.status = LeaseStatus.WITHDRAWN
            return ArbitrationDecision(
                run_id=run_id,
                verdict=DeliveryVerdict.WITHDRAWN,
                deliverable=False,
                basis_generation=lease.basis_generation,
                current_generation=lease.basis_generation,
                basis_advanced=lease.basis_advanced,
                reason=reason,
            )

    def active_leases(self, cohort_id: str | None = None) -> list[ReplayLease]:
        with self._lock:
            return [
                lease
                for lease in self._leases.values()
                if lease.status == LeaseStatus.IN_FLIGHT
                and (cohort_id is None or lease.cohort_id == cohort_id)
            ]

    def complete(
        self,
        lease: ReplayLease,
        report: ReplayReport,
        *,
        current_generation: int,
        withdraw_on_basis_advanced: bool = False,
    ) -> ArbitrationDecision:
        """Rule on delivery after a replay finished computing."""
        with self._lock:
            self._leases[lease.run_id] = lease
            basis_ok = (
                report.basis_generation == lease.basis_generation
                and report.consistent
                and all(p.basis_generation == lease.basis_generation for p in report.periods)
            )
            advanced = lease.basis_advanced or lease.basis_generation < int(current_generation)

            if lease.revoked:
                verdict = DeliveryVerdict.WITHDRAWN
                reason = "lease_revoked"
                deliverable = False
                lease.status = LeaseStatus.WITHDRAWN
            elif not basis_ok:
                verdict = DeliveryVerdict.WITHDRAWN
                reason = "basis_inconsistent_or_mismatched"
                deliverable = False
                lease.status = LeaseStatus.WITHDRAWN
            elif advanced and withdraw_on_basis_advanced:
                verdict = DeliveryVerdict.WITHDRAWN
                reason = "basis_superseded_by_concurrent_correction"
                deliverable = False
                lease.status = LeaseStatus.WITHDRAWN
            elif advanced:
                verdict = DeliveryVerdict.DELIVERED_BASIS_PINNED
                reason = "computed_on_pinned_consistent_basis"
                deliverable = True
                lease.status = LeaseStatus.COMPLETED
            else:
                verdict = DeliveryVerdict.DELIVERED
                reason = "basis_current_and_consistent"
                deliverable = True
                lease.status = LeaseStatus.COMPLETED

            decision = ArbitrationDecision(
                run_id=lease.run_id,
                verdict=verdict,
                deliverable=deliverable,
                basis_generation=lease.basis_generation,
                current_generation=int(current_generation),
                basis_advanced=advanced,
                reason=reason,
            )
            report.delivery = verdict.value
            report.arbitration = decision.to_dict()
            return decision

    def fail(self, lease: ReplayLease) -> None:
        with self._lock:
            lease.status = LeaseStatus.WITHDRAWN
            self._leases[lease.run_id] = lease

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                run_id: {
                    "status": lease.status.value,
                    "basis_generation": lease.basis_generation,
                    "basis_advanced": lease.basis_advanced,
                    "revoked": lease.revoked,
                }
                for run_id, lease in self._leases.items()
            }
