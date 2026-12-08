"""Facade orchestrating durable correction batches, sealed periods and replay.

The engine owns the live modules (collector buffer, SQLite decision store,
IPW debiaser); this service owns the correction lifecycle and the replay
arbitration.  All public methods are thread-safe.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from sme_credit_calibrator.app_collector.contracts import PerformanceRestatement
from sme_credit_calibrator.replay.arbiter import ReplayArbiter
from sme_credit_calibrator.replay.board import CurrentCalibrationBoard
from sme_credit_calibrator.replay.contracts import (
    BatchApplyResult,
    BatchInterruptedError,
    BatchStatus,
    CorrectionItem,
    ReplayBasis,
    ReplayReport,
)
from sme_credit_calibrator.replay.ledger import CorrectionLedger
from sme_credit_calibrator.replay.replayer import CreditReplayer


class RestatementService:
    def __init__(
        self,
        db_path: str | Path,
        *,
        collector: Any | None = None,
        store: Any | None = None,
        debiaser: Any | None = None,
        scorecard_provider: Callable[[], Any] | None = None,
        decision_pd_provider: Callable[[str], float | None] | None = None,
        ledger: CorrectionLedger | None = None,
        board: CurrentCalibrationBoard | None = None,
        arbiter: ReplayArbiter | None = None,
        replayer: CreditReplayer | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.ledger = ledger or CorrectionLedger(db_path)
        self.board = board or CurrentCalibrationBoard()
        self.arbiter = arbiter or ReplayArbiter()
        self._replayer = replayer or CreditReplayer()
        self._collector = collector
        self._store = store
        self._debiaser = debiaser
        self._scorecard_provider = scorecard_provider
        self._decision_pd_provider = decision_pd_provider
        self._run_counter = itertools.count(1)
        # Event keys whose live adapters (debiaser revision) already ran in this
        # process; board/ledger idempotency is authoritative across restarts.
        self._adapter_keys: set[str] = set()

        # Rebuild the correction-aware board from durable state so a reopened
        # engine immediately serves correct current cohort/industry rates.
        try:
            payloads = self.ledger.list_application_payloads()
            events = self.ledger.all_events()
            self.board.rebuild(events, intake_payloads=payloads)
        except Exception:
            # A corrupt/partial ledger must not prevent construction; the
            # durable tables are the source of truth and batches self-heal.
            self.board.rebuild([])

    # ------------------------------------------------------------- intake hook

    def remember_application(self, record: Any) -> None:
        self.ledger.remember_application(record)
        self.board.observe_intake(record)

    def bind_decision_pd(self, application_id: str, calibrated_pd: float) -> None:
        self.board.bind_decision_pd(application_id, calibrated_pd)

    @property
    def generation(self) -> int:
        return self.ledger.generation

    def board_snapshot(self) -> dict[str, Any]:
        return self.board.snapshot()

    def cohort_default_rate(self, cohort_id: str) -> float | None:
        return self.board.cohort_default_rate(cohort_id)

    def industry_calibration(self, industry: str) -> dict[str, Any] | None:
        return self.board.industry_calibration(industry)

    def close(self) -> None:
        self.ledger.close()

    # ------------------------------------------------------------ batch apply

    @staticmethod
    def derive_batch_id(cohort_id: str, items: Sequence[CorrectionItem]) -> str:
        import hashlib
        import json

        canonical = json.dumps(
            [
                [
                    it.application_id,
                    it.outcome_ts,
                    int(it.defaulted),
                    int(it.is_writeoff_restatement),
                    it.cohort_id,
                ]
                for it in sorted(items, key=lambda x: x.application_id)
            ],
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha1(f"{cohort_id}|{canonical}".encode("utf-8")).hexdigest()[:16]
        return f"cb-{digest}"

    def _normalize(
        self,
        items: Sequence[Any],
        cohort_id: str,
    ) -> tuple[list[CorrectionItem], list[dict[str, str]]]:
        normalized: list[CorrectionItem] = []
        rejected: list[dict[str, str]] = []
        for raw in items:
            try:
                item = CorrectionItem.from_any(raw, default_cohort=cohort_id)
                item.validate()
            except (KeyError, TypeError, ValueError) as exc:
                app_id = str(raw.get("application_id", "?")) if isinstance(raw, dict) else "?"
                rejected.append(
                    {"application_id": app_id, "error": "INVALID_CORRECTION", "detail": str(exc)}
                )
                continue
            fact = self.ledger.get_application_fact(item.application_id)
            orig_ts = item.origination_ts or int(fact.get("origination_ts", 0) if fact else 0)
            if orig_ts > 0 and item.outcome_ts < orig_ts:
                rejected.append(
                    {
                        "application_id": item.application_id,
                        "error": "TEMPORAL_LEAKAGE",
                        "detail": (
                            f"outcome_ts={item.outcome_ts} precedes origination_ts={orig_ts}"
                        ),
                    }
                )
                continue
            in_buffer = (
                self._collector is not None
                and self._collector.get_record(item.application_id) is not None
            )
            if fact is None and not in_buffer:
                # The bounded buffer may have evicted an ingested app; the
                # durable application fact is what makes evicted corrections
                # valid.  An app with neither fact nor buffer record is genuinely
                # unknown and keeps the historical UNKNOWN_APPLICATION reject.
                rejected.append(
                    {
                        "application_id": item.application_id,
                        "error": "UNKNOWN_APPLICATION",
                        "detail": f"application_id={item.application_id} has no intake fact",
                    }
                )
                continue
            if not item.cohort_id and fact is not None:
                object.__setattr__(item, "cohort_id", str(fact.get("cohort_id", cohort_id)))
            normalized.append(item)
        return normalized, rejected

    def apply_batch(
        self,
        items: Sequence[Any],
        *,
        cohort_id: str = "",
        batch_id: str | None = None,
        reason: str = "chargeoff_restatement",
        interrupt_after: int | None = None,
    ) -> BatchApplyResult:
        """Apply a correction batch with durable exactly-once semantics.

        Retrying the same ``batch_id`` after an interruption (or after a full
        success) never double-applies: the ledger records batch/event state and
        the board applies each event key at most once.  ``interrupt_after`` is
        a test/diagnostic hook that raises :class:`BatchInterruptedError` after
        applying that many events, leaving the batch resumable.
        """
        with self._lock:
            normalized, pre_rejected = self._normalize(items, cohort_id)
            if not normalized and not pre_rejected:
                raise ValueError("correction batch must contain at least one item")
            effective_cohort = cohort_id or (
                normalized[0].cohort_id if normalized else ""
            )
            bid = batch_id or self.derive_batch_id(effective_cohort, normalized)

            batch_row = self.ledger.get_batch(bid)
            already_applied = (
                batch_row is not None and str(batch_row["status"]) == BatchStatus.APPLIED.value
            )

            status, events = self.ledger.begin_batch(bid, effective_cohort, reason, normalized)

            if status == BatchStatus.APPLIED.value or already_applied:
                return BatchApplyResult(
                    batch_id=bid,
                    cohort_id=effective_cohort,
                    status=BatchStatus.APPLIED,
                    received_count=len(items),
                    applied_count=0,
                    idempotent_replay=True,
                    resumed=False,
                    routed_sealed_count=sum(1 for e in events if e.routes_to_sealed),
                    collector_updated_count=0,
                    quarantined_decisions=0,
                    generation=self.ledger.generation,
                    rejected=pre_rejected,
                    events=[e.to_dict() for e in events],
                )

            # New batch or resume after interruption: apply every durable event
            # idempotently in sequence order.
            collector_updated = 0
            for index, event in enumerate(events):
                # Make the persisted decision PD available to the board before
                # the fact is (re)built.
                pd_value = self._lookup_decision_pd(event.application_id)
                if pd_value is not None:
                    self.board.bind_decision_pd(event.application_id, pd_value)

                self.board.apply_event(event)
                self._apply_live_adapters(event)

                if self._collector is not None:
                    rest = PerformanceRestatement(
                        application_id=event.application_id,
                        cohort_id=event.cohort_id or effective_cohort,
                        outcome_ts=event.outcome_ts,
                        defaulted=event.defaulted,
                        is_writeoff_restatement=event.is_writeoff,
                        reason=event.reason or reason,
                    )
                    intake_res = self._collector.apply_performance_restatement(rest)
                    if intake_res.accepted:
                        collector_updated += 1

                if interrupt_after is not None and index + 1 >= interrupt_after:
                    # Simulated crash/interruption: batch stays IN_PROGRESS with
                    # all events durable and board effects keyed idempotently.
                    raise BatchInterruptedError(bid, index + 1, len(events))

            app_ids = [e.application_id for e in events]
            quarantined = 0
            if self._store is not None and app_ids:
                quarantined = self._store.quarantine_restated_decisions(
                    effective_cohort, app_ids, reason=reason
                )

            self.ledger.mark_batch_applied(bid, len(events))
            self.arbiter.note_correction_committed(self.ledger.generation)

            return BatchApplyResult(
                batch_id=bid,
                cohort_id=effective_cohort,
                status=BatchStatus.APPLIED,
                received_count=len(items),
                applied_count=len(events),
                idempotent_replay=False,
                resumed=bool(batch_row is not None),
                routed_sealed_count=sum(1 for e in events if e.routes_to_sealed),
                collector_updated_count=collector_updated,
                quarantined_decisions=quarantined,
                generation=self.ledger.generation,
                rejected=pre_rejected,
                events=[e.to_dict() for e in events],
            )

    def _lookup_decision_pd(self, application_id: str) -> float | None:
        if self._decision_pd_provider is not None:
            try:
                return self._decision_pd_provider(application_id)
            except Exception:
                return None
        if self._store is not None and hasattr(self._store, "get_latest_decision_pd"):
            try:
                return self._store.get_latest_decision_pd(application_id)
            except Exception:
                return None
        return None

    def _apply_live_adapters(self, event: Any) -> None:
        if self._debiaser is None:
            return
        if event.event_key in self._adapter_keys:
            return
        reviser = getattr(self._debiaser, "apply_restatement", None)
        if callable(reviser):
            try:
                reviser(
                    event.application_id,
                    defaulted=event.defaulted,
                    is_writeoff_restatement=event.is_writeoff,
                )
            except Exception:
                # Live adapter failures must not invalidate the durable batch;
                # the board + ledger remain the correction authority.
                pass
        self._adapter_keys.add(event.event_key)

    # --------------------------------------------------------------- replay

    def _bind_scorecard(self) -> None:
        if self._scorecard_provider is not None:
            try:
                self._replayer.bind_scorecard(self._scorecard_provider())
            except Exception:
                pass

    def pin_basis(self, generation: int | None = None) -> ReplayBasis:
        current = self.ledger.generation
        gen = current if generation is None else int(generation)
        if gen > current:
            raise ValueError(f"basis generation {gen} is ahead of current {current}")
        return ReplayBasis(
            generation=gen,
            basis_id=f"basis-g{gen}",
            facts=self.ledger.facts_as_of(gen),
        )

    def run_replay(
        self,
        cohort_id: str,
        applications: Sequence[Any] | None = None,
        *,
        cutoffs: Mapping[str, int] | None = None,
        period_key: str = "fold_id",
        period_seconds: int | None = None,
        basis_generation: int | None = None,
        run_id: str | None = None,
        on_period: Callable[[Any], None] | None = None,
        withdraw_on_basis_advanced: bool = False,
        persist: bool = True,
    ) -> ReplayReport:
        """Run one arbitrated, basis-consistent credit replay."""
        self._bind_scorecard()
        basis = self.pin_basis(basis_generation)
        lease = self.arbiter.acquire(cohort_id, basis.generation, run_id=run_id)

        if applications is None:
            applications = self.ledger.list_application_payloads(cohort_id)

        sealed_rows = {row["period_id"]: row for row in self.ledger.list_sealed_periods(cohort_id)}
        merged_cutoffs: dict[str, int] = {
            pid: int(row["cutoff_ts"]) for pid, row in sealed_rows.items()
        }
        if cutoffs:
            merged_cutoffs.update({str(k): int(v) for k, v in cutoffs.items()})

        late_counts: dict[str, int] = {}
        for event in self.ledger.all_events():
            if event.cohort_id and event.cohort_id != cohort_id:
                continue
            if event.period_id and event.period_id in sealed_rows:
                seal_gen = sealed_rows[event.period_id]["seal_generation"]
                if event.seq > seal_gen:
                    late_counts[event.period_id] = late_counts.get(event.period_id, 0) + 1

        def _status_for(pid: str) -> str:
            return "SEALED" if pid in sealed_rows else "OPEN"

        started = time.perf_counter()
        try:
            periods = self._replayer.replay(
                cohort_id,
                applications,
                basis,
                cutoffs=merged_cutoffs,
                period_key=period_key,
                period_seconds=period_seconds,
                on_period=on_period,
                status_for_period=_status_for,
            )
        except Exception:
            self.arbiter.fail(lease)
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        enriched = []
        for period in periods:
            row = sealed_rows.get(period.period_id)
            if row is None:
                enriched.append(period)
                continue
            enriched.append(
                replace(
                    period,
                    status="SEALED",
                    sealed=True,
                    sealed_generation=int(row["seal_generation"]),
                    frozen_metrics=row["metrics"],
                    frozen_unchanged=True,
                    blocked_late_corrections=late_counts.get(period.period_id, 0),
                )
            )

        # Basis-consistent headline aggregates derived solely from the pinned
        # period pass (never from the mutable live board).
        total_labeled = sum(p.n_labeled for p in enriched)
        total_defaults = sum(p.default_count for p in enriched)
        basis_cohort_rate = (
            total_defaults / total_labeled if total_labeled else None
        )
        industry_merge: dict[str, list[int]] = {}
        for period in enriched:
            for industry, cell in period.industry_breakdown.items():
                agg = industry_merge.setdefault(industry, [0, 0])
                agg[0] += int(cell["labeled_count"])
                agg[1] += int(cell["default_count"])
        basis_industry = {
            industry: {
                "industry": industry,
                "labeled_count": labeled,
                "default_count": defaults,
                "default_rate": (defaults / labeled if labeled else 0.0),
            }
            for industry, (labeled, defaults) in sorted(industry_merge.items())
        }

        sc = self._scorecard_provider() if self._scorecard_provider is not None else None
        report = ReplayReport(
            run_id=lease.run_id,
            cohort_id=cohort_id,
            basis_generation=basis.generation,
            basis_id=basis.basis_id,
            consistent=True,
            delivery="",
            elapsed_ms=elapsed_ms,
            periods=enriched,
            arbitration={},
            cohort_default_rate=basis_cohort_rate,
            industry_calibration=basis_industry,
            counts={
                "applications": len(applications),
                "periods": len(enriched),
                "labeled_in_basis": total_labeled,
                "defaults_in_basis": total_defaults,
                "correction_events": self.ledger.generation,
                "sealed_periods": len(sealed_rows),
            },
            scorecard_version=str(getattr(sc, "version_id", "default_v1")),
            scorecard_revision=int(getattr(sc, "revision", 1)),
            current_board_snapshot=self.board.snapshot(),
        )
        decision = self.arbiter.complete(
            lease,
            report,
            current_generation=self.ledger.generation,
            withdraw_on_basis_advanced=withdraw_on_basis_advanced,
        )
        if persist:
            try:
                self.ledger.save_replay_run(
                    report.run_id,
                    cohort_id,
                    report.basis_generation,
                    decision.verdict.value,
                    report.to_dict(),
                )
            except Exception:
                pass
        return report

    def seal_period(
        self,
        cohort_id: str,
        period_id: str,
        cutoff_ts: int | None = None,
        *,
        applications: Sequence[Any] | None = None,
        basis_generation: int | None = None,
        period_key: str = "fold_id",
        period_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Freeze one period's OOF calibration as an immutable backtest."""
        existing = self.ledger.get_sealed_period(cohort_id, period_id)
        if existing is not None:
            return {
                "sealed": False,
                "already_sealed": True,
                "period_id": period_id,
                "cohort_id": cohort_id,
                "seal_generation": existing["seal_generation"],
                "cutoff_ts": existing["cutoff_ts"],
                "frozen_metrics": existing["metrics"],
            }

        cutoffs = {period_id: int(cutoff_ts)} if cutoff_ts is not None else None
        report = self.run_replay(
            cohort_id,
            applications,
            cutoffs=cutoffs,
            period_key=period_key,
            period_seconds=period_seconds,
            basis_generation=basis_generation,
            run_id=f"seal-{cohort_id}-{period_id}-{itertools.count().__next__()}",
            persist=False,
        )
        match = next((p for p in report.periods if p.period_id == period_id), None)
        if match is None:
            available = [p.period_id for p in report.periods]
            raise KeyError(
                f"period {period_id!r} not found in replay (available: {available})"
            )
        cutoff = int(cutoff_ts if cutoff_ts is not None else match.cutoff_ts)
        frozen = match.metrics_dict()
        frozen["cutoff_ts"] = cutoff
        self.ledger.store_sealed_period(cohort_id, match, metrics=frozen)
        return {
            "sealed": True,
            "already_sealed": False,
            "cohort_id": cohort_id,
            "period_id": period_id,
            "cutoff_ts": cutoff,
            "seal_generation": report.basis_generation,
            "frozen_metrics": frozen,
            "period": match.to_dict(),
            "delivery": report.delivery,
        }

    def sealed_periods(self, cohort_id: str) -> list[dict[str, Any]]:
        return self.ledger.list_sealed_periods(cohort_id)
