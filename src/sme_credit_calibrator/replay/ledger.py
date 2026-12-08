"""Durable correction ledger.

The bounded intake buffer is only a working window: applications can be
evicted under pressure.  The ledger is the system-of-record for correction
batches, ordered correction events, durable application facts, sealed period
backtests, and delivered replay runs.  Everything is persisted in SQLite WAL
so a batch interrupted by a process restart can be retried with exactly-once
effect.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Sequence

from sme_credit_calibrator.replay.contracts import (
    BatchStatus,
    CorrectionEvent,
    CorrectionItem,
    PeriodCalibration,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS application_facts (
    application_id TEXT PRIMARY KEY,
    cohort_id TEXT NOT NULL,
    industry TEXT NOT NULL DEFAULT '',
    origination_ts INTEGER NOT NULL DEFAULT 0,
    fold_id INTEGER NOT NULL DEFAULT 0,
    raw_logit REAL NOT NULL DEFAULT 0.0,
    approval_propensity REAL NOT NULL DEFAULT 0.5,
    thin_file INTEGER NOT NULL DEFAULT 0,
    financial_state TEXT NOT NULL DEFAULT 'OBSERVED',
    payload_json TEXT NOT NULL,
    first_seen_ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS correction_batches (
    batch_id TEXT PRIMARY KEY,
    cohort_id TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    item_count INTEGER NOT NULL DEFAULT 0,
    applied_count INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL DEFAULT '[]',
    created_ts INTEGER NOT NULL,
    applied_ts INTEGER
);

CREATE TABLE IF NOT EXISTS correction_events (
    event_key TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    seq INTEGER NOT NULL UNIQUE,
    application_id TEXT NOT NULL,
    cohort_id TEXT NOT NULL DEFAULT '',
    industry TEXT NOT NULL DEFAULT '',
    origination_ts INTEGER NOT NULL DEFAULT 0,
    outcome_ts INTEGER NOT NULL,
    defaulted INTEGER NOT NULL,
    is_writeoff INTEGER NOT NULL DEFAULT 1,
    reason TEXT NOT NULL DEFAULT '',
    period_id TEXT NOT NULL DEFAULT '',
    routes_to_sealed INTEGER NOT NULL DEFAULT 0,
    before_cutoff INTEGER NOT NULL DEFAULT 0,
    cutoff_ts INTEGER,
    propensity REAL,
    raw_logit REAL,
    applied_ts INTEGER NOT NULL,
    UNIQUE(batch_id, application_id)
);

CREATE INDEX IF NOT EXISTS idx_correction_events_batch
    ON correction_events (batch_id);
CREATE INDEX IF NOT EXISTS idx_correction_events_app
    ON correction_events (application_id);
CREATE INDEX IF NOT EXISTS idx_correction_events_seq
    ON correction_events (seq);

CREATE TABLE IF NOT EXISTS sealed_periods (
    cohort_id TEXT NOT NULL,
    period_id TEXT NOT NULL,
    cutoff_ts INTEGER NOT NULL,
    seal_generation INTEGER NOT NULL,
    metrics_json TEXT NOT NULL,
    sealed_ts INTEGER NOT NULL,
    PRIMARY KEY (cohort_id, period_id)
);

CREATE TABLE IF NOT EXISTS replay_runs (
    run_id TEXT PRIMARY KEY,
    cohort_id TEXT NOT NULL DEFAULT '',
    basis_generation INTEGER NOT NULL,
    verdict TEXT NOT NULL DEFAULT '',
    report_json TEXT NOT NULL DEFAULT '{}',
    created_ts INTEGER NOT NULL
);
"""


class CorrectionLedger:
    """Thread-safe SQLite-backed append-only correction ledger."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('correction_seq', 0)"
            )
        self._events_cache: list[CorrectionEvent] | None = None

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ facts

    def remember_application(self, record: Any) -> None:
        """Persist the intake fact so corrections survive buffer eviction."""
        payload = record.to_dict() if hasattr(record, "to_dict") else dict(record)
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO application_facts (
                    application_id, cohort_id, industry, origination_ts, fold_id,
                    raw_logit, approval_propensity, thin_file, financial_state,
                    payload_json, first_seen_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(payload["application_id"]),
                    str(payload.get("cohort_id", "")),
                    str(payload.get("industry", "")),
                    int(payload.get("origination_ts", 0)),
                    int(payload.get("fold_id", 0)),
                    float(payload.get("raw_logit", 0.0)),
                    float(payload.get("approval_propensity", 0.5)),
                    1 if payload.get("thin_file") else 0,
                    str(payload.get("financial_state", "OBSERVED")),
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                    now_ts,
                ),
            )

    def get_application_fact(self, application_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM application_facts WHERE application_id = ?",
                (application_id,),
            ).fetchone()
        return None if row is None else json.loads(str(row["payload_json"]))

    def list_application_payloads(self, cohort_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if cohort_id is None:
                rows = self._conn.execute(
                    "SELECT payload_json FROM application_facts ORDER BY origination_ts ASC, application_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT payload_json FROM application_facts
                    WHERE cohort_id = ?
                    ORDER BY origination_ts ASC, application_id ASC
                    """,
                    (cohort_id,),
                ).fetchall()
        return [json.loads(str(r["payload_json"])) for r in rows]

    # ---------------------------------------------------------------- batches

    def get_batch(self, batch_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM correction_batches WHERE batch_id = ?",
                (batch_id,),
            ).fetchone()
        return None if row is None else dict(row)

    def begin_batch(
        self,
        batch_id: str,
        cohort_id: str,
        reason: str,
        items: Sequence[CorrectionItem],
    ) -> tuple[str, list[CorrectionEvent]]:
        """Durably register a batch and all of its events.

        Returns ``(status, events)``.  ``status`` is ``APPLIED`` for a retry of
        a completed batch (events are the stored ones), ``IN_PROGRESS`` for a
        new or interrupted batch whose events are now durably present.
        """
        now_ts = int(time.time())
        payload = [
            {
                "application_id": it.application_id,
                "outcome_ts": it.outcome_ts,
                "defaulted": it.defaulted,
                "cohort_id": it.cohort_id,
                "is_writeoff_restatement": it.is_writeoff_restatement,
                "reason": it.reason,
                "industry": it.industry,
                "approval_propensity": it.approval_propensity,
                "raw_logit": it.raw_logit,
                "origination_ts": it.origination_ts,
            }
            for it in items
        ]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT status FROM correction_batches WHERE batch_id = ?",
                    (batch_id,),
                ).fetchone()
                if existing is not None:
                    status = str(existing["status"])
                    if status == BatchStatus.APPLIED.value:
                        self._conn.execute("COMMIT")
                        return BatchStatus.APPLIED.value, self._events_for_batch_locked(batch_id)
                    # Resume an interrupted batch: its events were inserted in
                    # the original transaction (all-or-nothing with the batch).
                    self._conn.execute("COMMIT")
                    return BatchStatus.IN_PROGRESS.value, self._events_for_batch_locked(batch_id)

                self._conn.execute(
                    """
                    INSERT INTO correction_batches (
                        batch_id, cohort_id, reason, status, item_count,
                        payload_json, created_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        batch_id,
                        cohort_id,
                        reason,
                        BatchStatus.IN_PROGRESS.value,
                        len(items),
                        json.dumps(payload, ensure_ascii=False, sort_keys=True),
                        now_ts,
                    ),
                )

                max_seq_row = self._conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS m FROM correction_events"
                ).fetchone()
                next_seq = int(max_seq_row["m"]) + 1
                events: list[CorrectionEvent] = []
                for idx, item in enumerate(items):
                    event_key = item.event_key or f"{batch_id}:{item.application_id}"
                    fact = self._fact_locked(item.application_id)
                    eff_cohort = item.cohort_id or (fact.get("cohort_id", "") if fact else "") or cohort_id
                    industry = item.industry or (fact.get("industry", "") if fact else "")
                    orig_ts = item.origination_ts or int(
                        fact.get("origination_ts", 0) if fact else 0
                    )
                    propensity = item.approval_propensity
                    if propensity is None and fact is not None:
                        propensity = float(fact.get("approval_propensity", 0.5))
                    raw_logit = item.raw_logit
                    if raw_logit is None and fact is not None:
                        raw_logit = float(fact.get("raw_logit", 0.0))
                    period_id = ""
                    routes_sealed = 0
                    before_cutoff = 0
                    cutoff_ts: int | None = None
                    fold_id = int(fact.get("fold_id", 0)) if fact else 0
                    if fact is not None:
                        period_id = f"fold-{fold_id}"
                        sealed = self._conn.execute(
                            """
                            SELECT cutoff_ts, seal_generation
                            FROM sealed_periods
                            WHERE cohort_id = ? AND period_id = ?
                            """,
                            (eff_cohort, period_id),
                        ).fetchone()
                        if sealed is not None:
                            cutoff_ts = int(sealed["cutoff_ts"])
                            routes_sealed = 1
                            before_cutoff = 1 if item.outcome_ts <= cutoff_ts else 0
                    event = CorrectionEvent(
                        event_key=event_key,
                        batch_id=batch_id,
                        seq=next_seq + idx,
                        application_id=item.application_id,
                        cohort_id=eff_cohort,
                        industry=str(industry or ""),
                        origination_ts=orig_ts,
                        outcome_ts=item.outcome_ts,
                        defaulted=item.defaulted,
                        is_writeoff=item.is_writeoff_restatement,
                        reason=item.reason,
                        period_id=period_id,
                        routes_to_sealed=bool(routes_sealed),
                        before_cutoff=bool(before_cutoff),
                        cutoff_ts=cutoff_ts,
                        propensity=propensity,
                        raw_logit=raw_logit,
                        applied_ts=now_ts,
                    )
                    self._insert_event_locked(event)
                    events.append(event)
                self._conn.execute(
                    "UPDATE meta SET value = ? WHERE key = 'correction_seq'",
                    (next_seq + len(items) - 1,),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            self._events_cache = None
            return BatchStatus.IN_PROGRESS.value, events

    def mark_batch_applied(self, batch_id: str, applied_count: int) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    UPDATE correction_batches
                    SET status = ?, applied_count = ?, applied_ts = ?
                    WHERE batch_id = ?
                    """,
                    (BatchStatus.APPLIED.value, applied_count, int(time.time()), batch_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            self._events_cache = None

    def _fact_locked(self, application_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT payload_json FROM application_facts WHERE application_id = ?",
            (application_id,),
        ).fetchone()
        return None if row is None else json.loads(str(row["payload_json"]))

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> CorrectionEvent:
        cutoff = row["cutoff_ts"]
        return CorrectionEvent(
            event_key=str(row["event_key"]),
            batch_id=str(row["batch_id"]),
            seq=int(row["seq"]),
            application_id=str(row["application_id"]),
            cohort_id=str(row["cohort_id"]),
            industry=str(row["industry"]),
            origination_ts=int(row["origination_ts"]),
            outcome_ts=int(row["outcome_ts"]),
            defaulted=bool(row["defaulted"]),
            is_writeoff=bool(row["is_writeoff"]),
            reason=str(row["reason"]),
            period_id=str(row["period_id"]),
            routes_to_sealed=bool(row["routes_to_sealed"]),
            before_cutoff=bool(row["before_cutoff"]),
            cutoff_ts=None if cutoff is None else int(cutoff),
            propensity=row["propensity"],
            raw_logit=row["raw_logit"],
            applied_ts=int(row["applied_ts"]),
        )

    def _insert_event_locked(self, event: CorrectionEvent) -> None:
        self._conn.execute(
            """
            INSERT INTO correction_events (
                event_key, batch_id, seq, application_id, cohort_id, industry,
                origination_ts, outcome_ts, defaulted, is_writeoff, reason,
                period_id, routes_to_sealed, before_cutoff, cutoff_ts,
                propensity, raw_logit, applied_ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_key,
                event.batch_id,
                event.seq,
                event.application_id,
                event.cohort_id,
                event.industry,
                event.origination_ts,
                event.outcome_ts,
                1 if event.defaulted else 0,
                1 if event.is_writeoff else 0,
                event.reason,
                event.period_id,
                1 if event.routes_to_sealed else 0,
                1 if event.before_cutoff else 0,
                event.cutoff_ts,
                event.propensity,
                event.raw_logit,
                event.applied_ts,
            ),
        )

    def _events_for_batch_locked(self, batch_id: str) -> list[CorrectionEvent]:
        rows = self._conn.execute(
            "SELECT * FROM correction_events WHERE batch_id = ? ORDER BY seq ASC",
            (batch_id,),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    def events_for_batch(self, batch_id: str) -> list[CorrectionEvent]:
        with self._lock:
            return self._events_for_batch_locked(batch_id)

    def all_events(self) -> list[CorrectionEvent]:
        with self._lock:
            if self._events_cache is None:
                rows = self._conn.execute(
                    "SELECT * FROM correction_events ORDER BY seq ASC"
                ).fetchall()
                self._events_cache = [self._row_to_event(r) for r in rows]
            return list(self._events_cache)

    @property
    def generation(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS m FROM correction_events"
            ).fetchone()
            return int(row["m"])

    def facts_as_of(self, generation: int) -> dict[str, CorrectionEvent]:
        """Latest correction fact per application with seq <= generation."""
        facts: dict[str, CorrectionEvent] = {}
        for event in self.all_events():
            if event.seq > generation:
                break
            facts[event.application_id] = event
        return facts

    # ------------------------------------------------------------- sealed periods

    def store_sealed_period(
        self,
        cohort_id: str,
        period: PeriodCalibration,
        *,
        metrics: dict[str, Any],
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sealed_periods (
                    cohort_id, period_id, cutoff_ts, seal_generation,
                    metrics_json, sealed_ts
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cohort_id, period_id) DO NOTHING
                """,
                (
                    cohort_id,
                    period.period_id,
                    period.cutoff_ts,
                    period.basis_generation,
                    json.dumps(metrics, ensure_ascii=False, sort_keys=True),
                    int(time.time()),
                ),
            )

    def get_sealed_period(
        self, cohort_id: str, period_id: str
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM sealed_periods
                WHERE cohort_id = ? AND period_id = ?
                """,
                (cohort_id, period_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "cohort_id": str(row["cohort_id"]),
            "period_id": str(row["period_id"]),
            "cutoff_ts": int(row["cutoff_ts"]),
            "seal_generation": int(row["seal_generation"]),
            "metrics": json.loads(str(row["metrics_json"])),
            "sealed_ts": int(row["sealed_ts"]),
        }

    def list_sealed_periods(self, cohort_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sealed_periods WHERE cohort_id = ? ORDER BY period_id ASC",
                (cohort_id,),
            ).fetchall()
        return [
            {
                "cohort_id": str(r["cohort_id"]),
                "period_id": str(r["period_id"]),
                "cutoff_ts": int(r["cutoff_ts"]),
                "seal_generation": int(r["seal_generation"]),
                "metrics": json.loads(str(r["metrics_json"])),
                "sealed_ts": int(r["sealed_ts"]),
            }
            for r in rows
        ]

    # --------------------------------------------------------------- replay runs

    def save_replay_run(
        self, run_id: str, cohort_id: str, generation: int, verdict: str, report: dict[str, Any]
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO replay_runs (
                    run_id, cohort_id, basis_generation, verdict, report_json, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    cohort_id,
                    generation,
                    verdict,
                    json.dumps(report, ensure_ascii=False, sort_keys=True),
                    int(time.time()),
                ),
            )

    def list_replay_runs(self, cohort_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if cohort_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM replay_runs ORDER BY created_ts DESC, rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM replay_runs WHERE cohort_id = ?
                    ORDER BY created_ts DESC, rowid DESC LIMIT ?
                    """,
                    (cohort_id, limit),
                ).fetchall()
        return [dict(r) for r in rows]
