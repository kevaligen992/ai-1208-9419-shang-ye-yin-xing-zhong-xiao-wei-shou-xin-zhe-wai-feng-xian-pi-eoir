from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Sequence

from sme_credit_calibrator.credit_gate import (
    DecisionStatus,
    UnderwritingDecision,
    UnderwritingVerdict,
)
from sme_credit_calibrator.underwrite_db.contracts import (
    AuditEvent,
    RevisionConflictError,
    RollbackResult,
    ScorecardVersion,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scorecard_versions (
    version_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL,
    calibration_slope REAL NOT NULL,
    calibration_intercept REAL NOT NULL,
    approve_pd_cutoff REAL NOT NULL,
    manual_review_pd_cutoff REAL NOT NULL,
    thin_file_pd_cutoff REAL NOT NULL,
    drift_warn_psi REAL NOT NULL,
    drift_hold_psi REAL NOT NULL,
    ood_z_threshold REAL NOT NULL,
    propensity_floor REAL NOT NULL,
    propensity_ceiling REAL NOT NULL,
    industry_prior_weight REAL NOT NULL,
    fx_json TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_ts INTEGER NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS active_pointer (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    active_version_id TEXT NOT NULL,
    global_revision INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS underwriting_decisions (
    decision_id TEXT PRIMARY KEY,
    application_id TEXT NOT NULL,
    cohort_id TEXT NOT NULL,
    scorecard_version TEXT NOT NULL,
    scorecard_revision INTEGER NOT NULL,
    calibrated_pd REAL NOT NULL,
    verdict TEXT NOT NULL,
    status TEXT NOT NULL,
    drift_severity TEXT NOT NULL,
    psi_value REAL NOT NULL,
    thin_file INTEGER NOT NULL,
    is_ood INTEGER NOT NULL,
    reason_codes_json TEXT NOT NULL,
    decided_ts INTEGER NOT NULL,
    UNIQUE(application_id, scorecard_version, scorecard_revision)
);

CREATE INDEX IF NOT EXISTS idx_decisions_cohort
    ON underwriting_decisions (cohort_id, decided_ts DESC);

CREATE INDEX IF NOT EXISTS idx_decisions_version_status
    ON underwriting_decisions (scorecard_version, status);

CREATE TABLE IF NOT EXISTS audit_trail (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    scorecard_version TEXT NOT NULL,
    revision INTEGER NOT NULL,
    affected_decisions INTEGER NOT NULL,
    detail TEXT NOT NULL,
    created_ts INTEGER NOT NULL
);
"""


class UnderwriteStore:
    """SQLite WAL persistence for versioned scorecards, idempotent decisions, and rollbacks."""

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
        self._configure_wal()
        self._init_schema()

    def _configure_wal(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(_SCHEMA_SQL)

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row is not None else "unknown"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_scorecard(row: sqlite3.Row) -> ScorecardVersion:
        return ScorecardVersion(
            version_id=str(row["version_id"]),
            revision=int(row["revision"]),
            calibration_slope=float(row["calibration_slope"]),
            calibration_intercept=float(row["calibration_intercept"]),
            approve_pd_cutoff=float(row["approve_pd_cutoff"]),
            manual_review_pd_cutoff=float(row["manual_review_pd_cutoff"]),
            thin_file_pd_cutoff=float(row["thin_file_pd_cutoff"]),
            drift_warn_psi=float(row["drift_warn_psi"]),
            drift_hold_psi=float(row["drift_hold_psi"]),
            ood_z_threshold=float(row["ood_z_threshold"]),
            propensity_floor=float(row["propensity_floor"]),
            propensity_ceiling=float(row["propensity_ceiling"]),
            industry_prior_weight=float(row["industry_prior_weight"]),
            fx_to_cny_yuan=dict(json.loads(str(row["fx_json"]))),
            is_active=bool(row["is_active"]),
            created_ts=int(row["created_ts"]),
            notes=str(row["notes"]),
        )

    @staticmethod
    def _row_to_decision(row: sqlite3.Row) -> UnderwritingDecision:
        return UnderwritingDecision(
            decision_id=str(row["decision_id"]),
            application_id=str(row["application_id"]),
            cohort_id=str(row["cohort_id"]),
            scorecard_version=str(row["scorecard_version"]),
            scorecard_revision=int(row["scorecard_revision"]),
            calibrated_pd=float(row["calibrated_pd"]),
            verdict=UnderwritingVerdict(str(row["verdict"])),
            status=DecisionStatus(str(row["status"])),
            drift_severity=str(row["drift_severity"]),
            psi_value=float(row["psi_value"]),
            thin_file=bool(row["thin_file"]),
            is_ood=bool(row["is_ood"]),
            reason_codes=tuple(json.loads(str(row["reason_codes_json"]))),
            decided_ts=int(row["decided_ts"]),
        )

    def ensure_default_scorecard(self, scorecard: ScorecardVersion) -> ScorecardVersion:
        scorecard.validate()
        with self._lock:
            existing = self._conn.execute(
                "SELECT active_version_id, global_revision FROM active_pointer WHERE id = 1"
            ).fetchone()
            if existing is not None:
                return self.get_active_scorecard()

            now_ts = scorecard.created_ts or int(time.time())
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO scorecard_versions (
                        version_id, revision, calibration_slope, calibration_intercept,
                        approve_pd_cutoff, manual_review_pd_cutoff, thin_file_pd_cutoff,
                        drift_warn_psi, drift_hold_psi, ood_z_threshold,
                        propensity_floor, propensity_ceiling, industry_prior_weight,
                        fx_json, is_active, created_ts, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        scorecard.version_id,
                        1,
                        scorecard.calibration_slope,
                        scorecard.calibration_intercept,
                        scorecard.approve_pd_cutoff,
                        scorecard.manual_review_pd_cutoff,
                        scorecard.thin_file_pd_cutoff,
                        scorecard.drift_warn_psi,
                        scorecard.drift_hold_psi,
                        scorecard.ood_z_threshold,
                        scorecard.propensity_floor,
                        scorecard.propensity_ceiling,
                        scorecard.industry_prior_weight,
                        json.dumps(scorecard.fx_to_cny_yuan, sort_keys=True),
                        now_ts,
                        scorecard.notes or "bootstrap_default",
                    ),
                )
                self._conn.execute(
                    "INSERT INTO active_pointer (id, active_version_id, global_revision) VALUES (1, ?, 1)",
                    (scorecard.version_id,),
                )
                self._conn.execute(
                    """
                    INSERT INTO audit_trail (
                        event_type, scorecard_version, revision, affected_decisions, detail, created_ts
                    ) VALUES ('SCORECARD_BOOTSTRAP', ?, 1, 0, ?, ?)
                    """,
                    (scorecard.version_id, "initialized default scorecard", now_ts),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_active_scorecard()

    def get_active_scorecard(self) -> ScorecardVersion:
        with self._lock:
            ptr = self._conn.execute(
                "SELECT active_version_id, global_revision FROM active_pointer WHERE id = 1"
            ).fetchone()
            if ptr is None:
                raise LookupError("no active scorecard initialized")
            row = self._conn.execute(
                "SELECT * FROM scorecard_versions WHERE version_id = ?",
                (str(ptr["active_version_id"]),),
            ).fetchone()
            if row is None:
                raise LookupError(f"active version {ptr['active_version_id']} missing")
            sc = self._row_to_scorecard(row)
            return ScorecardVersion(
                version_id=sc.version_id,
                revision=int(ptr["global_revision"]),
                calibration_slope=sc.calibration_slope,
                calibration_intercept=sc.calibration_intercept,
                approve_pd_cutoff=sc.approve_pd_cutoff,
                manual_review_pd_cutoff=sc.manual_review_pd_cutoff,
                thin_file_pd_cutoff=sc.thin_file_pd_cutoff,
                drift_warn_psi=sc.drift_warn_psi,
                drift_hold_psi=sc.drift_hold_psi,
                ood_z_threshold=sc.ood_z_threshold,
                propensity_floor=sc.propensity_floor,
                propensity_ceiling=sc.propensity_ceiling,
                industry_prior_weight=sc.industry_prior_weight,
                fx_to_cny_yuan=sc.fx_to_cny_yuan,
                is_active=True,
                created_ts=sc.created_ts,
                notes=sc.notes,
            )

    def get_scorecard(self, version_id: str) -> ScorecardVersion | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM scorecard_versions WHERE version_id = ?",
                (version_id,),
            ).fetchone()
            return None if row is None else self._row_to_scorecard(row)

    def list_scorecards(self) -> list[ScorecardVersion]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM scorecard_versions ORDER BY revision ASC, created_ts ASC"
            ).fetchall()
            return [self._row_to_scorecard(r) for r in rows]

    def publish_scorecard(
        self,
        scorecard: ScorecardVersion,
        *,
        expected_revision: int,
    ) -> ScorecardVersion:
        scorecard.validate()
        now_ts = scorecard.created_ts or int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                ptr = self._conn.execute(
                    "SELECT active_version_id, global_revision FROM active_pointer WHERE id = 1"
                ).fetchone()
                if ptr is None:
                    raise LookupError("active pointer not initialized")
                actual_rev = int(ptr["global_revision"])
                if actual_rev != expected_revision:
                    raise RevisionConflictError(expected_revision, actual_rev)

                next_rev = actual_rev + 1
                self._conn.execute("UPDATE scorecard_versions SET is_active = 0")
                self._conn.execute(
                    """
                    INSERT INTO scorecard_versions (
                        version_id, revision, calibration_slope, calibration_intercept,
                        approve_pd_cutoff, manual_review_pd_cutoff, thin_file_pd_cutoff,
                        drift_warn_psi, drift_hold_psi, ood_z_threshold,
                        propensity_floor, propensity_ceiling, industry_prior_weight,
                        fx_json, is_active, created_ts, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        scorecard.version_id,
                        next_rev,
                        scorecard.calibration_slope,
                        scorecard.calibration_intercept,
                        scorecard.approve_pd_cutoff,
                        scorecard.manual_review_pd_cutoff,
                        scorecard.thin_file_pd_cutoff,
                        scorecard.drift_warn_psi,
                        scorecard.drift_hold_psi,
                        scorecard.ood_z_threshold,
                        scorecard.propensity_floor,
                        scorecard.propensity_ceiling,
                        scorecard.industry_prior_weight,
                        json.dumps(scorecard.fx_to_cny_yuan, sort_keys=True),
                        now_ts,
                        scorecard.notes,
                    ),
                )
                cur = self._conn.execute(
                    """
                    UPDATE active_pointer
                    SET active_version_id = ?, global_revision = ?
                    WHERE id = 1 AND global_revision = ?
                    """,
                    (scorecard.version_id, next_rev, expected_revision),
                )
                if cur.rowcount != 1:
                    raise RevisionConflictError(expected_revision, actual_rev)

                self._conn.execute(
                    """
                    INSERT INTO audit_trail (
                        event_type, scorecard_version, revision, affected_decisions, detail, created_ts
                    ) VALUES ('SCORECARD_PUBLISHED', ?, ?, 0, ?, ?)
                    """,
                    (
                        scorecard.version_id,
                        next_rev,
                        scorecard.notes or f"published {scorecard.version_id}",
                        now_ts,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_active_scorecard()

    def rollback_to_version(
        self,
        target_version_id: str,
        *,
        expected_revision: int,
        reason: str = "scorecard_rollback",
    ) -> RollbackResult:
        now_ts = int(time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                ptr = self._conn.execute(
                    "SELECT active_version_id, global_revision FROM active_pointer WHERE id = 1"
                ).fetchone()
                if ptr is None:
                    raise LookupError("active pointer not initialized")
                actual_rev = int(ptr["global_revision"])
                prev_version = str(ptr["active_version_id"])
                if actual_rev != expected_revision:
                    raise RevisionConflictError(expected_revision, actual_rev)
                if prev_version == target_version_id:
                    raise ValueError(f"target_version_id {target_version_id} is already active")

                target_row = self._conn.execute(
                    "SELECT version_id FROM scorecard_versions WHERE version_id = ?",
                    (target_version_id,),
                ).fetchone()
                if target_row is None:
                    raise LookupError(f"scorecard version not found: {target_version_id}")

                next_rev = actual_rev + 1
                self._conn.execute("UPDATE scorecard_versions SET is_active = 0")
                self._conn.execute(
                    "UPDATE scorecard_versions SET is_active = 1, revision = ? WHERE version_id = ?",
                    (next_rev, target_version_id),
                )
                self._conn.execute(
                    """
                    UPDATE active_pointer
                    SET active_version_id = ?, global_revision = ?
                    WHERE id = 1 AND global_revision = ?
                    """,
                    (target_version_id, next_rev, expected_revision),
                )

                cur = self._conn.execute(
                    """
                    UPDATE underwriting_decisions
                    SET status = ?
                    WHERE scorecard_version = ? AND status = ?
                    """,
                    (
                        DecisionStatus.SUPERSEDED_STALE.value,
                        prev_version,
                        DecisionStatus.ACTIVE.value,
                    ),
                )
                superseded_count = cur.rowcount

                audit_cur = self._conn.execute(
                    """
                    INSERT INTO audit_trail (
                        event_type, scorecard_version, revision, affected_decisions, detail, created_ts
                    ) VALUES ('SCORECARD_ROLLBACK', ?, ?, ?, ?, ?)
                    """,
                    (
                        target_version_id,
                        next_rev,
                        superseded_count,
                        f"rollback from {prev_version} to {target_version_id}: {reason}",
                        now_ts,
                    ),
                )
                audit_id = int(audit_cur.lastrowid or 0)
                self._conn.execute("COMMIT")
                return RollbackResult(
                    previous_version=prev_version,
                    active_version=target_version_id,
                    active_revision=next_rev,
                    superseded_count=superseded_count,
                    audit_event_id=audit_id,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def quarantine_restated_decisions(
        self,
        cohort_id: str,
        application_ids: Sequence[str],
        *,
        reason: str = "chargeoff_restatement",
    ) -> int:
        if not application_ids:
            return 0
        now_ts = int(time.time())
        unique_ids = list(dict.fromkeys(str(app_id) for app_id in application_ids))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                ptr = self._conn.execute(
                    "SELECT active_version_id, global_revision FROM active_pointer WHERE id = 1"
                ).fetchone()
                active_ver = str(ptr["active_version_id"]) if ptr else "unknown"
                active_rev = int(ptr["global_revision"]) if ptr else 0

                placeholders = ",".join("?" for _ in unique_ids)
                # Only ACTIVE / stale decisions are transitioned; already
                # quarantined rows are untouched so a retried correction batch
                # has exactly-once quarantine effect.
                cur = self._conn.execute(
                    f"""
                    UPDATE underwriting_decisions
                    SET status = ?
                    WHERE cohort_id = ? AND application_id IN ({placeholders})
                      AND status != ?
                    """,
                    [
                        DecisionStatus.QUARANTINED_RESTATEMENT.value,
                        cohort_id,
                        *unique_ids,
                        DecisionStatus.QUARANTINED_RESTATEMENT.value,
                    ],
                )
                affected = cur.rowcount
                if affected > 0:
                    self._conn.execute(
                        """
                        INSERT INTO audit_trail (
                            event_type, scorecard_version, revision, affected_decisions, detail, created_ts
                        ) VALUES ('CHARGEOFF_RESTATEMENT', ?, ?, ?, ?, ?)
                        """,
                        (active_ver, active_rev, affected, f"cohort={cohort_id}: {reason}", now_ts),
                    )
                self._conn.execute("COMMIT")
                return affected
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def save_decision_idempotent(
        self,
        decision: UnderwritingDecision,
    ) -> tuple[UnderwritingDecision, bool]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    """
                    SELECT * FROM underwriting_decisions
                    WHERE application_id = ? AND scorecard_version = ? AND scorecard_revision = ?
                    """,
                    (
                        decision.application_id,
                        decision.scorecard_version,
                        decision.scorecard_revision,
                    ),
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return self._row_to_decision(existing), False

                self._conn.execute(
                    """
                    INSERT INTO underwriting_decisions (
                        decision_id, application_id, cohort_id, scorecard_version,
                        scorecard_revision, calibrated_pd, verdict, status,
                        drift_severity, psi_value, thin_file, is_ood,
                        reason_codes_json, decided_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        decision.decision_id,
                        decision.application_id,
                        decision.cohort_id,
                        decision.scorecard_version,
                        decision.scorecard_revision,
                        decision.calibrated_pd,
                        decision.verdict.value,
                        decision.status.value,
                        decision.drift_severity,
                        decision.psi_value,
                        1 if decision.thin_file else 0,
                        1 if decision.is_ood else 0,
                        json.dumps(list(decision.reason_codes)),
                        decision.decided_ts,
                    ),
                )
                self._conn.execute("COMMIT")
                return decision, True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_decisions(
        self,
        cohort_id: str,
        *,
        include_stale: bool = True,
        limit: int = 200,
    ) -> list[UnderwritingDecision]:
        with self._lock:
            if include_stale:
                rows = self._conn.execute(
                    """
                    SELECT * FROM underwriting_decisions
                    WHERE cohort_id = ?
                    ORDER BY decided_ts DESC, decision_id ASC
                    LIMIT ?
                    """,
                    (cohort_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM underwriting_decisions
                    WHERE cohort_id = ? AND status = ?
                    ORDER BY decided_ts DESC, decision_id ASC
                    LIMIT ?
                    """,
                    (cohort_id, DecisionStatus.ACTIVE.value, limit),
                ).fetchall()
            return [self._row_to_decision(r) for r in rows]

    def get_latest_decision_pd(self, application_id: str) -> float | None:
        """Return the most recently persisted calibrated PD for an application."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT calibrated_pd FROM underwriting_decisions
                WHERE application_id = ?
                ORDER BY decided_ts DESC, rowid DESC
                LIMIT 1
                """,
                (application_id,),
            ).fetchone()
        return None if row is None else float(row["calibrated_pd"])

    def list_audit_events(self, limit: int = 100) -> list[AuditEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_trail ORDER BY event_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [
                AuditEvent(
                    event_id=int(r["event_id"]),
                    event_type=str(r["event_type"]),
                    scorecard_version=str(r["scorecard_version"]),
                    revision=int(r["revision"]),
                    affected_decisions=int(r["affected_decisions"]),
                    detail=str(r["detail"]),
                    created_ts=int(r["created_ts"]),
                )
                for r in rows
            ]
