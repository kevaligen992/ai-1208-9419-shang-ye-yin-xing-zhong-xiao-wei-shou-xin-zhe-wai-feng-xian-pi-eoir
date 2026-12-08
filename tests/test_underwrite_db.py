from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from sme_credit_calibrator.credit_gate import (
    DecisionStatus,
    UnderwritingDecision,
    UnderwritingVerdict,
)
from sme_credit_calibrator.feature_aligner import DEFAULT_FX_TO_CNY_YUAN
from sme_credit_calibrator.underwrite_db import (
    RevisionConflictError,
    ScorecardVersion,
    UnderwriteStore,
)


def _scorecard(version_id: str, slope: float = 0.92, revision: int = 1) -> ScorecardVersion:
    return ScorecardVersion(
        version_id=version_id,
        revision=revision,
        calibration_slope=slope,
        calibration_intercept=-0.35,
        approve_pd_cutoff=0.045,
        manual_review_pd_cutoff=0.11,
        thin_file_pd_cutoff=0.058,
        drift_warn_psi=0.12,
        drift_hold_psi=0.25,
        ood_z_threshold=4.2,
        propensity_floor=0.08,
        propensity_ceiling=0.98,
        industry_prior_weight=12.0,
        fx_to_cny_yuan=dict(DEFAULT_FX_TO_CNY_YUAN),
        notes=f"notes for {version_id}",
    )


def _decision(
    app_id: str,
    version_id: str,
    revision: int,
    *,
    cohort_id: str = "cohort_db",
    verdict: UnderwritingVerdict = UnderwritingVerdict.APPROVE,
) -> UnderwritingDecision:
    return UnderwritingDecision(
        decision_id=f"DEC-{app_id}-{version_id}-{revision}",
        application_id=app_id,
        cohort_id=cohort_id,
        scorecard_version=version_id,
        scorecard_revision=revision,
        calibrated_pd=0.028,
        verdict=verdict,
        status=DecisionStatus.ACTIVE,
        drift_severity="NORMAL",
        psi_value=0.04,
        thin_file=False,
        is_ood=False,
        reason_codes=("PD_WITHIN_APPROVE_BAND",),
        decided_ts=1730419500,
    )


class TestUnderwriteDb(unittest.TestCase):
    def test_sqlite_wal_mode_enabled_and_bootstrap_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = UnderwriteStore(Path(tmp) / "test.db")
            try:
                self.assertEqual(store.journal_mode(), "wal")
                v1 = store.ensure_default_scorecard(_scorecard("sc_v1"))
                v1_again = store.ensure_default_scorecard(_scorecard("sc_other"))
                self.assertEqual(v1.version_id, "sc_v1")
                self.assertEqual(v1_again.version_id, "sc_v1")
                self.assertEqual(v1_again.revision, 1)
            finally:
                store.close()

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = UnderwriteStore(Path(tmp) / "lock.db")
            try:
                store.ensure_default_scorecard(_scorecard("sc_v1"))
                v2 = store.publish_scorecard(_scorecard("sc_v2", slope=0.95), expected_revision=1)
                self.assertEqual(v2.revision, 2)

                with self.assertRaises(RevisionConflictError) as ctx:
                    store.publish_scorecard(_scorecard("sc_v3"), expected_revision=1)
                self.assertEqual(ctx.exception.expected_revision, 1)
                self.assertEqual(ctx.exception.actual_revision, 2)
            finally:
                store.close()

    def test_idempotent_decision_save_prevents_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = UnderwriteStore(Path(tmp) / "idemp.db")
            try:
                store.ensure_default_scorecard(_scorecard("sc_v1"))
                dec = _decision("APP-1", "sc_v1", 1)
                saved1, created1 = store.save_decision_idempotent(dec)
                saved2, created2 = store.save_decision_idempotent(dec)
                self.assertTrue(created1)
                self.assertFalse(created2)
                self.assertEqual(saved1.decision_id, saved2.decision_id)
                self.assertEqual(len(store.list_decisions("cohort_db")), 1)
            finally:
                store.close()

    def test_rollback_supersedes_invalidated_version_decisions_and_logs_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = UnderwriteStore(Path(tmp) / "rollback.db")
            try:
                store.ensure_default_scorecard(_scorecard("sc_v1"))
                store.save_decision_idempotent(_decision("APP-V1", "sc_v1", 1))
                v2 = store.publish_scorecard(_scorecard("sc_v2", slope=1.05), expected_revision=1)
                store.save_decision_idempotent(_decision("APP-V2-A", "sc_v2", v2.revision))
                store.save_decision_idempotent(_decision("APP-V2-B", "sc_v2", v2.revision))

                rb = store.rollback_to_version("sc_v1", expected_revision=v2.revision, reason="bad_slope")
                self.assertEqual(rb.previous_version, "sc_v2")
                self.assertEqual(rb.active_version, "sc_v1")
                self.assertEqual(rb.active_revision, 3)
                self.assertEqual(rb.superseded_count, 2)

                active_only = store.list_decisions("cohort_db", include_stale=False)
                self.assertEqual([d.application_id for d in active_only], ["APP-V1"])

                all_decs = {d.application_id: d for d in store.list_decisions("cohort_db", include_stale=True)}
                self.assertEqual(all_decs["APP-V2-A"].status, DecisionStatus.SUPERSEDED_STALE)
                self.assertEqual(all_decs["APP-V2-B"].status, DecisionStatus.SUPERSEDED_STALE)

                audits = store.list_audit_events()
                self.assertEqual(audits[0].event_type, "SCORECARD_ROLLBACK")
                self.assertEqual(audits[0].affected_decisions, 2)
            finally:
                store.close()

    def test_chargeoff_restatement_quarantines_target_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = UnderwriteStore(Path(tmp) / "restate.db")
            try:
                store.ensure_default_scorecard(_scorecard("sc_v1"))
                store.save_decision_idempotent(_decision("APP-Q1", "sc_v1", 1))
                store.save_decision_idempotent(_decision("APP-Q2", "sc_v1", 1))
                affected = store.quarantine_restated_decisions("cohort_db", ["APP-Q1"], reason="audit_writeoff")
                self.assertEqual(affected, 1)
                by_id = {d.application_id: d for d in store.list_decisions("cohort_db")}
                self.assertEqual(by_id["APP-Q1"].status, DecisionStatus.QUARANTINED_RESTATEMENT)
                self.assertEqual(by_id["APP-Q2"].status, DecisionStatus.ACTIVE)
            finally:
                store.close()

    def test_persistence_survives_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "persist.db"
            s1 = UnderwriteStore(db_file)
            s1.ensure_default_scorecard(_scorecard("sc_v1"))
            v2 = s1.publish_scorecard(_scorecard("sc_v2", slope=0.88), expected_revision=1)
            s1.save_decision_idempotent(_decision("APP-P1", "sc_v2", v2.revision))
            s1.close()

            s2 = UnderwriteStore(db_file)
            try:
                active = s2.get_active_scorecard()
                self.assertEqual(active.version_id, "sc_v2")
                self.assertEqual(active.revision, 2)
                self.assertEqual(len(s2.list_decisions("cohort_db")), 1)
            finally:
                s2.close()


if __name__ == "__main__":
    unittest.main()
