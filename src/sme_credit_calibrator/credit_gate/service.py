from __future__ import annotations

from dataclasses import replace
import hashlib
import time

from sme_credit_calibrator.app_collector import ApplicationRecord, FinancialState
from sme_credit_calibrator.cohort_psi import CohortDriftReport, DriftSeverity
from sme_credit_calibrator.credit_gate.contracts import (
    DecisionStatus,
    GatePolicyConfig,
    PolicyErrorCode,
    PolicyOutcomeSummary,
    UnderwritingDecision,
    UnderwritingVerdict,
)
from sme_credit_calibrator.pd_calibrator import CalibratedPdResult, OodTag


class CreditGateArbiter:
    """Version-bound underwriting arbiter balancing drift holdback and thin-file SME access."""

    def __init__(self, policy: GatePolicyConfig | None = None) -> None:
        cfg = policy or GatePolicyConfig()
        cfg.validate()
        self._policy = cfg
        self._total_evaluated: int = 0
        self._verdict_counts: dict[str, int] = {v.value: 0 for v in UnderwritingVerdict}
        self._thin_file_total: int = 0
        self._thin_file_approved: int = 0
        self._cohort_thin_total: dict[str, int] = {}
        self._cohort_thin_approved: dict[str, int] = {}

    @property
    def policy(self) -> GatePolicyConfig:
        return self._policy

    def bind_version(
        self,
        policy: GatePolicyConfig,
        *,
        reset_counters: bool = False,
    ) -> None:
        policy.validate()
        self._policy = policy
        if reset_counters:
            self._total_evaluated = 0
            self._verdict_counts = {v.value: 0 for v in UnderwritingVerdict}
            self._thin_file_total = 0
            self._thin_file_approved = 0
            self._cohort_thin_total.clear()
            self._cohort_thin_approved.clear()

    @staticmethod
    def build_decision_id(
        application_id: str,
        scorecard_version: str,
        scorecard_revision: int,
    ) -> str:
        raw = f"{application_id}:{scorecard_version}:{scorecard_revision}".encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()[:16]
        return f"DEC-{digest}"

    def _verify_version_alignment(
        self,
        calibrated: CalibratedPdResult,
        drift_report: CohortDriftReport,
    ) -> None:
        if (
            calibrated.scorecard_version != self._policy.version_id
            or calibrated.scorecard_revision != self._policy.revision
        ):
            raise ValueError(
                f"{PolicyErrorCode.VERSION_MISMATCH.value}: calibrated="
                f"{calibrated.scorecard_version}@r{calibrated.scorecard_revision} "
                f"policy={self._policy.version_id}@r{self._policy.revision}"
            )
        if (
            drift_report.scorecard_version != self._policy.version_id
            or drift_report.scorecard_revision != self._policy.revision
        ):
            raise ValueError(
                f"{PolicyErrorCode.VERSION_MISMATCH.value}: drift="
                f"{drift_report.scorecard_version}@r{drift_report.scorecard_revision} "
                f"policy={self._policy.version_id}@r{self._policy.revision}"
            )

    def _current_cohort_thin_rate(self, cohort_id: str) -> float:
        total = self._cohort_thin_total.get(cohort_id, 0)
        if total == 0:
            return 1.0
        return self._cohort_thin_approved.get(cohort_id, 0) / total

    def evaluate(
        self,
        record: ApplicationRecord,
        calibrated: CalibratedPdResult,
        drift_report: CohortDriftReport,
        *,
        decided_ts: int | None = None,
    ) -> UnderwritingDecision:
        self._verify_version_alignment(calibrated, drift_report)

        reasons: list[str] = []
        pd_val = calibrated.calibrated_pd
        severity = drift_report.severity
        is_thin = record.thin_file

        if record.financial_state == FinancialState.MISSING_FINANCIAL:
            reasons.append("TRI_STATE_MISSING_FINANCIAL")
        elif record.financial_state == FinancialState.ZERO_LIABILITY:
            reasons.append("TRI_STATE_ZERO_LIABILITY")
        elif record.financial_state == FinancialState.WRITEOFF_ANOMALY:
            reasons.append("TRI_STATE_WRITEOFF_ANOMALY")

        if calibrated.is_ood:
            for tag in calibrated.ood_tags:
                if tag != OodTag.IN_DISTRIBUTION:
                    reasons.append(tag.value)

        if drift_report.all_non_default_window and drift_report.recent_count > 0:
            reasons.append("ALL_NON_DEFAULT_WINDOW_OBSERVED")

        verdict: UnderwritingVerdict
        if record.financial_state == FinancialState.WRITEOFF_ANOMALY or pd_val >= self._policy.manual_review_pd_cutoff:
            verdict = UnderwritingVerdict.DECLINE
            if pd_val >= self._policy.manual_review_pd_cutoff:
                reasons.append("PD_ABOVE_DECLINE_CUTOFF")
        elif severity == DriftSeverity.HOLD:
            verdict = self._resolve_under_drift_hold(record, calibrated, reasons)
        elif calibrated.is_ood:
            verdict = UnderwritingVerdict.MANUAL_REVIEW
            reasons.append("OOD_ESCALATED_TO_REVIEW")
        elif is_thin:
            verdict = self._resolve_thin_file(pd_val, severity, reasons)
        else:
            verdict = self._resolve_standard_borrower(pd_val, severity, reasons)

        ts = int(time.time()) if decided_ts is None else int(decided_ts)
        decision = UnderwritingDecision(
            decision_id=self.build_decision_id(
                record.application_id,
                self._policy.version_id,
                self._policy.revision,
            ),
            application_id=record.application_id,
            cohort_id=record.cohort_id,
            scorecard_version=self._policy.version_id,
            scorecard_revision=self._policy.revision,
            calibrated_pd=pd_val,
            verdict=verdict,
            status=DecisionStatus.ACTIVE,
            drift_severity=severity.value,
            psi_value=drift_report.psi_value,
            thin_file=is_thin,
            is_ood=calibrated.is_ood,
            reason_codes=tuple(reasons),
            decided_ts=ts,
        )
        self._record_counters(decision)
        return decision

    def _resolve_under_drift_hold(
        self,
        record: ApplicationRecord,
        calibrated: CalibratedPdResult,
        reasons: list[str],
    ) -> UnderwritingVerdict:
        reasons.append("COHORT_PSI_HOLD_ACTIVE")
        pd_val = calibrated.calibrated_pd
        if record.thin_file and not calibrated.is_ood:
            if pd_val <= self._policy.thin_file_drift_carveout_pd:
                cohort_rate = self._current_cohort_thin_rate(record.cohort_id)
                if (
                    pd_val <= self._policy.thin_file_drift_carveout_pd * 0.8
                    and cohort_rate < self._policy.thin_file_min_approval_floor
                ):
                    reasons.append("THIN_FILE_PRIME_CARVEOUT_APPROVE")
                    return UnderwritingVerdict.APPROVE
                reasons.append("THIN_FILE_PRIME_CARVEOUT_REVIEW")
                return UnderwritingVerdict.MANUAL_REVIEW
        return UnderwritingVerdict.DRIFT_HOLD

    def _resolve_thin_file(
        self,
        pd_val: float,
        severity: DriftSeverity,
        reasons: list[str],
    ) -> UnderwritingVerdict:
        reasons.append("THIN_FILE_POLICY_TRACK")
        if severity == DriftSeverity.WARN:
            reasons.append("COHORT_PSI_WARN")
            if self._policy.allow_thin_file_under_warn and pd_val <= self._policy.approve_pd_cutoff:
                reasons.append("THIN_FILE_PRESERVED_UNDER_WARN")
                return UnderwritingVerdict.APPROVE
            return UnderwritingVerdict.MANUAL_REVIEW
        if pd_val <= self._policy.thin_file_pd_cutoff:
            reasons.append("PD_WITHIN_THIN_FILE_APPROVE_BAND")
            return UnderwritingVerdict.APPROVE
        reasons.append("PD_IN_MANUAL_REVIEW_BAND")
        return UnderwritingVerdict.MANUAL_REVIEW

    def _resolve_standard_borrower(
        self,
        pd_val: float,
        severity: DriftSeverity,
        reasons: list[str],
    ) -> UnderwritingVerdict:
        if severity == DriftSeverity.WARN:
            reasons.append("COHORT_PSI_WARN")
            if pd_val <= self._policy.approve_pd_cutoff * 0.85:
                reasons.append("PD_WITHIN_TIGHTENED_WARN_BAND")
                return UnderwritingVerdict.APPROVE
            reasons.append("WARN_ESCALATED_TO_REVIEW")
            return UnderwritingVerdict.MANUAL_REVIEW
        if pd_val <= self._policy.approve_pd_cutoff:
            reasons.append("PD_WITHIN_APPROVE_BAND")
            return UnderwritingVerdict.APPROVE
        reasons.append("PD_IN_MANUAL_REVIEW_BAND")
        return UnderwritingVerdict.MANUAL_REVIEW

    def _record_counters(self, decision: UnderwritingDecision) -> None:
        self._total_evaluated += 1
        self._verdict_counts[decision.verdict.value] = (
            self._verdict_counts.get(decision.verdict.value, 0) + 1
        )
        if decision.thin_file:
            self._thin_file_total += 1
            self._cohort_thin_total[decision.cohort_id] = (
                self._cohort_thin_total.get(decision.cohort_id, 0) + 1
            )
            if decision.verdict == UnderwritingVerdict.APPROVE:
                self._thin_file_approved += 1
                self._cohort_thin_approved[decision.cohort_id] = (
                    self._cohort_thin_approved.get(decision.cohort_id, 0) + 1
                )

    @staticmethod
    def supersede_decision(
        decision: UnderwritingDecision,
        *,
        status: DecisionStatus = DecisionStatus.SUPERSEDED_STALE,
        reason: str = "SCORECARD_VERSION_ROLLBACK",
    ) -> UnderwritingDecision:
        reasons = tuple([*decision.reason_codes, reason])
        return replace(decision, status=status, reason_codes=reasons)

    def summary(self) -> PolicyOutcomeSummary:
        thin_rate = (
            self._thin_file_approved / self._thin_file_total
            if self._thin_file_total > 0
            else 0.0
        )
        return PolicyOutcomeSummary(
            scorecard_version=self._policy.version_id,
            scorecard_revision=self._policy.revision,
            total_evaluated=self._total_evaluated,
            verdict_counts=dict(self._verdict_counts),
            thin_file_total=self._thin_file_total,
            thin_file_approved=self._thin_file_approved,
            thin_file_approval_rate=thin_rate,
            drift_held_count=self._verdict_counts.get(UnderwritingVerdict.DRIFT_HOLD.value, 0),
        )
