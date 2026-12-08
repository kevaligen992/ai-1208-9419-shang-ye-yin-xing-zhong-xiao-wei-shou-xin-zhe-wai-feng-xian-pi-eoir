"""Correction-aware current-period calibration board.

Unlike the append-only online metrics in :mod:`pd_calibrator` and
:mod:`ipw_debiaser`, the board is keyed by application id:

* every ingested application registers its baseline fact (including unlabeled
  ones);
* when a write-off correction arrives (possibly for an application already
  evicted from the bounded collector buffer, or revising an earlier label), the
  previous contribution is reversed and the latest fact is applied exactly once
  per durable event key.

It exposes the two operational views the restatement requirement calls for:

* ``cohort_default_rate`` - current observed default rate per borrower cohort;
* ``industry_calibration`` - raw / IPW / shrinkage industry default rates and
  the corresponding logit adjustment used by the scorecard calibration.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Sequence

from sme_credit_calibrator.replay.contracts import CorrectionEvent

_PROB_CLIP_EPS = 1e-6
_DEFAULT_PRIOR_RATE = 0.045
_DEFAULT_PRIOR_WEIGHT = 12.0


@dataclass
class _BoardFact:
    application_id: str
    cohort_id: str
    industry: str
    label: bool | None  # None = intake fact without an observed outcome yet
    outcome_ts: int | None
    is_writeoff: bool
    seq: int
    event_key: str
    propensity: float | None = None
    raw_logit: float | None = None
    calibrated_pd: float | None = None


@dataclass
class _CohortAgg:
    total_facts: int = 0
    labeled_count: int = 0
    default_count: int = 0
    pd_sum: float = 0.0
    brier_sum: float = 0.0

    def add(self, fact: _BoardFact, pd_value: float | None) -> None:
        self.total_facts += 1
        if fact.label is None:
            return
        y = 1.0 if fact.label else 0.0
        self.labeled_count += 1
        self.default_count += int(fact.label)
        if pd_value is not None and math.isfinite(pd_value):
            self.pd_sum += pd_value
            self.brier_sum += (pd_value - y) ** 2

    def subtract(self, fact: _BoardFact, pd_value: float | None) -> None:
        self.total_facts = max(0, self.total_facts - 1)
        if fact.label is None:
            return
        y = 1.0 if fact.label else 0.0
        self.labeled_count = max(0, self.labeled_count - 1)
        self.default_count = max(0, self.default_count - int(fact.label))
        if pd_value is not None and math.isfinite(pd_value):
            self.pd_sum -= pd_value
            self.brier_sum -= (pd_value - y) ** 2


@dataclass
class _IndustryAgg:
    total_facts: int = 0
    labeled_count: int = 0
    default_count: int = 0
    weight_sum: float = 0.0
    weight_sq_sum: float = 0.0
    weighted_default_sum: float = 0.0
    weighted_labeled: int = 0
    pd_sum: float = 0.0
    brier_sum: float = 0.0

    @staticmethod
    def _weight(fact: _BoardFact) -> float:
        p = fact.propensity
        if p is None or not math.isfinite(p) or p <= 0.0:
            return 1.0
        clipped = min(max(p, 0.08), 0.98)
        return 1.0 / clipped

    def add(self, fact: _BoardFact, pd_value: float | None) -> None:
        self.total_facts += 1
        if fact.label is None:
            return
        y = 1.0 if fact.label else 0.0
        self.labeled_count += 1
        self.default_count += int(fact.label)
        w = self._weight(fact)
        self.weighted_labeled += 1
        self.weight_sum += w
        self.weight_sq_sum += w * w
        self.weighted_default_sum += w * y
        if pd_value is not None and math.isfinite(pd_value):
            self.pd_sum += pd_value
            self.brier_sum += (pd_value - y) ** 2

    def subtract(self, fact: _BoardFact, pd_value: float | None) -> None:
        self.total_facts = max(0, self.total_facts - 1)
        if fact.label is None:
            return
        y = 1.0 if fact.label else 0.0
        self.labeled_count = max(0, self.labeled_count - 1)
        self.default_count = max(0, self.default_count - int(fact.label))
        w = self._weight(fact)
        self.weighted_labeled = max(0, self.weighted_labeled - 1)
        self.weight_sum -= w
        self.weight_sq_sum -= w * w
        self.weighted_default_sum -= w * y
        if pd_value is not None and math.isfinite(pd_value):
            self.pd_sum -= pd_value
            self.brier_sum -= (pd_value - y) ** 2


class CurrentCalibrationBoard:
    """Thread-safe revisable industry/cohort calibration board."""

    def __init__(
        self,
        *,
        prior_rate: float = _DEFAULT_PRIOR_RATE,
        prior_weight: float = _DEFAULT_PRIOR_WEIGHT,
    ) -> None:
        self._lock = threading.RLock()
        self._prior_rate = prior_rate
        self._prior_weight = prior_weight
        self._facts: dict[str, _BoardFact] = {}
        self._applied_keys: set[str] = set()
        self._cohort_aggs: dict[str, _CohortAgg] = {}
        self._industry_aggs: dict[str, _IndustryAgg] = {}
        # Optional calibrated PD per application (from persisted decisions).
        self._pd_by_app: dict[str, float] = {}

    def bind_decision_pd(self, application_id: str, calibrated_pd: float) -> None:
        """Remember the scorecard PD so board Brier/ECE stay calibration-aware."""
        if math.isfinite(calibrated_pd) and 0.0 <= calibrated_pd <= 1.0:
            self._pd_by_app[application_id] = float(calibrated_pd)
            fact = self._facts.get(application_id)
            if fact is not None:
                object.__setattr__(fact, "calibrated_pd", float(calibrated_pd))

    def _pd_for(self, app_id: str) -> float | None:
        return self._pd_by_app.get(app_id)

    # ------------------------------------------------------------- intake facts

    def observe_intake(self, record: Any, *, calibrated_pd: float | None = None) -> bool:
        """Register the original intake fact (label may be missing)."""
        if hasattr(record, "to_dict"):
            payload = record.to_dict()
            app_id = str(record.application_id)
        else:
            payload = dict(record)
            app_id = str(payload["application_id"])
        key = f"intake:{app_id}"
        with self._lock:
            if key in self._applied_keys:
                return False
            self._applied_keys.add(key)
            label_raw = payload.get("defaulted")
            label = None if label_raw is None else bool(label_raw)
            outcome_ts = payload.get("outcome_ts")
            pd_value = calibrated_pd if calibrated_pd is not None else self._pd_for(app_id)
            if pd_value is not None:
                self._pd_by_app[app_id] = float(pd_value)
            fact = _BoardFact(
                application_id=app_id,
                cohort_id=str(payload.get("cohort_id", "unknown_cohort")),
                industry=str(payload.get("industry", "unknown_industry")),
                label=label,
                outcome_ts=None if outcome_ts is None else int(outcome_ts),
                is_writeoff=str(payload.get("financial_state", "")) == "WRITEOFF_ANOMALY",
                seq=0,
                event_key=key,
                propensity=float(payload["approval_propensity"])
                if payload.get("approval_propensity") is not None
                else None,
                raw_logit=float(payload["raw_logit"]) if payload.get("raw_logit") is not None else None,
                calibrated_pd=pd_value,
            )
            self._facts[app_id] = fact
            self._cohort_aggs.setdefault(fact.cohort_id, _CohortAgg()).add(fact, pd_value)
            self._industry_aggs.setdefault(fact.industry, _IndustryAgg()).add(fact, pd_value)
            return True

    # --------------------------------------------------------- correction events

    def apply_event(self, event: CorrectionEvent) -> bool:
        """Apply a durable correction event exactly once.

        Returns ``True`` when the event changed board state, ``False`` when its
        event key was already applied (retry/resume).
        """
        with self._lock:
            if event.event_key in self._applied_keys:
                return False
            self._applied_keys.add(event.event_key)

            pd_value = self._pd_for(event.application_id)
            new_fact = _BoardFact(
                application_id=event.application_id,
                cohort_id=event.cohort_id or "unknown_cohort",
                industry=event.industry or "unknown_industry",
                label=bool(event.defaulted),
                outcome_ts=event.outcome_ts,
                is_writeoff=bool(event.is_writeoff),
                seq=event.seq,
                event_key=event.event_key,
                propensity=event.propensity,
                raw_logit=event.raw_logit,
                calibrated_pd=pd_value,
            )
            old = self._facts.get(event.application_id)
            if old is not None:
                old_pd = self._pd_for(old.application_id)
                self._cohort_aggs[old.cohort_id].subtract(old, old_pd)
                self._industry_aggs[old.industry].subtract(old, old_pd)

            self._facts[event.application_id] = new_fact
            cohort_agg = self._cohort_aggs.setdefault(new_fact.cohort_id, _CohortAgg())
            industry_agg = self._industry_aggs.setdefault(new_fact.industry, _IndustryAgg())
            cohort_agg.add(new_fact, pd_value)
            industry_agg.add(new_fact, pd_value)
            return True

    def rebuild(
        self,
        events: Sequence[CorrectionEvent],
        *,
        intake_payloads: Sequence[dict[str, Any]] | None = None,
    ) -> None:
        """Rebuild all board state from intake facts + durable event log."""
        with self._lock:
            self._facts.clear()
            self._applied_keys.clear()
            self._cohort_aggs.clear()
            self._industry_aggs.clear()
            self._pd_by_app.clear()
            for payload in intake_payloads or []:
                self.observe_intake(payload)
            for event in sorted(events, key=lambda e: e.seq):
                self.apply_event(event)

    def has_event(self, event_key: str) -> bool:
        with self._lock:
            return event_key in self._applied_keys

    @property
    def fact_count(self) -> int:
        with self._lock:
            return len(self._facts)

    @staticmethod
    def _safe_logit(prob: float) -> float:
        p = min(max(prob, _PROB_CLIP_EPS), 1.0 - _PROB_CLIP_EPS)
        return math.log(p / (1.0 - p))

    def _industry_view(self, industry: str, agg: _IndustryAgg) -> dict[str, Any]:
        raw_rate = agg.default_count / agg.labeled_count if agg.labeled_count else self._prior_rate
        ipw_rate = (
            agg.weighted_default_sum / agg.weight_sum if agg.weight_sum > 0 else raw_rate
        )
        ess = (
            (agg.weight_sum * agg.weight_sum) / agg.weight_sq_sum
            if agg.weight_sq_sum > 0
            else 0.0
        )
        shrunk = (
            (ess * ipw_rate + self._prior_weight * self._prior_rate)
            / (ess + self._prior_weight)
            if (ess + self._prior_weight) > 0
            else self._prior_rate
        )
        shrunk = min(max(shrunk, _PROB_CLIP_EPS), 1.0 - _PROB_CLIP_EPS)
        raw_regularized = (
            (agg.default_count + 0.5 * self._prior_weight * self._prior_rate)
            / (agg.labeled_count + 0.5 * self._prior_weight)
            if agg.labeled_count
            else self._prior_rate
        )
        logit_adjustment = self._safe_logit(shrunk) - self._safe_logit(raw_regularized)
        cap = 1.25
        logit_adjustment = max(-cap, min(cap, logit_adjustment))
        brier = agg.brier_sum / agg.labeled_count if agg.labeled_count and agg.brier_sum else None
        return {
            "industry": industry,
            "total_facts": agg.total_facts,
            "labeled_count": agg.labeled_count,
            "default_count": agg.default_count,
            "raw_default_rate": raw_rate,
            "ipw_default_rate": ipw_rate,
            "shrunk_default_rate": shrunk,
            "logit_bias_adjustment": logit_adjustment,
            "effective_sample_size": ess,
            "brier_score": brier,
            "mean_predicted_pd": agg.pd_sum / agg.labeled_count if agg.labeled_count else None,
        }

    def industry_calibration(self, industry: str) -> dict[str, Any] | None:
        with self._lock:
            agg = self._industry_aggs.get(industry)
            if agg is None or agg.labeled_count == 0:
                return None
            return self._industry_view(industry, agg)

    def all_industry_calibration(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                industry: self._industry_view(industry, agg)
                for industry, agg in sorted(self._industry_aggs.items())
                if agg.labeled_count > 0
            }

    def cohort_default_rate(self, cohort_id: str) -> float | None:
        with self._lock:
            agg = self._cohort_aggs.get(cohort_id)
            if agg is None or agg.labeled_count == 0:
                return None
            return agg.default_count / agg.labeled_count

    def cohort_view(self, cohort_id: str) -> dict[str, Any] | None:
        with self._lock:
            agg = self._cohort_aggs.get(cohort_id)
            if agg is None:
                return None
            app_ids = {app_id for app_id, fact in self._facts.items() if fact.cohort_id == cohort_id}
            rate = agg.default_count / agg.labeled_count if agg.labeled_count else None
            return {
                "cohort_id": cohort_id,
                "total_facts": len(app_ids),
                "labeled_count": agg.labeled_count,
                "default_count": agg.default_count,
                "default_rate": rate,
                "mean_predicted_pd": (
                    agg.pd_sum / agg.labeled_count if agg.labeled_count else None
                ),
                "brier_score": (
                    agg.brier_sum / agg.labeled_count if agg.labeled_count else None
                ),
            }

    def all_cohort_views(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                cohort_id: self.cohort_view(cohort_id)  # type: ignore[misc]
                for cohort_id in sorted(self._cohort_aggs)
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "fact_count": len(self._facts),
                "applied_event_keys": len(self._applied_keys),
                "cohorts": self.all_cohort_views(),
                "industries": self.all_industry_calibration(),
            }
