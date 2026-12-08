from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from sme_credit_calibrator.app_collector import ApplicationRecord
from sme_credit_calibrator.feature_aligner import AlignedFeatureVector
from sme_credit_calibrator.ipw_debiaser.contracts import (
    DebiasConfig,
    IndustryDebiasSummary,
    PortfolioDebiasReport,
    WeightedObservation,
)

_PROB_CLIP_EPS = 1e-6


@dataclass
class _IndustryBucket:
    total_applications: int = 0
    labeled_count: int = 0
    unlabeled_count: int = 0
    raw_default_count: int = 0
    weight_sum: float = 0.0
    weight_sq_sum: float = 0.0
    weighted_default_sum: float = 0.0
    unlabeled_reject_mass: float = 0.0
    clipped_count: int = 0


@dataclass
class _AppObservation:
    industry: str
    clipped_propensity: float
    ipw_weight: float
    reject_share_weight: float
    was_labeled: bool
    defaulted: bool | None
    is_writeoff: bool = False


def _safe_logit(prob: float) -> float:
    p = min(max(prob, _PROB_CLIP_EPS), 1.0 - _PROB_CLIP_EPS)
    return math.log(p / (1.0 - p))


class IpwDebiaser:
    """Bounded inverse-propensity-weighted reject-inference and industry-shrinkage corrector."""

    def __init__(
        self,
        config: DebiasConfig | None = None,
        *,
        scorecard_version: str = "default_v1",
        scorecard_revision: int = 1,
    ) -> None:
        cfg = config or DebiasConfig()
        cfg.validate()
        self._config = cfg
        self._scorecard_version = scorecard_version
        self._scorecard_revision = scorecard_revision
        self._buckets: dict[str, _IndustryBucket] = {}
        self._app_states: dict[str, _AppObservation] = {}
        self._portfolio_weight_sum: float = 0.0
        self._portfolio_weight_sq_sum: float = 0.0
        self._portfolio_weighted_defaults: float = 0.0
        self._portfolio_labeled: int = 0
        self._portfolio_total: int = 0

    @property
    def scorecard_version(self) -> str:
        return self._scorecard_version

    @property
    def scorecard_revision(self) -> int:
        return self._scorecard_revision

    def bind_version(
        self,
        version_id: str,
        revision: int,
        *,
        config: DebiasConfig | None = None,
        reset_state: bool = False,
    ) -> None:
        if not version_id:
            raise ValueError("version_id must be non-empty")
        if revision < 1:
            raise ValueError("revision must be >= 1")
        if config is not None:
            config.validate()
            self._config = config
        self._scorecard_version = version_id
        self._scorecard_revision = revision
        if reset_state:
            self._buckets.clear()
            self._app_states.clear()
            self._portfolio_weight_sum = 0.0
            self._portfolio_weight_sq_sum = 0.0
            self._portfolio_weighted_defaults = 0.0
            self._portfolio_labeled = 0
            self._portfolio_total = 0

    def clip_propensity(self, propensity: float) -> tuple[float, bool]:
        if not math.isfinite(propensity) or propensity <= 0.0:
            return self._config.propensity_floor, True
        if propensity < self._config.propensity_floor:
            return self._config.propensity_floor, True
        if propensity > self._config.propensity_ceiling:
            return self._config.propensity_ceiling, True
        return propensity, False

    def weight_observation(
        self,
        record: ApplicationRecord,
        aligned: AlignedFeatureVector | None = None,
    ) -> WeightedObservation:
        clipped, was_clipped = self.clip_propensity(record.approval_propensity)
        ipw_weight = 1.0 / clipped
        # Rejected/unlabeled observations contribute non-funding share proportional to (1 - p) / p.
        reject_share_weight = (1.0 - clipped) / clipped
        if aligned is not None and aligned.is_writeoff_anomaly:
            reject_share_weight = min(reject_share_weight * 1.15, (1.0 - self._config.propensity_floor) / self._config.propensity_floor)

        return WeightedObservation(
            application_id=record.application_id,
            cohort_id=record.cohort_id,
            industry=record.industry,
            raw_propensity=record.approval_propensity,
            clipped_propensity=clipped,
            ipw_weight=ipw_weight,
            was_clipped=was_clipped,
            is_labeled=record.defaulted is not None,
            observed_default=record.defaulted,
            reject_share_weight=reject_share_weight,
        )

    def observe(
        self,
        record: ApplicationRecord,
        aligned: AlignedFeatureVector | None = None,
    ) -> WeightedObservation:
        weighted = self.weight_observation(record, aligned=aligned)
        bucket = self._buckets.get(record.industry)
        if bucket is None:
            bucket = _IndustryBucket()
            self._buckets[record.industry] = bucket

        bucket.total_applications += 1
        self._portfolio_total += 1
        if weighted.was_clipped:
            bucket.clipped_count += 1

        if weighted.is_labeled and weighted.observed_default is not None:
            y = 1.0 if weighted.observed_default else 0.0
            w = weighted.ipw_weight
            bucket.labeled_count += 1
            if weighted.observed_default:
                bucket.raw_default_count += 1
            bucket.weight_sum += w
            bucket.weight_sq_sum += w * w
            bucket.weighted_default_sum += w * y

            self._portfolio_labeled += 1
            self._portfolio_weight_sum += w
            self._portfolio_weight_sq_sum += w * w
            self._portfolio_weighted_defaults += w * y
        else:
            bucket.unlabeled_count += 1
            bucket.unlabeled_reject_mass += weighted.reject_share_weight

        self._app_states[record.application_id] = _AppObservation(
            industry=record.industry,
            clipped_propensity=weighted.clipped_propensity,
            ipw_weight=weighted.ipw_weight,
            reject_share_weight=weighted.reject_share_weight,
            was_labeled=weighted.is_labeled and weighted.observed_default is not None,
            defaulted=record.defaulted,
            is_writeoff=(aligned is not None and aligned.is_writeoff_anomaly),
        )
        return weighted

    def apply_restatement(
        self,
        application_id: str,
        *,
        defaulted: bool,
        is_writeoff_restatement: bool = True,
    ) -> WeightedObservation | None:
        """Revise an already-observed application's outcome in industry stats.

        The debiaser is normally append-only, but a charge-off correction must
        move current industry calibration immediately even when the original
        intake carried a different (or missing) label.  The previous
        contribution is reversed exactly once per application revision.
        Returns ``None`` when this debiaser never observed the application.
        """
        state = self._app_states.get(application_id)
        if state is None:
            return None
        bucket = self._buckets.get(state.industry)
        if bucket is None:
            return None

        # Reverse the previous contribution (labeled or unlabeled).
        if state.was_labeled and state.defaulted is not None:
            y_old = 1.0 if state.defaulted else 0.0
            w = state.ipw_weight
            bucket.labeled_count -= 1
            if state.defaulted:
                bucket.raw_default_count -= 1
            bucket.weight_sum -= w
            bucket.weight_sq_sum -= w * w
            bucket.weighted_default_sum -= w * y_old
            self._portfolio_labeled -= 1
            self._portfolio_weight_sum -= w
            self._portfolio_weight_sq_sum -= w * w
            self._portfolio_weighted_defaults -= w * y_old
        else:
            bucket.unlabeled_count -= 1
            bucket.unlabeled_reject_mass -= state.reject_share_weight

        # Apply the corrected (write-off) label.
        y_new = 1.0 if defaulted else 0.0
        w = state.ipw_weight
        bucket.labeled_count += 1
        if defaulted:
            bucket.raw_default_count += 1
        bucket.weight_sum += w
        bucket.weight_sq_sum += w * w
        bucket.weighted_default_sum += w * y_new
        self._portfolio_labeled += 1
        self._portfolio_weight_sum += w
        self._portfolio_weight_sq_sum += w * w
        self._portfolio_weighted_defaults += w * y_new

        state.was_labeled = True
        state.defaulted = bool(defaulted)
        state.is_writeoff = bool(is_writeoff_restatement)
        return WeightedObservation(
            application_id=application_id,
            cohort_id="",
            industry=state.industry,
            raw_propensity=state.clipped_propensity,
            clipped_propensity=state.clipped_propensity,
            ipw_weight=w,
            was_clipped=False,
            is_labeled=True,
            observed_default=bool(defaulted),
            reject_share_weight=state.reject_share_weight,
        )

    def observe_batch(self, records: Iterable[ApplicationRecord]) -> list[WeightedObservation]:
        return [self.observe(rec) for rec in records]

    def portfolio_prior_rate(self) -> float:
        prior_w = self._config.industry_prior_weight
        prior_p = self._config.prior_default_rate
        if self._portfolio_weight_sum <= 0.0:
            return prior_p
        ess = self._kish_ess(self._portfolio_weight_sum, self._portfolio_weight_sq_sum)
        ipw_rate = self._portfolio_weighted_defaults / self._portfolio_weight_sum
        blended = (ess * ipw_rate + prior_w * prior_p) / (ess + prior_w)
        return min(max(blended, _PROB_CLIP_EPS), 1.0 - _PROB_CLIP_EPS)

    @staticmethod
    def _kish_ess(weight_sum: float, weight_sq_sum: float) -> float:
        if weight_sum <= 0.0 or weight_sq_sum <= 0.0:
            return 0.0
        return (weight_sum * weight_sum) / weight_sq_sum

    def summarize_industry(self, industry: str) -> IndustryDebiasSummary:
        bucket = self._buckets.get(industry)
        portfolio_prior = self.portfolio_prior_rate()
        if bucket is None or bucket.labeled_count == 0 or bucket.weight_sum <= 0.0:
            total_apps = 0 if bucket is None else bucket.total_applications
            unlabeled_cnt = 0 if bucket is None else bucket.unlabeled_count
            clipped_cnt = 0 if bucket is None else bucket.clipped_count
            return IndustryDebiasSummary(
                industry=industry,
                scorecard_version=self._scorecard_version,
                scorecard_revision=self._scorecard_revision,
                total_applications=total_apps,
                labeled_count=0,
                unlabeled_count=unlabeled_cnt,
                raw_default_rate=portfolio_prior,
                ipw_default_rate=portfolio_prior,
                shrunk_default_rate=portfolio_prior,
                effective_sample_size=0.0,
                clipped_count=clipped_cnt,
                logit_bias_adjustment=0.0,
            )

        raw_rate = bucket.raw_default_count / bucket.labeled_count
        ipw_rate = bucket.weighted_default_sum / bucket.weight_sum
        ess = self._kish_ess(bucket.weight_sum, bucket.weight_sq_sum)

        # Incorporate bounded reject-inference uplift when unlabeled rejected mass is substantial.
        reject_fraction = bucket.unlabeled_count / max(1, bucket.total_applications)
        uplift_blend = 1.0 + reject_fraction * (self._config.reject_uplift_factor - 1.0) * 0.35
        adjusted_ipw = min(max(ipw_rate * uplift_blend, _PROB_CLIP_EPS), 1.0 - _PROB_CLIP_EPS)

        prior_w = self._config.industry_prior_weight
        shrunk_rate = (ess * adjusted_ipw + prior_w * portfolio_prior) / (ess + prior_w)
        shrunk_rate = min(max(shrunk_rate, _PROB_CLIP_EPS), 1.0 - _PROB_CLIP_EPS)

        # Anchor baseline comparison on regularized raw rate so zero-default industries stay finite.
        raw_regularized = (bucket.raw_default_count + 0.5 * prior_w * portfolio_prior) / (
            bucket.labeled_count + 0.5 * prior_w
        )
        logit_shift = _safe_logit(shrunk_rate) - _safe_logit(raw_regularized)
        cap = self._config.max_logit_adjustment
        logit_shift = max(-cap, min(cap, logit_shift))

        return IndustryDebiasSummary(
            industry=industry,
            scorecard_version=self._scorecard_version,
            scorecard_revision=self._scorecard_revision,
            total_applications=bucket.total_applications,
            labeled_count=bucket.labeled_count,
            unlabeled_count=bucket.unlabeled_count,
            raw_default_rate=raw_rate,
            ipw_default_rate=ipw_rate,
            shrunk_default_rate=shrunk_rate,
            effective_sample_size=ess,
            clipped_count=bucket.clipped_count,
            logit_bias_adjustment=logit_shift,
        )

    def estimate_logit_adjustment(self, industry: str) -> float:
        return self.summarize_industry(industry).logit_bias_adjustment

    def portfolio_report(self) -> PortfolioDebiasReport:
        summaries = {ind: self.summarize_industry(ind) for ind in sorted(self._buckets)}
        ess = self._kish_ess(self._portfolio_weight_sum, self._portfolio_weight_sq_sum)
        return PortfolioDebiasReport(
            scorecard_version=self._scorecard_version,
            scorecard_revision=self._scorecard_revision,
            portfolio_prior_rate=self.portfolio_prior_rate(),
            total_applications=self._portfolio_total,
            total_labeled=self._portfolio_labeled,
            effective_sample_size=ess,
            industry_summaries=summaries,
        )
