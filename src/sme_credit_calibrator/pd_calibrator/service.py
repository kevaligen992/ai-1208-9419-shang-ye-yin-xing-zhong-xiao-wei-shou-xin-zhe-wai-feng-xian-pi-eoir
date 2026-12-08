from __future__ import annotations

import math
from typing import Sequence

from sme_credit_calibrator.app_collector import FinancialState
from sme_credit_calibrator.feature_aligner import AlignedFeatureVector
from sme_credit_calibrator.ipw_debiaser import IpwDebiaser
from sme_credit_calibrator.pd_calibrator.contracts import (
    CalibratedPdResult,
    CalibrationMetrics,
    CalibrationParams,
    OodTag,
)

_EXP_SAFE_LIMIT = 700.0


def stable_sigmoid(logit: float) -> float:
    """Overflow/underflow-safe logistic sigmoid over all finite IEEE-754 floats."""
    if not math.isfinite(logit):
        raise ValueError("logit must be finite")
    if logit >= 0.0:
        if logit > _EXP_SAFE_LIMIT:
            return 1.0
        return 1.0 / (1.0 + math.exp(-logit))
    if logit < -_EXP_SAFE_LIMIT:
        return 0.0
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


def stable_log_loss(logit: float, target: float) -> float:
    """Numerically stable binary cross-entropy from raw logit without exp overflow."""
    if not math.isfinite(logit):
        raise ValueError("logit must be finite")
    if target not in (0.0, 1.0):
        raise ValueError("target must be 0.0 or 1.0")
    abs_z = abs(logit)
    tail = 0.0 if abs_z > _EXP_SAFE_LIMIT else math.log1p(math.exp(-abs_z))
    return max(logit, 0.0) - logit * target + tail


class PdCalibrator:
    """Default probability calibrator with OOD borrower tagging and online Brier/ECE metrics."""

    def __init__(self, params: CalibrationParams | None = None) -> None:
        cfg = params or CalibrationParams()
        cfg.validate()
        self._params = cfg
        self._scored_count: int = 0
        self._labeled_count: int = 0
        self._brier_sum: float = 0.0
        self._pd_sum: float = 0.0
        self._default_sum: float = 0.0
        self._ood_count: int = 0
        self._extreme_logit_count: int = 0
        self._bin_counts: list[int] = [0] * cfg.calibration_bins
        self._bin_pd_sums: list[float] = [0.0] * cfg.calibration_bins
        self._bin_default_sums: list[float] = [0.0] * cfg.calibration_bins

    @property
    def params(self) -> CalibrationParams:
        return self._params

    def bind_version(
        self,
        params: CalibrationParams,
        *,
        reset_metrics: bool = False,
    ) -> None:
        params.validate()
        bins_changed = params.calibration_bins != self._params.calibration_bins
        self._params = params
        if reset_metrics or bins_changed:
            self._reset_metrics()

    def _reset_metrics(self) -> None:
        self._scored_count = 0
        self._labeled_count = 0
        self._brier_sum = 0.0
        self._pd_sum = 0.0
        self._default_sum = 0.0
        self._ood_count = 0
        self._extreme_logit_count = 0
        n_bins = self._params.calibration_bins
        self._bin_counts = [0] * n_bins
        self._bin_pd_sums = [0.0] * n_bins
        self._bin_default_sums = [0.0] * n_bins

    def _compute_feature_radius(self, aligned: AlignedFeatureVector) -> float:
        if aligned.has_financial_data:
            return math.sqrt(
                aligned.revenue_z * aligned.revenue_z
                + aligned.debt_ratio_z * aligned.debt_ratio_z
                + aligned.logit_z * aligned.logit_z
            )
        return abs(aligned.logit_z)

    def _detect_ood_tags(
        self,
        aligned: AlignedFeatureVector,
        feature_radius: float,
    ) -> tuple[OodTag, ...]:
        tags: list[OodTag] = []
        if abs(aligned.raw_logit) >= self._params.extreme_logit_threshold:
            tags.append(OodTag.EXTREME_LOGIT_OOD)
        if feature_radius > self._params.ood_z_threshold:
            tags.append(OodTag.FEATURE_OOD)
        if aligned.is_writeoff_anomaly:
            tags.append(OodTag.WRITEOFF_OOD)
        if not tags:
            return (OodTag.IN_DISTRIBUTION,)
        return tuple(tags)

    def calibrate(
        self,
        aligned: AlignedFeatureVector,
        *,
        debiaser: IpwDebiaser | None = None,
        observed_default: bool | None = None,
    ) -> CalibratedPdResult:
        if aligned.scorecard_version != self._params.version_id:
            raise ValueError(
                f"version mismatch: aligned={aligned.scorecard_version} "
                f"calibrator={self._params.version_id}"
            )

        ipw_shift = (
            debiaser.estimate_logit_adjustment(aligned.industry)
            if debiaser is not None
            else 0.0
        )

        state_shift = 0.0
        if aligned.financial_state == FinancialState.MISSING_FINANCIAL:
            state_shift = self._params.missing_financial_penalty
        elif aligned.financial_state == FinancialState.ZERO_LIABILITY:
            state_shift = self._params.zero_liability_credit
        elif aligned.financial_state == FinancialState.WRITEOFF_ANOMALY:
            state_shift = self._params.writeoff_penalty

        # Bounded contribution from standardized leverage so extreme ratios remain finite.
        clamped_ratio_z = max(-5.0, min(5.0, aligned.debt_ratio_z))
        leverage_shift = (
            self._params.debt_ratio_weight * clamped_ratio_z
            if aligned.has_financial_data
            else 0.0
        )

        adjusted_logit = (
            self._params.slope * aligned.raw_logit
            + self._params.intercept
            + ipw_shift
            + state_shift
            + leverage_shift
        )
        pd_value = stable_sigmoid(adjusted_logit)

        radius = self._compute_feature_radius(aligned)
        ood_tags = self._detect_ood_tags(aligned, radius)
        is_ood = ood_tags != (OodTag.IN_DISTRIBUTION,)

        self._scored_count += 1
        if is_ood:
            self._ood_count += 1
        if OodTag.EXTREME_LOGIT_OOD in ood_tags:
            self._extreme_logit_count += 1

        brier_contrib: float | None = None
        if observed_default is not None:
            brier_contrib = self._record_labeled_outcome(pd_value, observed_default)

        return CalibratedPdResult(
            application_id=aligned.application_id,
            cohort_id=aligned.cohort_id,
            scorecard_version=self._params.version_id,
            scorecard_revision=self._params.revision,
            raw_logit=aligned.raw_logit,
            adjusted_logit=adjusted_logit,
            calibrated_pd=pd_value,
            ipw_logit_adjustment=ipw_shift,
            ood_tags=ood_tags,
            is_ood=is_ood,
            feature_radius=radius,
            brier_contribution=brier_contrib,
        )

    def record_delayed_outcome(self, calibrated_pd: float, defaulted: bool) -> float:
        if not math.isfinite(calibrated_pd) or not (0.0 <= calibrated_pd <= 1.0):
            raise ValueError("calibrated_pd must be in [0, 1]")
        return self._record_labeled_outcome(calibrated_pd, defaulted)

    def _record_labeled_outcome(self, pd_value: float, defaulted: bool) -> float:
        y = 1.0 if defaulted else 0.0
        brier = (pd_value - y) * (pd_value - y)
        self._labeled_count += 1
        self._brier_sum += brier
        self._pd_sum += pd_value
        self._default_sum += y

        n_bins = self._params.calibration_bins
        bin_idx = min(n_bins - 1, max(0, int(pd_value * n_bins)))
        self._bin_counts[bin_idx] += 1
        self._bin_pd_sums[bin_idx] += pd_value
        self._bin_default_sums[bin_idx] += y
        return brier

    def metrics(self) -> CalibrationMetrics:
        if self._labeled_count == 0:
            return CalibrationMetrics(
                scorecard_version=self._params.version_id,
                scorecard_revision=self._params.revision,
                scored_count=self._scored_count,
                labeled_count=0,
                brier_score=0.0,
                ece=0.0,
                mean_predicted_pd=0.0,
                observed_default_rate=0.0,
                ood_count=self._ood_count,
                extreme_logit_count=self._extreme_logit_count,
            )

        brier_score = self._brier_sum / self._labeled_count
        mean_pd = self._pd_sum / self._labeled_count
        obs_rate = self._default_sum / self._labeled_count

        ece = 0.0
        for idx in range(self._params.calibration_bins):
            cnt = self._bin_counts[idx]
            if cnt == 0:
                continue
            avg_p = self._bin_pd_sums[idx] / cnt
            avg_y = self._bin_default_sums[idx] / cnt
            ece += (cnt / self._labeled_count) * abs(avg_p - avg_y)

        return CalibrationMetrics(
            scorecard_version=self._params.version_id,
            scorecard_revision=self._params.revision,
            scored_count=self._scored_count,
            labeled_count=self._labeled_count,
            brier_score=brier_score,
            ece=ece,
            mean_predicted_pd=mean_pd,
            observed_default_rate=obs_rate,
            ood_count=self._ood_count,
            extreme_logit_count=self._extreme_logit_count,
        )

    @staticmethod
    def fit_platt_parameters(
        logits: Sequence[float],
        defaults: Sequence[bool],
        weights: Sequence[float] | None = None,
        *,
        l2_reg: float = 1e-2,
        max_iter: int = 25,
    ) -> tuple[float, float]:
        """Damped Newton-Raphson solver for weighted Platt scaling using overflow-safe logits."""
        n = len(logits)
        if n == 0 or len(defaults) != n:
            raise ValueError("logits and defaults must be non-empty and equal length")
        if weights is not None and len(weights) != n:
            raise ValueError("weights length must match logits length")

        sample_weights = [1.0] * n if weights is None else [float(w) for w in weights]
        slope = 1.0
        intercept = 0.0
        for _ in range(max_iter):
            g0 = l2_reg * intercept
            g1 = l2_reg * (slope - 1.0)
            h00 = l2_reg
            h01 = 0.0
            h11 = l2_reg
            for z_raw, y_bool, w in zip(logits, defaults, sample_weights):
                # Clamp extreme raw logits during fitting so Hessian stays well-conditioned.
                z = max(-30.0, min(30.0, float(z_raw)))
                y = 1.0 if y_bool else 0.0
                p = stable_sigmoid(slope * z + intercept)
                diff = p - y
                curv = max(p * (1.0 - p), 1e-9)
                g0 += w * diff
                g1 += w * diff * z
                h00 += w * curv
                h01 += w * curv * z
                h11 += w * curv * z * z

            det = h00 * h11 - h01 * h01
            if abs(det) < 1e-12:
                break
            step_b = (h11 * g0 - h01 * g1) / det
            step_a = (-h01 * g0 + h00 * g1) / det
            intercept -= max(-2.0, min(2.0, step_b))
            slope -= max(-1.0, min(1.0, step_a))
            slope = max(0.05, min(5.0, slope))
            if abs(step_a) < 1e-6 and abs(step_b) < 1e-6:
                break
        return slope, intercept
