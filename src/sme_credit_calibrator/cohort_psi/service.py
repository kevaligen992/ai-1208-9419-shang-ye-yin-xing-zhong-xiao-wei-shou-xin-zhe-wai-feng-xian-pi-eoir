from __future__ import annotations

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
import math
from typing import Sequence

from sme_credit_calibrator.app_collector import ApplicationRecord
from sme_credit_calibrator.cohort_psi.contracts import (
    BinDriftDetail,
    CohortDriftReport,
    DriftSeverity,
    PsiConfig,
)


@dataclass
class _CohortState:
    baseline_scores: list[float] = field(default_factory=list)
    bin_edges: list[float] = field(default_factory=list)
    baseline_counts: list[int] = field(default_factory=list)
    baseline_frozen: bool = False
    recent_entries: deque[tuple[float, bool | None]] = field(default_factory=deque)


class CohortPsiMonitor:
    """Sliding-window cohort score-distribution PSI monitor resilient to empty bins."""

    def __init__(
        self,
        config: PsiConfig | None = None,
        *,
        scorecard_version: str = "default_v1",
        scorecard_revision: int = 1,
    ) -> None:
        cfg = config or PsiConfig()
        cfg.validate()
        self._config = cfg
        self._scorecard_version = scorecard_version
        self._scorecard_revision = scorecard_revision
        self._cohorts: dict[str, _CohortState] = {}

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
        warn_threshold: float | None = None,
        hold_threshold: float | None = None,
        reset_recent: bool = False,
    ) -> None:
        if not version_id:
            raise ValueError("version_id must be non-empty")
        if revision < 1:
            raise ValueError("revision must be >= 1")
        next_warn = self._config.warn_threshold if warn_threshold is None else warn_threshold
        next_hold = self._config.hold_threshold if hold_threshold is None else hold_threshold
        updated = PsiConfig(
            num_bins=self._config.num_bins,
            window_size=self._config.window_size,
            min_baseline_samples=self._config.min_baseline_samples,
            smoothing_alpha=self._config.smoothing_alpha,
            warn_threshold=next_warn,
            hold_threshold=next_hold,
        )
        updated.validate()
        self._config = updated
        self._scorecard_version = version_id
        self._scorecard_revision = revision
        if reset_recent:
            for state in self._cohorts.values():
                state.recent_entries.clear()

    def _get_or_create(self, cohort_id: str) -> _CohortState:
        state = self._cohorts.get(cohort_id)
        if state is None:
            state = _CohortState(recent_entries=deque(maxlen=self._config.window_size))
            self._cohorts[cohort_id] = state
        return state

    @staticmethod
    def build_quantile_edges(scores: Sequence[float], num_bins: int) -> list[float]:
        if not scores:
            raise ValueError("scores cannot be empty")
        cleaned = sorted(s for s in scores if math.isfinite(s))
        if not cleaned:
            raise ValueError("scores must contain finite values")
        low = cleaned[0]
        high = cleaned[-1]
        if math.isclose(low, high, abs_tol=1e-12):
            # Degenerate constant baseline: create symmetric synthetic grid around constant score.
            step = max(abs(low) * 0.05, 0.25)
            interior = [
                low + step * (i - (num_bins / 2.0))
                for i in range(1, num_bins)
            ]
            return [float("-inf"), *interior, float("inf")]

        n = len(cleaned)
        raw_cuts: list[float] = []
        for idx in range(1, num_bins):
            pos = (idx * (n - 1)) / num_bins
            lo_idx = int(math.floor(pos))
            hi_idx = min(n - 1, lo_idx + 1)
            frac = pos - lo_idx
            cut = cleaned[lo_idx] * (1.0 - frac) + cleaned[hi_idx] * frac
            raw_cuts.append(cut)

        # Enforce strictly increasing interior cuts even under heavy score ties.
        interior_edges: list[float] = []
        min_gap = max((high - low) / (num_bins * 1000.0), 1e-9)
        for cut in raw_cuts:
            if not interior_edges:
                interior_edges.append(cut)
            elif cut > interior_edges[-1]:
                interior_edges.append(cut)
            else:
                interior_edges.append(interior_edges[-1] + min_gap)
        return [float("-inf"), *interior_edges, float("inf")]

    @staticmethod
    def _bin_counts(scores: Sequence[float], bin_edges: Sequence[float]) -> list[int]:
        num_bins = len(bin_edges) - 1
        counts = [0] * num_bins
        interior = bin_edges[1:-1]
        for score in scores:
            if not math.isfinite(score):
                continue
            bucket = bisect_right(interior, score)
            if bucket < 0:
                bucket = 0
            elif bucket >= num_bins:
                bucket = num_bins - 1
            counts[bucket] += 1
        return counts

    def establish_baseline(self, cohort_id: str, scores: Sequence[float]) -> None:
        finite_scores = [float(s) for s in scores if math.isfinite(s)]
        if len(finite_scores) < self._config.min_baseline_samples:
            raise ValueError(
                f"baseline requires at least {self._config.min_baseline_samples} finite scores"
            )
        state = self._get_or_create(cohort_id)
        state.baseline_scores = finite_scores
        state.bin_edges = self.build_quantile_edges(finite_scores, self._config.num_bins)
        state.baseline_counts = self._bin_counts(finite_scores, state.bin_edges)
        state.baseline_frozen = True

    def observe(self, cohort_id: str, score: float, defaulted: bool | None = None) -> None:
        if not math.isfinite(score):
            raise ValueError("score must be finite")
        state = self._get_or_create(cohort_id)
        if not state.baseline_frozen:
            state.baseline_scores.append(score)
            if len(state.baseline_scores) >= self._config.min_baseline_samples:
                state.bin_edges = self.build_quantile_edges(
                    state.baseline_scores, self._config.num_bins
                )
                state.baseline_counts = self._bin_counts(state.baseline_scores, state.bin_edges)
                state.baseline_frozen = True
            return
        state.recent_entries.append((score, defaulted))

    def observe_record(self, record: ApplicationRecord, score: float | None = None) -> None:
        metric = record.raw_logit if score is None else score
        self.observe(record.cohort_id, metric, defaulted=record.defaulted)

    def reset_recent_window(self, cohort_id: str) -> None:
        state = self._cohorts.get(cohort_id)
        if state is not None:
            state.recent_entries.clear()

    def compute_psi_from_counts(
        self,
        expected_counts: Sequence[int],
        actual_counts: Sequence[int],
        bin_edges: Sequence[float],
    ) -> tuple[float, tuple[BinDriftDetail, ...], int]:
        num_bins = len(expected_counts)
        if num_bins == 0 or len(actual_counts) != num_bins or len(bin_edges) != num_bins + 1:
            raise ValueError("mismatched bin count or bin edges")

        alpha = self._config.smoothing_alpha
        exp_total = sum(expected_counts)
        act_total = sum(actual_counts)
        exp_denom = exp_total + alpha * num_bins
        act_denom = act_total + alpha * num_bins

        total_psi = 0.0
        empty_bins = 0
        details: list[BinDriftDetail] = []
        for idx in range(num_bins):
            e_cnt = expected_counts[idx]
            a_cnt = actual_counts[idx]
            if e_cnt == 0 or a_cnt == 0:
                empty_bins += 1
            e_ratio = (e_cnt + alpha) / exp_denom
            a_ratio = (a_cnt + alpha) / act_denom
            contrib = (a_ratio - e_ratio) * math.log(a_ratio / e_ratio)
            if contrib < 0.0 and abs(contrib) < 1e-15:
                contrib = 0.0
            total_psi += contrib
            details.append(
                BinDriftDetail(
                    bin_index=idx,
                    lower_bound=bin_edges[idx],
                    upper_bound=bin_edges[idx + 1],
                    expected_count=e_cnt,
                    actual_count=a_cnt,
                    expected_ratio=e_ratio,
                    actual_ratio=a_ratio,
                    psi_contribution=contrib,
                )
            )
        return max(0.0, total_psi), tuple(details), empty_bins

    def compute_psi(
        self,
        expected_scores: Sequence[float],
        actual_scores: Sequence[float],
    ) -> float:
        edges = self.build_quantile_edges(expected_scores, self._config.num_bins)
        exp_counts = self._bin_counts(expected_scores, edges)
        act_counts = self._bin_counts(actual_scores, edges)
        psi_val, _, _ = self.compute_psi_from_counts(exp_counts, act_counts, edges)
        return psi_val

    def evaluate(self, cohort_id: str) -> CohortDriftReport:
        state = self._cohorts.get(cohort_id)
        if state is None or not state.baseline_frozen:
            base_cnt = 0 if state is None else len(state.baseline_scores)
            return CohortDriftReport(
                cohort_id=cohort_id,
                scorecard_version=self._scorecard_version,
                scorecard_revision=self._scorecard_revision,
                psi_value=0.0,
                severity=DriftSeverity.INSUFFICIENT_BASELINE,
                baseline_count=base_cnt,
                recent_count=0,
                recent_labeled_count=0,
                recent_default_count=0,
                recent_default_rate=0.0,
                all_non_default_window=True,
                empty_bin_count=0,
                bin_details=(),
            )

        recent_scores = [entry[0] for entry in state.recent_entries]
        labeled = [entry[1] for entry in state.recent_entries if entry[1] is not None]
        default_cnt = sum(1 for flag in labeled if flag)
        labeled_cnt = len(labeled)
        default_rate = (default_cnt / labeled_cnt) if labeled_cnt > 0 else 0.0
        all_non_default = default_cnt == 0

        if not recent_scores:
            return CohortDriftReport(
                cohort_id=cohort_id,
                scorecard_version=self._scorecard_version,
                scorecard_revision=self._scorecard_revision,
                psi_value=0.0,
                severity=DriftSeverity.NORMAL,
                baseline_count=len(state.baseline_scores),
                recent_count=0,
                recent_labeled_count=0,
                recent_default_count=0,
                recent_default_rate=0.0,
                all_non_default_window=True,
                empty_bin_count=0,
                bin_details=(),
            )

        actual_counts = self._bin_counts(recent_scores, state.bin_edges)
        psi_val, details, empty_bins = self.compute_psi_from_counts(
            state.baseline_counts, actual_counts, state.bin_edges
        )
        if psi_val >= self._config.hold_threshold:
            severity = DriftSeverity.HOLD
        elif psi_val >= self._config.warn_threshold:
            severity = DriftSeverity.WARN
        else:
            severity = DriftSeverity.NORMAL

        return CohortDriftReport(
            cohort_id=cohort_id,
            scorecard_version=self._scorecard_version,
            scorecard_revision=self._scorecard_revision,
            psi_value=psi_val,
            severity=severity,
            baseline_count=len(state.baseline_scores),
            recent_count=len(recent_scores),
            recent_labeled_count=labeled_cnt,
            recent_default_count=default_cnt,
            recent_default_rate=default_rate,
            all_non_default_window=all_non_default,
            empty_bin_count=empty_bins,
            bin_details=details,
        )
