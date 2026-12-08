from __future__ import annotations

import math
from typing import Iterable, Sequence

from sme_credit_calibrator.online_covar.contracts import (
    BivariateState,
    BivariateSummary,
    UnivariateState,
    UnivariateSummary,
)

_VARIANCE_ZERO_EPS = 1e-18


class OnlineUnivariateStats:
    """Single-pass origin-shifted weighted mean and variance accumulator."""

    def __init__(self) -> None:
        self._count: int = 0
        self._weight_sum: float = 0.0
        self._origin: float = 0.0
        self._mean_shifted: float = 0.0
        self._m2: float = 0.0
        self._min_val: float = math.inf
        self._max_val: float = -math.inf

    @classmethod
    def from_state(cls, state: UnivariateState) -> OnlineUnivariateStats:
        inst = cls()
        inst._count = state.count
        inst._weight_sum = state.weight_sum
        inst._origin = state.origin
        inst._mean_shifted = state.mean_shifted
        inst._m2 = max(0.0, state.m2)
        inst._min_val = state.min_val
        inst._max_val = state.max_val
        return inst

    def update(self, value: float, weight: float = 1.0) -> None:
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError("weight must be finite and positive")

        if self._count == 0:
            self._origin = value
            self._count = 1
            self._weight_sum = weight
            self._mean_shifted = 0.0
            self._m2 = 0.0
            self._min_val = value
            self._max_val = value
            return

        shifted = value - self._origin
        new_weight_sum = self._weight_sum + weight
        delta = shifted - self._mean_shifted
        mean_next = self._mean_shifted + (weight / new_weight_sum) * delta
        delta2 = shifted - mean_next
        self._m2 += weight * delta * delta2
        if self._m2 < 0.0:
            self._m2 = 0.0
        self._mean_shifted = mean_next
        self._weight_sum = new_weight_sum
        self._count += 1
        if value < self._min_val:
            self._min_val = value
        if value > self._max_val:
            self._max_val = value

    def update_batch(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    def merge(self, other: OnlineUnivariateStats) -> OnlineUnivariateStats:
        if other._count == 0:
            return self.clone()
        if self._count == 0:
            return other.clone()

        origin = self._origin
        other_mean_in_self = (other._origin - origin) + other._mean_shifted
        w_a = self._weight_sum
        w_b = other._weight_sum
        w_total = w_a + w_b
        delta = other_mean_in_self - self._mean_shifted

        merged_mean_shifted = self._mean_shifted + delta * (w_b / w_total)
        merged_m2 = self._m2 + other._m2 + (delta * delta) * (w_a * w_b / w_total)
        if merged_m2 < 0.0:
            merged_m2 = 0.0

        state = UnivariateState(
            count=self._count + other._count,
            weight_sum=w_total,
            origin=origin,
            mean_shifted=merged_mean_shifted,
            m2=merged_m2,
            min_val=min(self._min_val, other._min_val),
            max_val=max(self._max_val, other._max_val),
        )
        return OnlineUnivariateStats.from_state(state)

    def clone(self) -> OnlineUnivariateStats:
        return OnlineUnivariateStats.from_state(self.export_state())

    def export_state(self) -> UnivariateState:
        return UnivariateState(
            count=self._count,
            weight_sum=self._weight_sum,
            origin=self._origin,
            mean_shifted=self._mean_shifted,
            m2=self._m2,
            min_val=self._min_val,
            max_val=self._max_val,
        )

    def summary(self, *, ddof: int = 0) -> UnivariateSummary:
        if self._count == 0:
            return UnivariateSummary(
                count=0,
                weight_sum=0.0,
                mean=0.0,
                variance=0.0,
                std=0.0,
                min_val=0.0,
                max_val=0.0,
                is_constant=True,
            )
        mean = self._origin + self._mean_shifted
        denom = self._weight_sum - float(ddof)
        if self._count <= ddof or denom <= 0.0:
            variance = 0.0
        else:
            variance = max(0.0, self._m2 / denom)

        span = self._max_val - self._min_val
        is_constant = span <= _VARIANCE_ZERO_EPS or variance <= _VARIANCE_ZERO_EPS
        if is_constant:
            variance = 0.0
            std = 0.0
        else:
            std = math.sqrt(variance)

        return UnivariateSummary(
            count=self._count,
            weight_sum=self._weight_sum,
            mean=mean,
            variance=variance,
            std=std,
            min_val=self._min_val,
            max_val=self._max_val,
            is_constant=is_constant,
        )

    def standardize(self, value: float, *, zero_std_cap: float = 0.0) -> float:
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        snap = self.summary(ddof=0)
        if snap.count == 0:
            return 0.0
        if snap.is_constant or snap.std <= 0.0:
            diff = value - snap.mean
            if abs(diff) <= 1e-12:
                return 0.0
            return math.copysign(zero_std_cap, diff) if zero_std_cap > 0.0 else 0.0
        return (value - snap.mean) / snap.std


class OnlineCovarianceEngine:
    """Single-pass origin-shifted bivariate covariance and correlation engine."""

    def __init__(self) -> None:
        self._count: int = 0
        self._origin_x: float = 0.0
        self._origin_y: float = 0.0
        self._mean_x: float = 0.0
        self._mean_y: float = 0.0
        self._m2_x: float = 0.0
        self._m2_y: float = 0.0
        self._c_xy: float = 0.0

    @classmethod
    def from_state(cls, state: BivariateState) -> OnlineCovarianceEngine:
        inst = cls()
        inst._count = state.count
        inst._origin_x = state.origin_x
        inst._origin_y = state.origin_y
        inst._mean_x = state.mean_x_shifted
        inst._mean_y = state.mean_y_shifted
        inst._m2_x = max(0.0, state.m2_x)
        inst._m2_y = max(0.0, state.m2_y)
        inst._c_xy = state.c_xy
        return inst

    def update(self, x: float, y: float) -> None:
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("x and y must be finite")

        if self._count == 0:
            self._origin_x = x
            self._origin_y = y
            self._count = 1
            self._mean_x = 0.0
            self._mean_y = 0.0
            self._m2_x = 0.0
            self._m2_y = 0.0
            self._c_xy = 0.0
            return

        sx = x - self._origin_x
        sy = y - self._origin_y
        n_next = self._count + 1
        dx = sx - self._mean_x
        dy = sy - self._mean_y
        mean_x_next = self._mean_x + dx / n_next
        mean_y_next = self._mean_y + dy / n_next
        dx2 = sx - mean_x_next
        dy2 = sy - mean_y_next

        self._m2_x = max(0.0, self._m2_x + dx * dx2)
        self._m2_y = max(0.0, self._m2_y + dy * dy2)
        self._c_xy += dx * dy2
        self._mean_x = mean_x_next
        self._mean_y = mean_y_next
        self._count = n_next

    def merge(self, other: OnlineCovarianceEngine) -> OnlineCovarianceEngine:
        if other._count == 0:
            return OnlineCovarianceEngine.from_state(self.export_state())
        if self._count == 0:
            return OnlineCovarianceEngine.from_state(other.export_state())

        n_a = self._count
        n_b = other._count
        n_total = n_a + n_b
        other_mx = (other._origin_x - self._origin_x) + other._mean_x
        other_my = (other._origin_y - self._origin_y) + other._mean_y
        dx = other_mx - self._mean_x
        dy = other_my - self._mean_y
        factor = (n_a * n_b) / n_total

        state = BivariateState(
            count=n_total,
            origin_x=self._origin_x,
            origin_y=self._origin_y,
            mean_x_shifted=self._mean_x + dx * (n_b / n_total),
            mean_y_shifted=self._mean_y + dy * (n_b / n_total),
            m2_x=max(0.0, self._m2_x + other._m2_x + dx * dx * factor),
            m2_y=max(0.0, self._m2_y + other._m2_y + dy * dy * factor),
            c_xy=self._c_xy + other._c_xy + dx * dy * factor,
        )
        return OnlineCovarianceEngine.from_state(state)

    def export_state(self) -> BivariateState:
        return BivariateState(
            count=self._count,
            origin_x=self._origin_x,
            origin_y=self._origin_y,
            mean_x_shifted=self._mean_x,
            mean_y_shifted=self._mean_y,
            m2_x=self._m2_x,
            m2_y=self._m2_y,
            c_xy=self._c_xy,
        )

    def summary(self, *, ddof: int = 0) -> BivariateSummary:
        if self._count == 0:
            return BivariateSummary(
                count=0,
                mean_x=0.0,
                mean_y=0.0,
                var_x=0.0,
                var_y=0.0,
                covariance=0.0,
                correlation=0.0,
                degenerate=True,
            )
        mean_x = self._origin_x + self._mean_x
        mean_y = self._origin_y + self._mean_y
        denom = self._count - ddof
        if denom <= 0:
            return BivariateSummary(
                count=self._count,
                mean_x=mean_x,
                mean_y=mean_y,
                var_x=0.0,
                var_y=0.0,
                covariance=0.0,
                correlation=0.0,
                degenerate=True,
            )
        var_x = max(0.0, self._m2_x / denom)
        var_y = max(0.0, self._m2_y / denom)
        cov = self._c_xy / denom
        if var_x <= _VARIANCE_ZERO_EPS or var_y <= _VARIANCE_ZERO_EPS:
            return BivariateSummary(
                count=self._count,
                mean_x=mean_x,
                mean_y=mean_y,
                var_x=0.0 if var_x <= _VARIANCE_ZERO_EPS else var_x,
                var_y=0.0 if var_y <= _VARIANCE_ZERO_EPS else var_y,
                covariance=0.0,
                correlation=0.0,
                degenerate=True,
            )
        corr = cov / math.sqrt(var_x * var_y)
        corr = max(-1.0, min(1.0, corr))
        return BivariateSummary(
            count=self._count,
            mean_x=mean_x,
            mean_y=mean_y,
            var_x=var_x,
            var_y=var_y,
            covariance=cov,
            correlation=corr,
            degenerate=False,
        )


class SegmentStatsRegistry:
    """Registry holding mergeable univariate and bivariate trackers by segment key."""

    def __init__(self) -> None:
        self._univariate: dict[tuple[str, str], OnlineUnivariateStats] = {}
        self._bivariate: dict[tuple[str, str, str], OnlineCovarianceEngine] = {}

    def record_feature(self, segment: str, feature_name: str, value: float, weight: float = 1.0) -> None:
        key = (segment, feature_name)
        tracker = self._univariate.get(key)
        if tracker is None:
            tracker = OnlineUnivariateStats()
            self._univariate[key] = tracker
        tracker.update(value, weight=weight)

    def record_pair(self, segment: str, feat_x: str, feat_y: str, x: float, y: float) -> None:
        key = (segment, feat_x, feat_y)
        tracker = self._bivariate.get(key)
        if tracker is None:
            tracker = OnlineCovarianceEngine()
            self._bivariate[key] = tracker
        tracker.update(x, y)

    def get_univariate(self, segment: str, feature_name: str) -> OnlineUnivariateStats:
        return self._univariate.get((segment, feature_name), OnlineUnivariateStats())

    def get_bivariate(self, segment: str, feat_x: str, feat_y: str) -> OnlineCovarianceEngine:
        return self._bivariate.get((segment, feat_x, feat_y), OnlineCovarianceEngine())

    def merge_from(self, other: SegmentStatsRegistry) -> None:
        for key, tracker in other._univariate.items():
            if key in self._univariate:
                self._univariate[key] = self._univariate[key].merge(tracker)
            else:
                self._univariate[key] = tracker.clone()
        for key, tracker in other._bivariate.items():
            if key in self._bivariate:
                self._bivariate[key] = self._bivariate[key].merge(tracker)
            else:
                self._bivariate[key] = OnlineCovarianceEngine.from_state(tracker.export_state())

    def segment_covariance_matrix(
        self,
        segment: str,
        feature_names: Sequence[str],
        *,
        ddof: int = 0,
    ) -> list[list[float]]:
        size = len(feature_names)
        matrix = [[0.0 for _ in range(size)] for _ in range(size)]
        for i in range(size):
            uni = self.get_univariate(segment, feature_names[i]).summary(ddof=ddof)
            matrix[i][i] = uni.variance
            for j in range(i + 1, size):
                pair = self._bivariate.get((segment, feature_names[i], feature_names[j]))
                if pair is None:
                    pair = self._bivariate.get((segment, feature_names[j], feature_names[i]))
                cov = pair.summary(ddof=ddof).covariance if pair is not None else 0.0
                matrix[i][j] = cov
                matrix[j][i] = cov
        return matrix
