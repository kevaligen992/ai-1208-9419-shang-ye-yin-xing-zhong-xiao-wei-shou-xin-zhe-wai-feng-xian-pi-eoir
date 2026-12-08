from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CovarErrorCode(str, Enum):
    NON_FINITE_VALUE = "NON_FINITE_VALUE"
    INVALID_WEIGHT = "INVALID_WEIGHT"
    DIMENSION_MISMATCH = "DIMENSION_MISMATCH"
    INSUFFICIENT_SAMPLES = "INSUFFICIENT_SAMPLES"


@dataclass(frozen=True)
class UnivariateState:
    count: int
    weight_sum: float
    origin: float
    mean_shifted: float
    m2: float
    min_val: float
    max_val: float


@dataclass(frozen=True)
class UnivariateSummary:
    count: int
    weight_sum: float
    mean: float
    variance: float
    std: float
    min_val: float
    max_val: float
    is_constant: bool


@dataclass(frozen=True)
class BivariateState:
    count: int
    origin_x: float
    origin_y: float
    mean_x_shifted: float
    mean_y_shifted: float
    m2_x: float
    m2_y: float
    c_xy: float


@dataclass(frozen=True)
class BivariateSummary:
    count: int
    mean_x: float
    mean_y: float
    var_x: float
    var_y: float
    covariance: float
    correlation: float
    degenerate: bool
