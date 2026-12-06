"""Effect sizes and fixed-horizon inference for two numeric samples.

Every contrast is first sample minus second sample. Independent mean inference
uses Welch's approximation; paired inference assumes the rows are already
matched and uses a one-sample t analysis of the pair differences. Neither
handles clustered, time-dependent, or adaptively stopped observations.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import beta
from scipy.stats import t

from omniforge.core.exceptions import DataValidationError

Design = Literal["independent", "paired"]
Direction = Literal["higher", "lower"]


@dataclass(frozen=True, slots=True)
class MeanContrast:
    """Estimated first-minus-second mean and the sampling model used."""

    difference: float
    standard_error: float
    degrees_of_freedom: float
    design: Design
    first_size: int
    second_size: int


@dataclass(frozen=True, slots=True)
class EquivalenceResult:
    """Intersection-union TOST result with a two-sided 1 − 2α interval."""

    contrast: MeanContrast
    lower_margin: float
    upper_margin: float
    alpha: float
    p_lower: float
    p_upper: float
    p_value: float
    confidence_interval: tuple[float, float]
    equivalent: bool


@dataclass(frozen=True, slots=True)
class NonInferiorityResult:
    """One-sided non-inferiority result; the bound is on the contrast scale."""

    contrast: MeanContrast
    direction: Direction
    tolerated_loss: float
    null_boundary: float
    alpha: float
    p_value: float
    confidence_bound: float
    non_inferior: bool


def _sample(values: ArrayLike, minimum_size: int) -> NDArray[np.generic]:
    error = DataValidationError(
        f"Each sample must be a finite real numeric vector with at least {minimum_size} observations.",
        suggestions=["Check sample dimensions, missing values, and numeric types before analysis."],
    )
    # A masked array would otherwise silently contribute its hidden observations.
    if np.ma.is_masked(values):
        raise error
    try:
        array = np.asarray(values)
    except (ValueError, TypeError, OverflowError) as exc:
        raise error from exc
    if array.ndim != 1 or array.size < minimum_size or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise error
    return array


def cliffs_delta(first: ArrayLike, second: ArrayLike) -> float:
    """Estimate P(first > second) − P(first < second) across all cross-pairs.

    Ties contribute zero. Sorting and binary search avoid a Cartesian matrix.
    Python scalars preserve exact comparisons between integral array values and
    standard floating-point values without coercing both arrays to float64.
    """
    x = _sample(first, 1)
    y = _sample(second, 1)
    # Sort the smaller sample, flipping the sign if the orientation is reversed.
    sign = 1
    if x.size < y.size:
        x, y = y, x
        sign = -1
    ordered = sorted(y.tolist())
    count = sum(bisect_left(ordered, value) + bisect_right(ordered, value) - y.size for value in x.tolist())
    return float(sign * count / (x.size * y.size))


def _finite(value: float | np.floating, *, positive: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise DataValidationError(
            "The contrast has a degenerate or unrepresentable scale.",
            suggestions=["Check within-sample variability and consider rescaling the measurement units."],
        )
    return result


def _centered_moments(values: NDArray[np.longdouble]) -> tuple[np.longdouble, np.longdouble]:
    """Return mean relative to the first value and sample SD without squaring scale."""
    centered = values - values[0]
    scale = np.max(np.abs(centered))
    if scale == 0:
        return np.longdouble(0), np.longdouble(0)
    normalized = centered / scale
    return np.longdouble(normalized.mean() * scale), np.longdouble(normalized.std(ddof=1) * scale)


def hedges_g(first: ArrayLike, second: ArrayLike) -> float:
    """Independent-groups Hedges' g with pooled sample SD and exact J correction.

    This is the common-within-group-scale estimator, not a paired effect size.
    It is undefined when pooled within-group variance is zero.
    """
    x = _sample(first, 2).astype(np.longdouble)
    y = _sample(second, 2).astype(np.longdouble)
    df = x.size + y.size - 2
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        mx, sx = _centered_moments(x)
        my, sy = _centered_moments(y)
        pooled_sd = np.hypot(math.sqrt((x.size - 1) / df) * sx, math.sqrt((y.size - 1) / df) * sy)
        if not np.isfinite(pooled_sd) or pooled_sd <= 0:
            raise DataValidationError(
                "Pooled within-group variability is degenerate or unrepresentable.",
                suggestions=["Check group variability or rescale the measurement units."],
            )
        correction = math.sqrt(math.pi / (df / 2)) / beta((df - 1) / 2, 0.5)
        difference = (x[0] - y[0]) + (mx - my)
        return _finite(correction * difference / pooled_sd)


def _mean_contrast(first: ArrayLike, second: ArrayLike, design: Design) -> MeanContrast:
    if design not in ("independent", "paired"):
        raise DataValidationError("Design must be 'independent' or 'paired'.")
    x = _sample(first, 2).astype(np.longdouble)
    y = _sample(second, 2).astype(np.longdouble)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        if design == "paired":
            if x.size != y.size:
                raise DataValidationError(
                    "Paired inference requires the same number of observations in each sample.",
                    suggestions=["Align both samples by observation ID before calling the test."],
                )
            paired = x - y
            m, sd = _centered_moments(paired)
            difference = paired[0] + m
            se = sd / math.sqrt(x.size)
            df = float(x.size - 1)
        else:
            mx, sx = _centered_moments(x)
            my, sy = _centered_moments(y)
            difference = (x[0] - y[0]) + (mx - my)
            ex, ey = sx / math.sqrt(x.size), sy / math.sqrt(y.size)
            se = np.hypot(ex, ey)
            # Compute Welch df from ratios rather than squaring data-scale terms.
            df = float(1 / ((ex / se) ** 4 / (x.size - 1) + (ey / se) ** 4 / (y.size - 1)))
    return MeanContrast(
        _finite(difference), _finite(se, positive=True), _finite(df, positive=True), design, int(x.size), int(y.size),
    )


def _validate_alpha(alpha: float) -> None:
    if not 0 < alpha < 0.5:
        raise DataValidationError("Alpha must be strictly between zero and 0.5.")


def _studentized_gap(estimate: float, boundary: float, standard_error: float) -> float:
    gap = estimate - boundary
    if math.isfinite(gap):
        return gap / standard_error
    # Subtraction overflow requires opposite signs: scaling first cannot introduce cancellation.
    return estimate / standard_error - boundary / standard_error


def tost_equivalence(
    first: ArrayLike, second: ArrayLike, *, lower_margin: float, upper_margin: float,
    design: Design, alpha: float = 0.05,
) -> EquivalenceResult:
    """Test equivalence within pre-specified, possibly asymmetric margins.

    H₀ is mean difference ≤ lower_margin OR ≥ upper_margin. Both one-sided
    tests must reject at α; a non-significant test of zero is not equivalence.
    """
    _validate_alpha(alpha)
    if not (math.isfinite(lower_margin) and math.isfinite(upper_margin) and lower_margin < upper_margin):
        raise DataValidationError("Equivalence margins must be finite with lower_margin < upper_margin.")
    contrast = _mean_contrast(first, second, design)
    estimate, se, df = contrast.difference, contrast.standard_error, contrast.degrees_of_freedom
    p_lower = float(t.sf(_studentized_gap(estimate, lower_margin, se), df))
    p_upper = float(t.cdf(_studentized_gap(estimate, upper_margin, se), df))
    p_value = max(p_lower, p_upper)
    radius = float(t.isf(alpha, df)) * se
    interval = (_finite(estimate - radius), _finite(estimate + radius))
    return EquivalenceResult(contrast, lower_margin, upper_margin, alpha, p_lower, p_upper, p_value, interval,
                             p_value < alpha)


def non_inferiority_test(
    first: ArrayLike, second: ArrayLike, *, tolerated_loss: float, direction: Direction,
    design: Design, alpha: float = 0.05,
) -> NonInferiorityResult:
    """Test whether the first sample is no worse than the second by a given margin.

    Use ``direction="higher"`` for benefits (H₀: difference ≤ −loss), and
    ``direction="lower"`` for costs (H₀: difference ≥ +loss). Set the loss
    before examining results; non-inferiority is not a claim of equivalence.
    """
    _validate_alpha(alpha)
    if not math.isfinite(tolerated_loss) or tolerated_loss < 0:
        raise DataValidationError("The tolerated loss must be finite and non-negative.")
    if direction not in ("higher", "lower"):
        raise DataValidationError("Direction must be 'higher' or 'lower'.")
    contrast = _mean_contrast(first, second, design)
    estimate, se, df = contrast.difference, contrast.standard_error, contrast.degrees_of_freedom
    sign = 1 if direction == "higher" else -1
    boundary = -sign * tolerated_loss
    p_value = float(t.sf(sign * _studentized_gap(estimate, boundary, se), df))
    bound = _finite(estimate - sign * float(t.isf(alpha, df)) * se)
    return NonInferiorityResult(contrast, direction, tolerated_loss, boundary, alpha, p_value, bound, p_value < alpha)
