"""Inference for two fixed models evaluated on the same untouched holdout.

A paired score-swap test targets exchangeability of the predictions under
within-unit model relabeling, not the weaker null of equal population scores.
DeLong instead compares two correlated ROC AUCs asymptotically on iid subjects.
Neither adjusts for model selection on this holdout or estimates retraining
variability. Positive differences mean a larger metric for the first model.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import (
    Alternative,
    cluster_codes,
    numeric_array,
    rng_for_seed,
    validate_alignment,
    validate_confidence,
    validate_draws,
)

Score = Callable[[NDArray[np.float64], NDArray[np.float64]], float]


@dataclass(frozen=True, slots=True)
class PairedPermutationResult:
    first_score: float
    second_score: float
    difference: float
    p_value: float
    alternative: Alternative
    resampling_unit: Literal["row", "cluster"]
    units: int
    permutations: int
    extreme_permutations: int
    exact: bool


@dataclass(frozen=True, slots=True)
class DeLongResult:
    first_auc: float
    second_auc: float
    difference: float
    standard_error: float
    p_value: float
    confidence_interval: tuple[float, float]
    confidence_level: float
    positives: int
    negatives: int


def _holdout_arrays(
    truth: ArrayLike, first: ArrayLike, second: ArrayLike, groups: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    validate_alignment(truth, first, second, groups)
    y = numeric_array(truth, dimensions=(1,), minimum_rows=2)
    a = numeric_array(first, dimensions=(1,), minimum_rows=2)
    b = numeric_array(second, dimensions=(1,), minimum_rows=2)
    if not y.size == a.size == b.size:
        raise DataValidationError("Truth and both prediction vectors must contain the same aligned observations.")
    y.flags.writeable = False
    return y, a, b


def _score(metric: Score, truth: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
    scores.flags.writeable = False
    try:
        value = float(metric(truth, scores))
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise DataValidationError("The metric is undefined on the observed or swapped scores.") from exc
    if not math.isfinite(value):
        raise DataValidationError("The metric is undefined on the observed or swapped scores.")
    return value


def paired_permutation_test(
    truth: ArrayLike, first: ArrayLike, second: ArrayLike, *, metric: Score,
    alternative: Alternative = "two-sided", clusters: ArrayLike | None = None,
    draws: int = 9_999, seed: int = 42, exact_max_units: int = 12,
) -> PairedPermutationResult:
    """Compare scores by swapping model labels independently within valid units.

    Provide clusters only when the complete vectors can be swapped jointly
    within each cluster and clusters are independent. The metric must be a
    deterministic scalar function defined on all relabelings. For losses,
    ``alternative="less"`` favors the first model. The exact cap is at most 16
    units; beyond it a seeded Monte Carlo p-value uses the plus-one correction.
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise DataValidationError("Unknown permutation-test alternative.")
    if isinstance(exact_max_units, bool) or not isinstance(exact_max_units, int) or not 0 <= exact_max_units <= 16:
        raise DataValidationError("Exact enumeration cap must be an integer between zero and 16.")
    validate_draws(draws, minimum=1)
    rng = rng_for_seed(seed)
    y, a, b = _holdout_arrays(truth, first, second, clusters)
    codes, units = (None, y.size) if clusters is None else cluster_codes(clusters, y.size, minimum=2)
    first_value, second_value = _score(metric, y, a), _score(metric, y, b)
    observed = first_value - second_value
    if not math.isfinite(observed):
        raise DataValidationError("The score difference is unrepresentable; rescale the metric.")

    def evidence(delta: float) -> float:
        return abs(delta) if alternative == "two-sided" else delta if alternative == "greater" else -delta

    exact = units <= exact_max_units
    permutations = 2**units if exact else draws
    masks = (np.asarray(bits, dtype=bool) for bits in product((False, True), repeat=units)) if exact else (
        rng.integers(0, 2, size=units, dtype=np.int8).astype(bool) for _ in range(draws)
    )
    threshold = evidence(observed)
    extreme = 0
    for mask in masks:
        swap = mask if codes is None else mask[codes]
        delta = _score(metric, y, np.where(swap, b, a)) - _score(metric, y, np.where(swap, a, b))
        if not math.isfinite(delta):
            raise DataValidationError("A swapped score difference is unrepresentable; rescale the metric.")
        extreme += int(evidence(delta) >= threshold)
    adjustment = 0 if exact else 1
    return PairedPermutationResult(
        first_value, second_value, observed, (extreme + adjustment) / (permutations + adjustment), alternative,
        "row" if codes is None else "cluster", units, permutations, extreme, exact,
    )


def _placements(positive: NDArray[np.float64], negative: NDArray[np.float64]) -> tuple[
    NDArray[np.intp], NDArray[np.intp]
]:
    # Twice each placement count. Subtract the two models before division
    # so that truly zero contrast variance does not become roundoff variance.
    neg = np.sort(negative)
    pos = np.sort(positive)
    p = np.searchsorted(neg, positive, "left") + np.searchsorted(neg, positive, "right")
    n = 2 * pos.size - np.searchsorted(pos, negative, "left") - np.searchsorted(pos, negative, "right")
    return p, n


def delong_auc_test(
    truth: ArrayLike, first: ArrayLike, second: ArrayLike, *, confidence: float = 0.95,
) -> DeLongResult:
    """Two-sided correlated-AUC z test using DeLong's placement covariance.

    Truth encodes the positive class as 1 and the negative class as 0. Scores
    need not be probabilities. At least two rows per class are required;
    zero estimated contrast variance is unavailable rather than significant.
    The returned Wald interval is not clipped to the parameter domain.
    """
    validate_confidence(confidence)
    y, a, b = _holdout_arrays(truth, first, second)
    if not ((y == 0) | (y == 1)).all():
        raise DataValidationError("DeLong analysis requires binary truth encoded as 0 and 1.")
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    if min(m, n) < 2:
        raise DataValidationError("DeLong analysis requires at least two observations in each class.")
    ap, an = _placements(a[pos], a[~pos])
    bp, bn = _placements(b[pos], b[~pos])
    auc_a, auc_b = float(ap.mean() / (2 * n)), float(bp.mean() / (2 * n))
    d_pos = ap - bp
    d_neg = an - bn
    delta = float(d_pos.mean() / (2 * n))
    v_pos = d_pos.var(ddof=1) / (m * (2 * n)**2) if np.ptp(d_pos) else 0
    v_neg = d_neg.var(ddof=1) / (n * (2 * m)**2) if np.ptp(d_neg) else 0
    se = math.sqrt(float(v_pos + v_neg))
    if not se > 0:
        raise DataValidationError("DeLong contrast variance is zero; the z test is undefined.")
    radius = float(norm.isf((1 - confidence) / 2)) * se
    return DeLongResult(auc_a, auc_b, delta, se, float(2 * norm.sf(abs(delta) / se)),
                        (delta - radius, delta + radius), confidence, m, n)
