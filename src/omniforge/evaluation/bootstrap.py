"""Fixed-horizon confidence intervals with explicit row or cluster resampling."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr, ndtri

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import (
    cluster_codes,
    numeric_array,
    rng_for_seed,
    validate_alignment,
    validate_confidence,
    validate_draws,
)

Statistic = Callable[[NDArray[np.float64]], float]


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    estimate: float
    lower: float
    upper: float
    confidence_level: float
    method: Literal["bca", "cluster_percentile"]
    units: int
    draws: int
    quantile_levels: tuple[float, float]
    bias_correction: float | None = None
    acceleration: float | None = None


def _statistic(statistic: Statistic, sample: NDArray[np.float64]) -> float:
    sample.flags.writeable = False
    try:
        value = float(statistic(sample))
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise DataValidationError("The statistic is undefined on the data or a required resample.") from exc
    if not math.isfinite(value):
        raise DataValidationError("The statistic is undefined on the data or a required resample.")
    return value


def _interval(draws: NDArray[np.float64], lower: float, upper: float) -> tuple[float, float]:
    resolution = 1 / (draws.size + 1)
    if not resolution <= lower < upper <= 1 - resolution:
        raise DataValidationError(
            "Bootstrap quantiles are outside the supported Monte Carlo resolution.",
            suggestions=["Increase the draw count or choose a lower confidence level."],
        )
    if float(draws.min()) == float(draws.max()):
        raise DataValidationError("The bootstrap statistic is constant across resamples; the interval is unavailable.")
    bounds = np.quantile(draws, [lower, upper])
    return float(bounds[0]), float(bounds[1])


def bca_interval(
    observations: ArrayLike, statistic: Statistic, *, confidence: float = 0.95, draws: int = 9_999, seed: int = 42,
) -> BootstrapInterval:
    """Bias-corrected and accelerated bootstrap for iid rows (Efron, 1987).

    A row can contain multiple matched measurements. The same deterministic
    statistic must be defined on the original sample, resamples, and all
    delete-one-row jackknife samples. Clustered/time-series data need a design
    suited to those units; this function does not repair dependence.
    """
    validate_confidence(confidence)
    validate_draws(draws, minimum=100)
    rng = rng_for_seed(seed)
    x = numeric_array(observations, dimensions=(1, 2), minimum_rows=3)
    n = x.shape[0]
    estimate = _statistic(statistic, x)
    simulated = np.fromiter(
        (_statistic(statistic, x[rng.integers(n, size=n)]) for _ in range(draws)), dtype=np.float64, count=draws,
    )
    # Split ties at the observed estimate evenly for the reference percentile.
    less = np.count_nonzero(simulated < estimate)
    equal = np.count_nonzero(simulated == estimate)
    proportion = (less + 0.5 * equal) / draws
    if not 0 < proportion < 1:
        raise DataValidationError("BCa bias correction is undefined at the boundary of the bootstrap distribution.")
    bias = float(ndtri(proportion))
    omitted = np.fromiter(
        (_statistic(statistic, np.concatenate((x[:i], x[i + 1:]))) for i in range(n)), dtype=np.float64, count=n,
    )
    # Normalize before taking powers; acceleration is invariant to positive scale.
    scale = float(np.abs(omitted).max())
    if scale == 0 or float(omitted.min()) == float(omitted.max()):
        raise DataValidationError("BCa acceleration is undefined for a constant jackknife statistic.")
    normalized = omitted / scale
    influence = normalized.mean() - normalized
    norm = math.sqrt(float(np.dot(influence, influence)))
    if norm == 0:
        raise DataValidationError("BCa acceleration is undefined at the available numeric precision.")
    acceleration = float(np.sum((influence / norm) ** 3) / 6)
    tail = (1 - confidence) / 2
    shifted = bias + ndtri([tail, 1 - tail])
    denominator = 1 - acceleration * shifted
    if (denominator <= 0).any():
        raise DataValidationError("BCa quantile mapping crosses a singularity; the interval is unavailable.")
    adjusted = ndtr(bias + shifted / denominator)
    lower, upper = _interval(simulated, float(adjusted[0]), float(adjusted[1]))
    return BootstrapInterval(estimate, lower, upper, confidence, "bca", n, draws,
                             (float(adjusted[0]), float(adjusted[1])), bias, acceleration)


def cluster_bootstrap_interval(
    observations: ArrayLike, clusters: ArrayLike, statistic: Statistic, *,
    confidence: float = 0.95, draws: int = 9_999, seed: int = 42,
) -> BootstrapInterval:
    """Percentile interval that resamples complete independent clusters.

    A selected cluster is copied with all its rows; duplicate draws duplicate
    those rows. Unequal cluster sizes lead to varying row counts. A row mean
    therefore remains row-weighted, not an equally weighted cluster mean.
    The estimator and the adequacy of the number of independent clusters must
    be justified by the caller (a technical minimum is not a coverage claim).
    """
    validate_confidence(confidence)
    validate_draws(draws, minimum=100)
    rng = rng_for_seed(seed)
    validate_alignment(observations, clusters)
    x = numeric_array(observations, dimensions=(1, 2), minimum_rows=3)
    codes, units = cluster_codes(clusters, x.shape[0], minimum=3)
    ordered = np.argsort(codes, kind="stable")
    members = np.split(ordered, np.cumsum(np.bincount(codes))[:-1])
    estimate = _statistic(statistic, x)
    simulated = np.fromiter(
        (_statistic(statistic, x[np.concatenate([members[g] for g in rng.integers(units, size=units)])])
         for _ in range(draws)), dtype=np.float64, count=draws,
    )
    tail = (1 - confidence) / 2
    lower, upper = _interval(simulated, tail, 1 - tail)
    return BootstrapInterval(estimate, lower, upper, confidence, "cluster_percentile", units, draws, (tail, 1 - tail))
