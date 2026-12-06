"""Offline mean-shift segmentation and online Bayesian run-length filtering."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import gammaln, logsumexp

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import numeric_array

MAX_PELT_OBSERVATIONS = 20_000
MAX_BOCPD_OBSERVATIONS = 4_096


def _real(value: object, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise DataValidationError(f"{name} must be a finite real number.")
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise DataValidationError(f"{name} must be representable as a finite real number.") from exc
    if not math.isfinite(result) or (isinstance(value, Integral) and int(result) != value):
        raise DataValidationError(f"{name} must be a finite real number.")
    return result


@dataclass(frozen=True, slots=True)
class MeanSegment:
    """A half-open segment [start, stop) in input order."""

    start: int
    stop: int
    mean: float
    residual_sum_squares: float


@dataclass(frozen=True, slots=True)
class PeltResult:
    changepoints: tuple[int, ...]
    segments: tuple[MeanSegment, ...]
    objective: float
    penalty: float
    evaluated_segments: int


def pelt_mean(values: ArrayLike, *, penalty: float, min_segment_size: int = 2) -> PeltResult:
    """Minimize within-segment squared error plus a penalty per changepoint.

    Boundary indices are zero-based starts of new segments, not timestamps.
    The observations are ordered and regularly sampled, without gaps. Choose
    the penalty in squared outcome units in advance; this is not a p-value.
    PELT uses exact dynamic programming with candidate pruning, but its
    worst-case work remains quadratic. Ties prefer the earliest final split.
    """
    y = numeric_array(values, dimensions=(1,), minimum_rows=1)
    n = len(y)
    cost = _real(penalty, "PELT penalty")
    if cost <= 0:
        raise DataValidationError("PELT penalty must be strictly positive.")
    if (
        not isinstance(min_segment_size, (int, np.integer))
        or isinstance(min_segment_size, (bool, np.bool_))
        or not 1 <= min_segment_size <= n
        or n > MAX_PELT_OBSERVATIONS
    ):
        raise DataValidationError(
            f"PELT requires an integer segment size within the data and at most {MAX_PELT_OBSERVATIONS:,} observations."
        )
    minimum = int(min_segment_size)
    # Each candidate uses its first observation as a local anchor. Updating
    # Welford statistics avoids subtracting nearly equal prefix squares.
    wide = y.astype(np.longdouble)
    with np.errstate(over="ignore"):
        span = wide.max() - wide.min()
    if span > math.sqrt(np.finfo(float).max / n) / 2:
        raise DataValidationError("PELT observations exceed the supported squared-error range; rescale first.")
    best = np.full(n + 1, np.inf, dtype=np.longdouble)
    best[0] = 0
    predecessor = np.zeros(n + 1, dtype=np.intp)
    fitted_means = np.zeros(n + 1, dtype=np.longdouble)
    fitted_sse = np.zeros(n + 1, dtype=np.longdouble)
    active = np.array([0], dtype=np.intp)
    mean = np.zeros(n + 1, dtype=np.longdouble)
    sse = np.zeros(n + 1, dtype=np.longdouble)
    expiry = np.full(n + 1, n + 1, dtype=np.intp)
    evaluated = 0
    slack = 32 * n * np.finfo(np.longdouble).eps
    with np.errstate(over="ignore", invalid="ignore"):
        for stop, x in enumerate(wide, 1):
            active = active[expiry[active] > stop]
            lengths = stop - active
            shifted = x - wide[active]
            delta = shifted - mean[active]
            mean[active] += delta / lengths
            sse[active] += delta * (shifted - mean[active])
            eligible = active[lengths >= minimum]
            if not eligible.size:
                continue
            evaluated += int(eligible.size)
            base = best[eligible] + sse[eligible]
            total = base + np.where(eligible > 0, cost, 0.0)
            choice = int(np.argmin(total))
            start = eligible[choice]
            best[stop] = total[choice]
            predecessor[stop] = start
            fitted_means[stop] = mean[start] + wide[start]
            fitted_sse[stop] = sse[start]
            # When `stop` dominates a candidate, it cannot replace it for
            # another endpoint until that new segment could reach `minimum`.
            # Keep exact and near ties, rather than pruning on rounding noise.
            dominance = base - np.where(eligible == 0, cost, 0.0)
            margin = slack * np.maximum(np.abs(dominance), np.abs(best[stop]))
            retired = eligible[dominance - best[stop] > margin]
            expiry[retired] = np.minimum(expiry[retired], stop + minimum)
            if stop <= n - minimum:
                active = np.append(active, stop)
    if not np.isfinite(best[n]) or best[n] > np.finfo(float).max:
        raise DataValidationError("PELT objective cannot be represented; rescale the observations and penalty.")
    segments: list[MeanSegment] = []
    stop = n
    while stop:
        start = int(predecessor[stop])
        segments.append(MeanSegment(start, stop, float(fitted_means[stop]), float(fitted_sse[stop])))
        stop = start
    segments.reverse()
    return PeltResult(
        tuple(segment.start for segment in segments[1:]), tuple(segments), float(best[n]), cost, evaluated
    )


@dataclass(frozen=True, slots=True)
class BayesianChangepointSnapshot:
    """Filtered run-length probabilities immediately after an observation."""

    observations: int
    posterior: tuple[float, ...]
    map_run_length: int
    log_predictive_density: float | None

    def recent_boundary_probability(self, max_run_length: int) -> float:
        """Return posterior mass at run lengths 0 through the supplied age."""
        if (
            not isinstance(max_run_length, (int, np.integer))
            or isinstance(max_run_length, (bool, np.bool_))
            or not 0 <= max_run_length <= self.observations
        ):
            raise DataValidationError("Boundary age must be an integer from zero to the number of observations.")
        return min(1.0, math.fsum(self.posterior[: max_run_length + 1]))


class BayesianOnlineChangepoint:
    """Exact run-length filter with geometric hazard and Gaussian segments.

    Independent segment parameters have a Normal–Inverse-Gamma prior:
    variance ~ InverseGamma(alpha, beta), mean | variance ~ N(mean, variance/kappa).
    Following the after-observation boundary convention, state 0 has prior
    probability `hazard` at every update. Use short-run posterior mass or the
    MAP run length to detect shifts, not the constant probability at state 0.
    This uses full support up to the explicit limit; no mass is silently dropped.
    """

    def __init__(
        self,
        *,
        hazard: float,
        prior_mean: float = 0.0,
        prior_kappa: float = 1.0,
        prior_alpha: float = 2.0,
        prior_beta: float = 1.0,
        max_observations: int = MAX_BOCPD_OBSERVATIONS,
    ) -> None:
        h = _real(hazard, "BOCPD hazard")
        mean = _real(prior_mean, "BOCPD prior mean")
        kappa = _real(prior_kappa, "BOCPD prior kappa")
        alpha = _real(prior_alpha, "BOCPD prior alpha")
        beta = _real(prior_beta, "BOCPD prior beta")
        if not 0 < h < 1 or not 1e-8 <= kappa <= 1e8 or not 1e-8 <= alpha <= 1e8 or beta <= 0:
            raise DataValidationError(
                "BOCPD needs a hazard in (0, 1), kappa and alpha in [1e-8, 1e8], and a positive beta."
            )
        if (
            not isinstance(max_observations, (int, np.integer))
            or isinstance(max_observations, (bool, np.bool_))
            or not 1 <= max_observations <= MAX_BOCPD_OBSERVATIONS
        ):
            raise DataValidationError(
                f"BOCPD limit must be an integer from 1 to {MAX_BOCPD_OBSERVATIONS:,} observations."
            )
        self._max_observations = int(max_observations)
        self._log_hazard = math.log(h)
        self._log_growth = math.log1p(-h)
        self._log_posterior: NDArray[np.float64] = np.array([0.0])
        self._origin = mean
        self._prior = (0.0, kappa, alpha, beta)
        self._mean, self._kappa, self._alpha, self._beta = (np.array([item]) for item in self._prior)
        self._log_predictive: float | None = None

    def snapshot(self) -> BayesianChangepointSnapshot:
        posterior = np.exp(self._log_posterior)
        return BayesianChangepointSnapshot(
            len(posterior) - 1, tuple(map(float, posterior)), int(np.argmax(posterior)), self._log_predictive
        )

    def update(self, observation: float) -> BayesianChangepointSnapshot:
        """Consume one finite observation; invalid updates leave state unchanged."""
        if len(self._log_posterior) - 1 >= self._max_observations:
            raise DataValidationError("BOCPD observation limit reached; start a new explicitly initialized stream.")
        x = _real(observation, "BOCPD observation") - self._origin
        # The predictive density is Student-t with 2*alpha degrees of freedom.
        # Evaluate in log space even when raw predictive weights underflow.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            delta = x - self._mean
            log_scale = math.log(2.0) + np.log(self._beta) + np.log1p(1 / self._kappa)
            tail = np.logaddexp(0.0, 2 * np.log(np.abs(delta)) - log_scale)
            pred = (
                gammaln(self._alpha + 0.5)
                - gammaln(self._alpha)
                - 0.5 * (math.log(math.pi) + log_scale)
                - (self._alpha + 0.5) * tail
            )
            joint = self._log_posterior + pred
            peak = np.max(joint)
            relative = joint - peak
            mass = float(logsumexp(relative))
            normalizer = float(peak + mass)
            kappa = self._kappa + 1
            mean = self._mean + delta / kappa
            beta = self._beta + (self._kappa / kappa * delta) * (0.5 * delta)
        if not math.isfinite(normalizer) or not np.isfinite(mean).all() or not np.isfinite(beta).all():
            raise DataValidationError("BOCPD update exceeds numerical range; rescale the observations and prior.")
        # Boundary immediately after x: all predecessor states share h, so
        # normalize before applying it and preserve the empty run's prior.
        self._log_posterior = np.concatenate(([self._log_hazard], relative - mass + self._log_growth))
        prior_mean, prior_kappa, prior_alpha, prior_beta = self._prior
        self._mean = np.concatenate(([prior_mean], mean))
        self._kappa = np.concatenate(([prior_kappa], kappa))
        self._alpha = np.concatenate(([prior_alpha], self._alpha + 0.5))
        self._beta = np.concatenate(([prior_beta], beta))
        self._log_predictive = normalizer
        return self.snapshot()
