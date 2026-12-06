"""One-way cluster-robust OLS and restricted wild cluster bootstrap-t."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import norm, solve_triangular
from scipy.stats import t

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import (
    cluster_codes,
    numeric_array,
    rng_for_seed,
    validate_alignment,
    validate_confidence,
    validate_draws,
)


@dataclass(frozen=True, slots=True)
class ClusterOLSResult:
    coefficient_index: int
    estimate: float
    standard_error: float
    null_value: float
    statistic: float
    p_value: float
    confidence_interval: tuple[float, float]
    confidence_level: float
    degrees_of_freedom: int
    clusters: int
    rows: int
    small_cluster_warning: bool


@dataclass(frozen=True, slots=True)
class WildClusterResult:
    contrast: ClusterOLSResult
    p_value: float
    draws: int
    extreme_draws: int
    enumerated: bool
    null_bootstrap_standard_error: float


@dataclass(frozen=True, slots=True)
class _OLS:
    q: NDArray[np.float64]
    influence: NDArray[np.float64]
    residuals: NDArray[np.float64]
    codes: NDArray[np.intp]
    clusters: int
    correction: float
    estimate: float

    def standard_error(self, residuals: NDArray[np.float64]) -> float:
        scores = np.bincount(self.codes, weights=self.influence * residuals, minlength=self.clusters)
        if not np.isfinite(scores).all():
            raise DataValidationError("The cluster score is unrepresentable; consider rescaling the data.")
        se = self.correction * float(norm(scores))
        # Exact score cancellation can leave a nonzero floating-point residue.
        score_scale = float(norm(self.influence * residuals))
        if not math.isfinite(se) or not se > 32 * np.finfo(float).eps * score_scale:
            raise DataValidationError("Cluster contrast variance is zero or numerically degenerate.")
        return se


def _fit(
    design: ArrayLike, outcome: ArrayLike, clusters: ArrayLike, coefficient: int, *, minimum_clusters: int,
) -> _OLS:
    if isinstance(coefficient, bool) or not isinstance(coefficient, (int, np.integer)) or coefficient < 0:
        raise DataValidationError("Coefficient must be a valid positional design column index.")
    validate_alignment(design, outcome, clusters)
    x = numeric_array(design, dimensions=(2,), minimum_rows=3)
    y = numeric_array(outcome, dimensions=(1,), minimum_rows=3)
    n, p = x.shape
    if n != y.size or p >= n or coefficient >= p:
        raise DataValidationError("OLS requires aligned rows, positive residual degrees of freedom and a valid coefficient.")
    codes, units = cluster_codes(clusters, n, minimum=minimum_clusters)
    try:
        if np.linalg.matrix_rank(x) != p:
            raise DataValidationError("Cluster OLS requires a full column-rank design.")
        q, r = np.linalg.qr(x, mode="reduced")
        projected = q.T @ y
        beta = solve_triangular(r, projected)
        selector = np.zeros(p)
        selector[coefficient] = 1
        influence = q @ solve_triangular(r, selector, trans="T")
        residuals = y - q @ projected
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise DataValidationError("Could not solve the cluster OLS design at the available numeric precision.") from exc
    if not (np.isfinite(residuals).all() and np.isfinite(influence).all() and np.isfinite(beta).all()):
        raise DataValidationError("The OLS fit is unrepresentable; consider rescaling the design and outcome.")
    y_scale = float(norm(y))
    if float(norm(residuals)) <= 32 * np.finfo(float).eps * y_scale:
        raise DataValidationError("Cluster inference is undefined for an effectively exact OLS fit.")
    correction = math.sqrt((units / (units - 1)) * ((n - 1) / (n - p)))
    return _OLS(q, influence, residuals, codes, units, correction, float(beta[coefficient]))


def _summary(fit: _OLS, coefficient: int, null: float, confidence: float) -> ClusterOLSResult:
    if not math.isfinite(null):
        raise DataValidationError("The null coefficient must be finite.")
    se = fit.standard_error(fit.residuals)
    df = fit.clusters - 1
    statistic = (fit.estimate - null) / se
    radius = float(t.isf((1 - confidence) / 2, df)) * se
    bounds = fit.estimate - radius, fit.estimate + radius
    if not all(math.isfinite(v) for v in (statistic, *bounds)):
        raise DataValidationError("Cluster contrast inference is unrepresentable; consider rescaling the data.")
    return ClusterOLSResult(coefficient, fit.estimate, se, null, statistic, float(2 * t.sf(abs(statistic), df)),
                            bounds, confidence, df, fit.clusters, fit.codes.size, fit.clusters < 30)


def cluster_robust_ols(
    design: ArrayLike, outcome: ArrayLike, clusters: ArrayLike, *, coefficient: int,
    null: float = 0, confidence: float = 0.95,
) -> ClusterOLSResult:
    """OLS contrast with one-way CR1 standard errors and a t(G−1) reference.

    Include an intercept column if the model requires one; none is added.
    Clusters are assumed independent, with arbitrary dependence within each.
    The small-cluster flag is advisory, not proof of reliability above its cutoff.
    """
    validate_confidence(confidence)
    return _summary(_fit(design, outcome, clusters, coefficient, minimum_clusters=2), coefficient, null, confidence)


def wild_cluster_bootstrap_test(
    design: ArrayLike, outcome: ArrayLike, clusters: ArrayLike, *, coefficient: int,
    null: float = 0, confidence: float = 0.95, draws: int = 9_999, seed: int = 42,
    enumerate_max_clusters: int = 10,
) -> WildClusterResult:
    """Restricted wild cluster bootstrap-t (WCR, Rademacher weights, two-sided).

    Fit under the coefficient null for bootstrap generation, then refit the
    unrestricted model and use its CR1 SE for each draw. Enumeration removes
    Monte Carlo error, not finite-cluster approximation error. The returned
    contrast interval is CR1, not a bootstrap-inverted confidence interval.
    The null bootstrap SE is the exact conditional standard deviation of
    coefficient draws under independent unit-variance Rademacher weights.
    """
    validate_confidence(confidence)
    validate_draws(draws, minimum=100)
    rng = rng_for_seed(seed)
    if isinstance(enumerate_max_clusters, bool) or not isinstance(enumerate_max_clusters, int) or not 0 <= enumerate_max_clusters <= 14:
        raise DataValidationError("Enumeration cap must be an integer between zero and 14.")
    fit = _fit(design, outcome, clusters, coefficient, minimum_clusters=6)
    contrast = _summary(fit, coefficient, null, confidence)
    # w = X(X'X)^(-1)e_j. The restricted-fit adjustment adds w times
    # (beta_j - null) / (w'w) to the unrestricted residual vector.
    w_norm = float(norm(fit.influence))
    if not math.isfinite(w_norm) or w_norm == 0:
        raise DataValidationError("The restricted contrast cannot be computed at the available numeric precision.")
    restricted = fit.residuals + ((fit.estimate - null) / w_norm) * (fit.influence / w_norm)
    if not np.isfinite(restricted).all():
        raise DataValidationError("Restricted residuals are unrepresentable; consider rescaling the data.")
    enumerated = fit.clusters <= enumerate_max_clusters
    weights = (np.asarray(w, dtype=float) for w in product((-1, 1), repeat=fit.clusters)) if enumerated else (
        2 * rng.integers(0, 2, size=fit.clusters, dtype=np.int8) - 1 for _ in range(draws)
    )
    extreme = 0
    observed = abs(contrast.statistic)
    # Algebraically tied statistics can differ by roundoff after projection.
    tolerance = 32 * np.finfo(float).eps * max(1.0, observed)
    for weight in weights:
        perturbation = weight[fit.codes] * restricted
        delta = float(fit.influence @ perturbation)
        residuals = perturbation - fit.q @ (fit.q.T @ perturbation)
        simulated = delta / fit.standard_error(residuals)
        if not math.isfinite(simulated):
            raise DataValidationError("A wild bootstrap statistic is unrepresentable; consider rescaling the data.")
        extreme += int(abs(simulated) >= observed - tolerance)
    count = 2**fit.clusters if enumerated else draws
    adjustment = 0 if enumerated else 1
    # beta* - null = sum_g weight_g * sum_{i in g} influence_i * e0_i.
    # Conditional on the fixed design and restricted fit, its variance is
    # the squared norm of the cluster sums (no Monte Carlo needed).
    restricted_scores = np.bincount(fit.codes, weights=fit.influence * restricted, minlength=fit.clusters)
    if not np.isfinite(restricted_scores).all():
        raise DataValidationError("The null bootstrap standard error is unrepresentable.")
    null_se = float(norm(restricted_scores))
    if not math.isfinite(null_se):
        raise DataValidationError("The null bootstrap standard error is unrepresentable.")
    return WildClusterResult(contrast, (extreme + adjustment) / (count + adjustment), count, extreme, enumerated, null_se)
