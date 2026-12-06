"""Linear natural-effect mediation and risk-ratio confounding sensitivity."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import numeric_array, validate_alignment


@dataclass(frozen=True, slots=True)
class EValueResult:
    """E-values for a risk ratio and, if supplied, its confidence interval."""

    risk_ratio: float
    point_e_value: float
    confidence_interval_e_value: float | None


def _risk_ratio(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise DataValidationError("Risk ratios must be positive finite numbers on the risk-ratio scale.")
    try:
        ratio = float(value)
    except (ValueError, OverflowError) as exc:
        raise DataValidationError("Risk ratio exceeds the supported numeric range.") from exc
    if not 0 < ratio < math.inf:
        raise DataValidationError("Risk ratios must be positive finite numbers on the risk-ratio scale.")
    return ratio


def _strength(ratio: float) -> float:
    rr = max(ratio, 1 / ratio)
    # Factor the square root to avoid an overflowing product of two ratios.
    result = rr * (1.0 + math.sqrt((rr - 1.0) / rr))
    if not math.isfinite(result):
        raise DataValidationError("The implied E-value exceeds the supported numeric range.")
    return result


def e_value(risk_ratio: float, *, confidence_interval: tuple[float, float] | None = None) -> EValueResult:
    """VanderWeele–Ding E-values for a risk ratio, not an odds or hazard ratio.

    The E-value is the minimum common strength of the treatment-confounder
    and outcome-confounder associations (conditional on measured adjustment)
    needed to explain away the estimate, or to move its CI to the null.
    It does not address other biases or establish that confounding is absent.
    """
    ratio = _risk_ratio(risk_ratio)
    bound = None
    if confidence_interval is not None:
        if not isinstance(confidence_interval, (tuple, list)) or len(confidence_interval) != 2:
            raise DataValidationError("A risk-ratio confidence interval must contain exactly two endpoints.")
        lower, upper = (_risk_ratio(x) for x in confidence_interval)
        if not lower <= ratio <= upper:
            raise DataValidationError("The ordered confidence interval must contain the risk ratio.")
        bound = 1.0 if lower <= 1.0 <= upper else _strength(lower if lower > 1.0 else upper)
    return EValueResult(ratio, _strength(ratio), bound)


@dataclass(frozen=True, slots=True)
class MediationEffect:
    estimate: float
    standard_error: float
    confidence_interval: tuple[float, float]


@dataclass(frozen=True, slots=True)
class LinearMediationResult:
    """Pure natural direct, total natural indirect, and summed total effects."""

    natural_direct: MediationEffect
    natural_indirect: MediationEffect
    total: MediationEffect
    direct_indirect_covariance: float
    confidence_level: float
    n_control: int
    n_treated: int
    mediator_support_overlaps: bool


def _scaled_columns(values: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    scale = np.max(np.abs(values), axis=0, keepdims=True)
    scale[scale == 0] = 1.0
    normalized = values / scale
    return normalized - normalized.mean(axis=0), scale[0]


def _regress(design: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return OLS coefficients and their joint estimating-equation contributions."""
    if design.shape[0] <= design.shape[1] + 1:
        raise DataValidationError("Mediation has too few observations for its regression design.")
    try:
        left, singular, right = np.linalg.svd(design, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise DataValidationError("Mediation design decomposition did not converge.") from exc
    if singular[-1] <= singular[0] * max(1e-12, np.finfo(float).eps * max(design.shape)):
        raise DataValidationError(
            "Mediation design is rank deficient or ill-conditioned.",
            suggestions=["Check treatment and mediator variation and remove collinear adjustment columns."],
        )
    inverse = (right.T / singular) @ left.T
    coefficient = inverse @ y
    return coefficient, inverse * (y - design @ coefficient)


def linear_mediation(
    treatment: ArrayLike,
    mediator: ArrayLike,
    outcome: ArrayLike,
    *,
    covariates: ArrayLike | None = None,
    confidence_level: float = 0.95,
) -> LinearMediationResult:
    """Estimate average natural effects for binary A and a continuous M and Y.

    Fit E[M|A,C] and E[Y|A,M,C] by OLS, with an A:M interaction in the
    outcome model. Average over the observed pretreatment covariates. Report
    E[Y(1,M(0))-Y(0,M(0))] and E[Y(1,M(1))-Y(1,M(0))]. Wald intervals use a
    joint IID sandwich delta method, including the empirical covariate mean.

    Identification requires consistency, positivity, conditional exchangeability
    for A–M, A–Y and M–Y, no exposure-induced M–Y confounder, and correct
    model specification. The marginal mediator overlap flag is only a coarse
    diagnostic; it cannot establish conditional positivity. The estimator is
    not intended for clustered data, binary outcomes, or nonlinear effects.
    """
    if (
        isinstance(confidence_level, (bool, np.bool_))
        or not isinstance(confidence_level, Real)
        or not 0.0 < confidence_level < 1.0
    ):
        raise DataValidationError("Mediation confidence level must be a real number strictly between zero and one.")
    validate_alignment(treatment, mediator, outcome, covariates)
    a, m, y = (numeric_array(x, dimensions=(1,), minimum_rows=6) for x in (treatment, mediator, outcome))
    n = len(a)
    if m.shape != a.shape or y.shape != a.shape or not np.isin(a, [0.0, 1.0]).all():
        raise DataValidationError("Mediation requires equal-length inputs and treatment coded 0/1.")
    treated = a == 1
    n_treated = int(np.count_nonzero(treated))
    if min(n_treated, n - n_treated) < 3:
        raise DataValidationError("Mediation requires at least three observations per treatment arm.")
    if covariates is None:
        c = np.empty((n, 0), dtype=np.float64)
    else:
        c = numeric_array(covariates, dimensions=(1, 2), minimum_rows=n)
        if len(c) != n:
            raise DataValidationError("Mediation adjustment rows must match the treatment rows.")
        c, _ = _scaled_columns(c.reshape(n, -1))
    ms, _ = _scaled_columns(m[:, None])
    ys, y_scale = _scaled_columns(y[:, None])
    m_scaled = ms[:, 0]
    ones = np.ones(n)
    b, b_influence = _regress(np.column_stack((ones, a, c)), m_scaled)
    t, t_influence = _regress(np.column_stack((ones, a, m_scaled, a * m_scaled, c)), ys[:, 0])
    c_mean = c.mean(axis=0)
    m0 = b[0] + c_mean @ b[2:]
    nde = t[1] + t[3] * m0
    mediator_slope = t[2] + t[3]
    nie = mediator_slope * b[1]
    # Stacking by row preserves covariance between the two regression scores
    # and the plug-in empirical standardization distribution.
    m0_influence = b_influence[0] + c_mean @ b_influence[2:] + (c @ b[2:] - (m0 - b[0])) / n
    d = t_influence[1] + m0 * t_influence[3] + t[3] * m0_influence
    i = b[1] * (t_influence[2] + t_influence[3]) + mediator_slope * b_influence[1]
    critical = float(norm.isf((1.0 - confidence_level) / 2.0))
    scale = float(y_scale[0])

    def summarize(value: float, influence: NDArray[np.float64]) -> MediationEffect:
        estimate = float(value) * scale
        se = float(np.linalg.norm(influence)) * scale
        interval = (estimate - critical * se, estimate + critical * se)
        if not all(math.isfinite(x) for x in (estimate, se, *interval)):
            raise DataValidationError("Mediation results exceed numeric range; rescale the outcome.")
        return MediationEffect(estimate, se, interval)

    covariance = float(d @ i) * scale * scale
    if not math.isfinite(covariance):
        raise DataValidationError("Mediation covariance exceeds numeric range; rescale the outcome.")
    controls, exposed = m[~treated], m[treated]
    overlap = bool(min(controls.max(), exposed.max()) > max(controls.min(), exposed.min()))
    return LinearMediationResult(
        summarize(float(nde), d),
        summarize(float(nie), i),
        summarize(float(nde + nie), d + i),
        covariance,
        float(confidence_level),
        n - n_treated,
        n_treated,
        overlap,
    )
