"""Stationary constant-mean GARCH(1,1) with Gaussian quasi-likelihood."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import chi2

from omniforge.core.exceptions import DataValidationError, ForecastingError
from omniforge.evaluation._inference_inputs import numeric_array

MAX_GARCH_OBSERVATIONS = 200_000
_PERSISTENCE_MAX = 1.0 - 1e-6


@dataclass(frozen=True, slots=True)
class GarchResidualDiagnostics:
    lags: int
    residual_ljung_box_statistic: float
    residual_ljung_box_p_value: float
    squared_residual_ljung_box_statistic: float
    squared_residual_ljung_box_p_value: float


@dataclass(frozen=True, slots=True)
class GarchForecast:
    mean: tuple[float, ...]
    variance: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Garch11Fit:
    mean: float
    omega: float
    alpha: float
    beta: float
    unconditional_variance: float
    next_variance: float
    n_observations: int
    gaussian_log_likelihood: float
    residual_diagnostics: GarchResidualDiagnostics
    stationarity_bound_active: bool

    def predict(self, steps: int) -> GarchForecast:
        """Forecast the conditional mean and expected variance by horizon."""
        if not isinstance(steps, (int, np.integer)) or isinstance(steps, (bool, np.bool_)) or not 1 <= steps <= 10_000:
            raise DataValidationError("GARCH forecast steps must be an integer from one to 10000.")
        var = self.next_variance
        forecast = [var]
        persistence = self.alpha + self.beta
        for _ in range(1, steps):
            var = self.omega + persistence * var
            forecast.append(var)
        if not all(math.isfinite(v) and v > 0 for v in forecast):
            raise ForecastingError("GARCH forecast variance exceeds the supported numeric range.")
        return GarchForecast((self.mean,) * steps, tuple(forecast))


def _volatility(
    q: NDArray[np.float64],
    x: NDArray[np.float64],
    *,
    derivatives: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]:
    mu, log_v, persistence, weight = q
    unconditional = math.exp(log_v)
    omega = (1 - persistence) * unconditional
    beta = persistence * (1 - weight)
    alpha = persistence * weight
    residual = x - mu
    lagged_square = residual[:-1] ** 2
    h = np.empty_like(x)
    h[0] = unconditional
    h[1:] = lfilter([1], [1, -beta], omega + alpha * lagged_square, zi=[beta * unconditional])[0]
    if not derivatives:
        return residual, h, None
    initial = np.array([0.0, unconditional, 0.0, 0.0])[:, None]
    forcing = np.vstack(
        (
            -2 * alpha * residual[:-1],
            np.full(len(x) - 1, omega),
            -unconditional + weight * lagged_square + (1 - weight) * h[:-1],
            persistence * (lagged_square - h[:-1]),
        )
    )
    derivative = lfilter([1], [1, -beta], forcing, axis=1, zi=beta * initial)[0]
    return residual, h, np.column_stack((initial, derivative))


def _objective(q: NDArray[np.float64], x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    residual, h, derivative = _volatility(q, x, derivatives=True)
    assert derivative is not None
    normalized_square = residual * (residual / h)
    gradient = (derivative @ ((1 - normalized_square) / h)) / (2 * len(x))
    gradient[0] -= (residual / h).mean()
    return float(0.5 * np.mean(np.log(h) + normalized_square)), gradient


def _ljung_box(values: NDArray[np.float64], lags: int) -> tuple[float, float]:
    n = len(values)
    v = values - values.mean()
    size = float(v @ v)
    if not math.isfinite(size) or size <= np.finfo(float).tiny:
        raise ForecastingError("GARCH standardized residual diagnostics require nondegenerate values.")
    terms = ((float(v[j:] @ v[:-j]) / size) ** 2 / (n - j) for j in range(1, lags + 1))
    statistic = n * (n + 2) * math.fsum(terms)
    return statistic, float(chi2.sf(statistic, df=lags))


def fit_garch11(returns: ArrayLike, *, diagnostic_lags: int = 10) -> Garch11Fit:
    """Fit a chronological series of returns, not price levels.

    Initialize conditional variance at its stationary value, then maximize
    Gaussian quasi-likelihood. Enforce omega > 0, alpha/beta >= 0, and
    alpha + beta <= 1 - 1e-6. A homoskedastic optimum uses alpha = beta = 0.
    Residual tests use unadjusted asymptotic Ljung–Box reference p-values;
    they are diagnostics, not model selection or calibrated model-fit tests.
    """
    x = numeric_array(returns, dimensions=(1,), minimum_rows=50)
    if len(x) > MAX_GARCH_OBSERVATIONS:
        raise DataValidationError(f"GARCH supports at most {MAX_GARCH_OBSERVATIONS:,} training observations.")
    if isinstance(returns, pd.Series):
        idx = returns.index
        if not idx.is_unique or not idx.is_monotonic_increasing:
            raise DataValidationError("GARCH returns index must be unique and increasing.")
    if (
        not isinstance(diagnostic_lags, (int, np.integer))
        or isinstance(diagnostic_lags, (bool, np.bool_))
        or not 1 <= diagnostic_lags <= min(100, len(x) // 5)
    ):
        raise DataValidationError("GARCH diagnostic lags must be an integer from one to min(100, observations // 5).")
    magnitude = float(np.max(np.abs(x)))
    if magnitude == 0:
        raise DataValidationError("GARCH requires varying returns.")
    x /= magnitude
    center = float(np.mean(x))
    x -= center
    spread = float(np.std(x))
    if not math.isfinite(spread) or spread <= np.finfo(float).eps:
        raise DataValidationError("GARCH requires nonconstant returns relative to their numeric scale.")
    x /= spread
    scale = magnitude * spread
    units = scale * scale
    if not 0 < units < math.inf:
        raise DataValidationError("GARCH returns variance is outside the supported numeric range; rescale first.")
    homoskedastic = np.array([float(x.mean()), 0.0, 0.0, 0.0])
    best_loss, _ = _objective(homoskedastic, x)
    best = homoskedastic
    fits = 0
    for persistence, weight in ((0.18, 0.4), (0.63, 0.6), (0.9, 0.12), (0.98, 0.07)):
        # Bound the standardized nuisance scale only to keep the likelihood
        # representable during line searches. Reject a scale-boundary optimum.
        fitted = minimize(
            _objective,
            [0.0, 0.0, persistence, weight],
            args=(x,),
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None), (-18, 18), (0, _PERSISTENCE_MAX), (0, 1)],
            options={"ftol": 1e-13, "gtol": 2e-7, "maxiter": 500, "maxls": 40},
        )
        if not fitted.success or not np.isfinite(fitted.x).all() or not math.isfinite(fitted.fun):
            continue
        fits += 1
        if fitted.fun < best_loss - 1e-10:
            best_loss, best = float(fitted.fun), np.asarray(fitted.x, dtype=float)
    if not fits or abs(best[1]) >= 18 - 1e-8:
        raise ForecastingError("GARCH likelihood optimization did not converge to a supported fit.")
    residual, h, _ = _volatility(best, x, derivatives=False)
    mu, log_v, p, w = map(float, best)
    stationary = math.exp(log_v) * units
    omega, alpha, beta = (1 - p) * stationary, p * w, p * (1 - w)
    next_variance = omega + units * (alpha * float(residual[-1]) ** 2 + beta * float(h[-1]))
    log_likelihood = -len(x) * (best_loss + 0.5 * math.log(2 * math.pi) + math.log(scale))
    fitted_mean = (center + spread * mu) * magnitude
    if not all(math.isfinite(v) and v > 0 for v in (stationary, omega, next_variance)) or not math.isfinite(
        fitted_mean
    ):
        raise ForecastingError("GARCH estimated variance or mean exceeds the supported numeric range.")
    standardized = residual / np.sqrt(h)
    lb, p_lb = _ljung_box(standardized, diagnostic_lags)
    lb2, p_lb2 = _ljung_box(standardized**2, diagnostic_lags)
    return Garch11Fit(
        fitted_mean,
        omega,
        alpha,
        beta,
        stationary,
        next_variance,
        len(x),
        log_likelihood,
        GarchResidualDiagnostics(diagnostic_lags, lb, p_lb, lb2, p_lb2),
        p >= _PERSISTENCE_MAX - 1e-8,
    )
