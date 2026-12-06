"""Johansen cointegration rank tests and chronological VECM forecasts."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from omniforge.core.exceptions import DataValidationError, DependencyMissingError, ForecastingError
from omniforge.evaluation._inference_inputs import numeric_array

JohansenMethod = Literal["trace", "maxeig"]
VecmDeterministic = Literal["n", "ci", "co", "li", "lo", "coli", "colo", "cili", "cilo"]


def _count(value: int, minimum: int, maximum: int, name: str) -> int:
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or not minimum <= value <= maximum
    ):
        raise DataValidationError(f"{name} must be an integer between {minimum} and {maximum}.")
    return int(value)


def _data(levels: ArrayLike, lags: int) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    x = numeric_array(levels, dimensions=(2,), minimum_rows=30)
    rows, width = x.shape
    k = _count(lags, 0, (rows - 10) // max(width, 1) - 2, "Lagged difference order")
    if width < 2:
        raise DataValidationError("Cointegration analysis requires at least two time series.")
    if isinstance(levels, pd.DataFrame):
        idx = levels.index
        if not levels.columns.is_unique or not idx.is_unique or not idx.is_monotonic_increasing:
            raise DataValidationError("Levels must have distinct columns and a unique, increasing time index.")
        if isinstance(idx, (pd.DatetimeIndex, pd.TimedeltaIndex)) and idx.freq is None:
            with pd.option_context("future.infer_freq_returns_offset", True):
                if pd.infer_freq(idx) is None:
                    raise DataValidationError("A datetime time index must be regularly spaced without missing periods.")
        if isinstance(idx, pd.PeriodIndex) and not np.all(np.diff(idx.asi8) == idx.freq.n):
            raise DataValidationError("A period time index must not have missing periods.")
    # The backend forms and inverts moment matrices. Scale each series, but
    # do not translate: that would change the no-intercept model.
    scale = np.max(np.abs(x), axis=0)
    if np.any(scale == 0):
        raise DataValidationError("Cointegration levels cannot contain a constant series.")
    x /= scale
    if np.linalg.matrix_rank(x - x.mean(axis=0)) != width:
        raise DataValidationError("Cointegration levels must have full column rank after centering.")
    return x, scale, k


def _backend() -> Any:
    try:
        from statsmodels.tsa.vector_ar import vecm
    except ImportError as exc:
        raise DependencyMissingError(
            "Cointegration analysis requires statsmodels.",
            suggestions=["Install OmniForge with the forecasting extra."],
        ) from exc
    return vecm


@dataclass(frozen=True, slots=True)
class JohansenRankResult:
    rank: int
    null_ranks: tuple[int, ...]
    statistics: tuple[float, ...]
    critical_values: tuple[float, ...]
    method: JohansenMethod
    significance: float
    deterministic_order: int
    lagged_differences: int
    n_observations: int


def johansen_rank(
    levels: ArrayLike,
    *,
    deterministic_order: int,
    lagged_differences: int,
    method: JohansenMethod = "trace",
    significance: float = 0.05,
) -> JohansenRankResult:
    """Sequential Johansen tests on ordered levels, starting at null rank zero.

    Specify the detrending case independently of VECM deterministic terms:
    -1 = none, 0 = constant, 1 = linear trend. This does not determine how
    intercepts/trends belong in a subsequent VECM. The standard nonseasonal
    asymptotic critical tables cover up to twelve series. Precheck integration
    order, lag specification, stability, and residual serial dependence.
    """
    order = _count(deterministic_order, -1, 1, "Johansen deterministic order")
    if (
        method not in ("trace", "maxeig")
        or isinstance(significance, (bool, np.bool_))
        or significance not in (0.1, 0.05, 0.01)
    ):
        raise DataValidationError("Johansen requires method 'trace' or 'maxeig' and significance 0.1, 0.05, or 0.01.")
    x, _, k = _data(levels, lagged_differences)
    width = x.shape[1]
    if width > 12:
        raise DataValidationError("Johansen critical values are supported for at most twelve series.")
    tables = _backend()
    critical_value = tables.c_sjt if method == "trace" else tables.c_sja
    column = (0.1, 0.05, 0.01).index(significance)
    cutoff = np.array([critical_value(p, order)[column] for p in range(width, 0, -1)])
    try:
        # First residualize the specified deterministic trend. After aligning
        # Delta x_t with x_(t-1), partial out the lagged differences. Detrended
        # cases also remove a constant on the aligned window.
        if order >= 0:
            deterministic = np.polynomial.polynomial.polyvander(np.linspace(-1.0, 1.0, len(x)), order)
            q, _ = np.linalg.qr(deterministic, mode="reduced")
            x = x - q @ (q.T @ x)
        delta = np.diff(x, axis=0)
        changed, previous = delta[k:].copy(), x[k:-1].copy()
        n_eff = len(changed)
        nuisance = [delta[k - j : len(delta) - j] for j in range(1, k + 1)]
        if order >= 0:
            nuisance.append(np.ones((n_eff, 1)))
        if nuisance:
            design = np.column_stack(nuisance)
            if np.linalg.matrix_rank(design) < design.shape[1]:
                raise ForecastingError("Johansen lagged difference design is rank deficient.")
            q, _ = np.linalg.qr(design, mode="reduced")
            changed -= q @ (q.T @ changed)
            previous -= q @ (q.T @ previous)
        if min(np.linalg.matrix_rank(changed), np.linalg.matrix_rank(previous)) != width:
            raise ForecastingError("Johansen residualized levels or differences are rank deficient.")
        q_delta, _ = np.linalg.qr(changed, mode="reduced")
        q_level, _ = np.linalg.qr(previous, mode="reduced")
        correlation = np.linalg.svd(q_delta.T @ q_level, compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise ForecastingError(
            "Johansen reduced-rank regression failed; check lag order and series conditioning."
        ) from exc
    if not np.isfinite(correlation).all() or correlation[0] >= 1.0 - np.finfo(float).eps:
        raise ForecastingError("Johansen found a degenerate perfect canonical correlation.")
    individual = -n_eff * np.log1p(-(correlation**2))
    stat = np.cumsum(individual[::-1])[::-1] if method == "trace" else individual
    if not np.isfinite(stat).all() or not np.isfinite(cutoff).all():
        raise ForecastingError("Johansen rank test produced invalid statistics or critical values.")
    rank = next((i for i in range(width) if stat[i] <= cutoff[i]), width)
    performed = min(rank + 1, width)
    return JohansenRankResult(
        rank,
        tuple(range(performed)),
        tuple(map(float, stat[:performed])),
        tuple(map(float, cutoff[:performed])),
        method,
        significance,
        order,
        k,
        len(x),
    )


@dataclass(frozen=True, slots=True)
class VecmResidualDiagnostics:
    lags: int
    statistic: float
    degrees_of_freedom: int
    p_value: float


@dataclass(frozen=True, slots=True)
class VecmForecast:
    """Horizon-by-series means and marginal conditional prediction intervals."""

    mean: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    confidence_level: float


@dataclass(frozen=True, slots=True, eq=False)
class FittedVecm:
    rank: int
    lagged_differences: int
    deterministic: VecmDeterministic
    n_observations: int
    residual_diagnostics: VecmResidualDiagnostics
    _scale: NDArray[np.float64] = field(repr=False)
    _fit: Any = field(repr=False)

    @property
    def cointegrating_vectors(self) -> NDArray[np.float64]:
        """Spread loadings in input units (normalization is arbitrary)."""
        with np.errstate(over="ignore", invalid="ignore"):
            directions = np.asarray(self._fit.beta, dtype=float) / self._scale[:, None]
        if not np.isfinite(directions).all():
            raise ForecastingError("Cointegrating vectors exceed the supported numeric range.")
        return directions

    def predict(self, steps: int, *, confidence_level: float = 0.95) -> VecmForecast:
        """Predict from the training endpoint without observing forecast targets."""
        horizons = _count(steps, 1, 10_000, "Forecast steps")
        if (
            isinstance(confidence_level, (bool, np.bool_))
            or not isinstance(confidence_level, (int, float, np.floating))
            or not 0 < confidence_level < 1
        ):
            raise DataValidationError("VECM confidence level must be strictly between zero and one.")
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                path = tuple(
                    np.asarray(a, dtype=float) * self._scale
                    for a in self._fit.predict(
                        steps=horizons,
                        alpha=1 - float(confidence_level),
                    )
                )
        except (ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            raise ForecastingError("VECM forecast could not be computed.") from exc
        if len(path) != 3 or any(a.shape != (horizons, len(self._scale)) or not np.isfinite(a).all() for a in path):
            raise ForecastingError("VECM forecast produced an invalid numerical path.")
        for a in path:
            a.setflags(write=False)
        return VecmForecast(path[0], path[1], path[2], float(confidence_level))


def fit_vecm(
    levels: ArrayLike,
    *,
    rank: int,
    lagged_differences: int,
    deterministic: VecmDeterministic,
    whiteness_lags: int | None = None,
) -> FittedVecm:
    """Fit a VECM on regularly spaced training levels presumed I(1).

    Requires reduced rank 1..p-1. Rank 0 suggests differences; full rank
    suggests a stationary level model. Declare rank and deterministic terms
    explicitly; do not evaluate them on held-out rows. ``ci``/``li`` place a
    constant/trend in cointegration relations; ``co``/``lo`` put them outside.
    Reports a multivariate residual Portmanteau test, not a stability proof.
    Prediction intervals condition on the fit and Gaussian innovations; they
    do not include parameter, rank, or specification uncertainty.
    """
    if deterministic not in ("n", "ci", "co", "li", "lo", "coli", "colo", "cili", "cilo"):
        raise DataValidationError("Unsupported VECM deterministic specification.")
    x, scale, k = _data(levels, lagged_differences)
    r = _count(rank, 1, x.shape[1] - 1, "VECM cointegration rank")
    residual_rows = len(x) - k - 1
    lag = _count(
        max(10, k + 2) if whiteness_lags is None else whiteness_lags,
        k + 2,
        residual_rows - 1,
        "Residual whiteness test lags",
    )
    backend = _backend()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fitted = backend.VECM(x, k_ar_diff=k, coint_rank=r, deterministic=deterministic).fit()
            check = fitted.test_whiteness(nlags=lag, adjusted=True)
    except (RuntimeWarning, np.linalg.LinAlgError, ValueError) as exc:
        raise ForecastingError(
            "VECM fit or residual test failed; check lag order, rank, and series conditioning."
        ) from exc
    statistic, p_value, df = float(check.test_statistic), float(check.pvalue), int(check.df)
    if (
        not math.isfinite(statistic)
        or statistic < 0
        or not 0 <= p_value <= 1
        or df < 1
        or not all(np.isfinite(a).all() for a in (fitted.alpha, fitted.beta, fitted.gamma, fitted.sigma_u))
    ):
        raise ForecastingError("VECM fit produced invalid coefficients or residual diagnostics.")
    scale.setflags(write=False)
    return FittedVecm(r, k, deterministic, len(x), VecmResidualDiagnostics(lag, statistic, df, p_value), scale, fitted)
