"""Independent recursion, likelihood optimization, and holdout checks for GARCH."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy.optimize import minimize
from statsmodels.stats.diagnostic import acorr_ljungbox

from omniforge.core.exceptions import DataValidationError
from omniforge.forecasting import fit_garch11
from omniforge.forecasting.volatility import _objective


def _draw(omega: float, a: float, b: float, n: int, seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n + 400)
    h = np.empty_like(z)
    h[0] = omega / (1 - a - b)
    for i in range(1, len(z)):
        h[i] = omega + (a * z[i - 1] ** 2 + b) * h[i - 1]
    return 0.2 + z[400:] * np.sqrt(h[400:]), h[400:]


def _recursion(x: NDArray[np.float64], params: tuple[float, float, float, float]) -> NDArray[np.float64]:
    mu, omega, a, b = params
    h = np.empty_like(x)
    h[0] = omega / (1 - a - b)
    for t in range(1, len(x)):
        h[t] = omega + a * (x[t - 1] - mu) ** 2 + b * h[t - 1]
    return h


@pytest.mark.parametrize("params", [(-0.3, -0.7, 0.5, 0.6), (0.05, 0.55, 0.93, 0.14), (0.0, 0.0, 0.15, 0.4)])
def test_analytic_likelihood_gradient_matches_independent_perturbation(params: tuple[float, ...]) -> None:
    x, _ = _draw(0.05, 0.18, 0.75, 175, 11)

    def evaluate(q: NDArray[np.float64]) -> float:
        mu, g, p, w = map(float, q)
        h = _recursion(x, (mu, (1 - p) * math.exp(g), p * w, p * (1 - w)))
        return 0.5 * float(np.mean(np.log(h) + (x - mu) ** 2 / h))

    q = np.array(params)
    loss, gradient = _objective(q, x)
    expected = np.array([(evaluate(q + d) - evaluate(q - d)) / 2e-6 for d in np.eye(4) * 1e-6])
    assert loss == pytest.approx(evaluate(q), abs=1e-12)
    np.testing.assert_allclose(gradient, expected, atol=5e-8, rtol=5e-8)


def test_garch_reproduces_constrained_raw_unit_likelihood_and_forecast() -> None:
    x, truth = _draw(0.055, 0.18, 0.755, 5200, 513)
    x_train = x[:-80]
    fit = fit_garch11(x_train, diagnostic_lags=12)
    fitted_params = (fit.mean, fit.omega, fit.alpha, fit.beta)

    def loss(q: tuple[float, float, float, float]) -> float:
        mu, omega, a, b = q
        if a + b >= 1.0:
            return 1e5
        h = _recursion(x_train, (mu, omega, a, b))
        return 0.5 * float(np.mean(np.log(2 * math.pi * h) + (x_train - mu) ** 2 / h))

    oracle = minimize(
        loss,
        [0.2, 0.055, 0.18, 0.755],
        method="SLSQP",
        bounds=[(None, None), (1e-8, None), (0, 1), (0, 1)],
        constraints=[{"type": "ineq", "fun": lambda b: 1 - 1e-6 - b[2] - b[3]}],
        options={"ftol": 1e-12},
    )
    assert oracle.success
    assert fit.gaussian_log_likelihood / len(x_train) == pytest.approx(-oracle.fun, abs=1e-9)
    assert fitted_params == pytest.approx(tuple(oracle.x), abs=2e-5)
    assert fitted_params == pytest.approx((0.2, 0.055, 0.18, 0.755), abs=0.027)
    hist = _recursion(x_train, fitted_params)
    nxt = fit.omega + fit.alpha * (x_train[-1] - fit.mean) ** 2 + fit.beta * hist[-1]
    assert fit.next_variance == pytest.approx(nxt, abs=1e-13)
    assert abs(fit.next_variance - truth[-80]) < 0.10
    forecast = fit.predict(80)
    expected_v = fit.unconditional_variance + (nxt - fit.unconditional_variance) * (fit.alpha + fit.beta) ** np.arange(
        80
    )
    np.testing.assert_allclose(forecast.variance, expected_v, atol=1e-12)
    assert forecast.mean == (fit.mean,) * 80
    std = (x_train - fit.mean) / np.sqrt(hist)
    r, rsq = acorr_ljungbox(std, lags=[12]), acorr_ljungbox(std**2, lags=[12])
    diag = fit.residual_diagnostics
    assert diag.residual_ljung_box_statistic == pytest.approx(r["lb_stat"].iloc[0])
    assert diag.squared_residual_ljung_box_statistic == pytest.approx(rsq["lb_stat"].iloc[0])
    assert diag.residual_ljung_box_p_value == pytest.approx(r["lb_pvalue"].iloc[0])
    assert diag.squared_residual_ljung_box_p_value == pytest.approx(rsq["lb_pvalue"].iloc[0])


def test_volatility_is_affine_covariant_and_fit_does_not_use_future_rows() -> None:
    x, _ = _draw(0.05, 0.23, 0.7, 1600, 612)
    train = x[:1500].copy()
    fit = fit_garch11(train)
    scaled = fit_garch11(40 - 13 * train)
    train[-40:] += 900
    assert scaled.mean == pytest.approx(40 - 13 * fit.mean, rel=5e-8)
    assert scaled.alpha == pytest.approx(fit.alpha, abs=3e-7)
    assert scaled.beta == pytest.approx(fit.beta, abs=3e-7)
    np.testing.assert_allclose(np.array(scaled.predict(8).variance) / 169, fit.predict(8).variance, rtol=1e-6)
    assert fit.n_observations == len(train)
    assert fit.predict(1).variance == (fit.next_variance,)


def test_garch_model_and_chronology_fail_closed() -> None:
    x, _ = _draw(0.1, 0.12, 0.78, 90, 1)
    for values in (x[:49], np.ones(50), np.r_[x, np.nan], x[:, None], pd.Series(x, index=np.arange(len(x))[::-1])):
        with pytest.raises(DataValidationError):
            fit_garch11(values)
    for lags in (0, True, 90):
        with pytest.raises(DataValidationError, match="lags"):
            fit_garch11(x, diagnostic_lags=lags)
    fit = fit_garch11(x)
    for steps in (0, 10_001, True):
        with pytest.raises(DataValidationError, match="steps"):
            fit.predict(steps)
