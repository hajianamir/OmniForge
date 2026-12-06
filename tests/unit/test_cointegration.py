"""Chronological VECM recursion and independent canonical root checks."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy.linalg import eigh

from omniforge.core.exceptions import DataValidationError
from omniforge.forecasting import fit_vecm, johansen_rank
from omniforge.forecasting.cointegration import JohansenMethod


def _process(n: int, seed: int = 171) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    beta = np.array([1.0, -2.0])
    alpha = np.array([-0.37, 0.12])
    gamma = np.array([[0.15, -0.03], [0.1, 0.22]])
    z = np.zeros((n + 100, 2))
    for t in range(2, len(z)):
        z[t] = z[t - 1] + alpha * (z[t - 1] @ beta) + (z[t - 1] - z[t - 2]) @ gamma + rng.normal(size=2)
    return z[100:]


def _reduced_rank(
    x: NDArray[np.float64], k: int, order: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Explicit time-aligned rows and generalized eigenvalues of moments."""
    if order != -1:
        # OLS per variable with a Vandermonde basis in chronological row time.
        tr = np.vander(np.arange(len(x), dtype=float), N=order + 1)
        x = x - tr @ np.linalg.lstsq(tr, x, rcond=None)[0]
    y = np.array([x[t] - x[t - 1] for t in range(k + 1, len(x))])
    lv = np.array([x[t - 1] for t in range(k + 1, len(x))])
    lag = np.array([[val for a in range(1, k + 1) for val in x[t - a] - x[t - a - 1]] for t in range(k + 1, len(x))])
    if order >= 0:
        lag = np.c_[lag, np.ones(len(lag))]
    delta_res = y - lag @ np.linalg.lstsq(lag, y, rcond=None)[0]
    level_res = lv - lag @ np.linalg.lstsq(lag, lv, rcond=None)[0]
    cross = level_res.T @ delta_res
    values, vectors = eigh(cross @ np.linalg.solve(delta_res.T @ delta_res, cross.T), level_res.T @ level_res)
    return values[::-1], vectors[:, ::-1], y, np.c_[lv, lag]


@pytest.mark.parametrize("method", ["trace", "maxeig"])
@pytest.mark.parametrize("order", [-1, 0, 1])
@pytest.mark.parametrize("k", [0, 1, 3])
def test_johansen_matches_aligned_generalized_eigenvalue_oracle(order: int, k: int, method: JohansenMethod) -> None:
    x = _process(450)
    roots, _, _, _ = _reduced_rank(x, k, order)
    individual = -(len(x) - k - 1) * np.log1p(-roots)
    expected = np.cumsum(individual[::-1])[::-1] if method == "trace" else individual
    fit = johansen_rank(x, deterministic_order=order, lagged_differences=k, method=method)
    assert fit.statistics == pytest.approx(expected[: len(fit.null_ranks)], abs=1e-9)
    # For a 2-dimensional table, Johansen 95% thresholds for the trace
    # and maximum-root statistics (MacKinnon–Haug–Michelis response tables).
    table = {
        -1: {"trace": (12.3212, 4.1296), "maxeig": (11.2246, 4.1296)},
        0: {"trace": (15.4943, 3.8415), "maxeig": (14.2639, 3.8415)},
        1: {"trace": (18.3985, 3.8415), "maxeig": (17.1481, 3.8415)},
    }[order][method]
    assert fit.critical_values == table[: len(fit.null_ranks)]
    assert fit.rank == next((j for j, v in enumerate(table) if expected[j] <= v), 2)


def test_johansen_detects_one_cointegrating_relation_and_no_relation_control() -> None:
    seeds = range(2020, 2068)
    null_rejections, true_rank_selected = 0, 0
    for seed in seeds:
        unrelated = np.cumsum(np.random.default_rng(seed).normal(size=(400, 2)), axis=0)
        null_rejections += johansen_rank(unrelated, deterministic_order=-1, lagged_differences=1).rank != 0
        true_rank_selected += johansen_rank(_process(400, seed), deterministic_order=-1, lagged_differences=1).rank == 1
    # Fixed stress panel, not a proof of uniform size/power; a 5% test is
    # allowed to sometimes overestimate rank in the cointegrated design.
    assert null_rejections <= 9
    assert true_rank_selected >= 38


def test_vecm_forecast_matches_explicit_reduced_rank_fit_and_recursive_prediction() -> None:
    x = _process(360)
    train, actual = x[:330], x[330:]
    model = fit_vecm(train, rank=1, lagged_differences=1, deterministic="n")
    _, vectors, dy, design = _reduced_rank(train, 1, -1)
    beta = vectors[:, 0]
    beta_fit = model.cointegrating_vectors[:, 0]
    assert abs(float(beta_fit @ beta) / (np.linalg.norm(beta_fit) * np.linalg.norm(beta))) > 1 - 1e-12
    assert beta_fit[1] / beta_fit[0] == pytest.approx(-2, abs=0.07)
    regressors = np.c_[design[:, :2] @ beta, design[:, 2:]]
    param = np.linalg.lstsq(regressors, dy, rcond=None)[0]
    path = [*train[-2:]]
    for _ in actual:
        input_row = np.r_[path[-1] @ beta, path[-1] - path[-2]]
        path.append(path[-1] + input_row @ param)
    forecast = model.predict(len(actual), confidence_level=0.9)
    np.testing.assert_allclose(forecast.mean, path[2:], atol=1e-10)
    residual = dy - regressors @ param
    marginal_sig = np.sqrt(np.mean(residual**2, axis=0))
    np.testing.assert_allclose(forecast.upper[0] - forecast.mean[0], 1.6448536269514722 * marginal_sig, atol=1e-10)
    np.testing.assert_allclose(forecast.mean - forecast.lower, forecast.upper - forecast.mean, atol=1e-10)
    assert np.mean((actual > forecast.lower) & (actual < forecast.upper)) > 0.7
    check = model.residual_diagnostics
    u = residual - residual.mean(axis=0)
    m = len(u)
    precision = np.linalg.inv(residual.T @ residual / m)
    statistic = 0.0
    for j in range(1, check.lags + 1):
        autocovariance = u[j:].T @ u[:-j] / m
        statistic += float(np.trace(autocovariance.T @ precision @ autocovariance @ precision)) * m**2 / (m - j)
    assert statistic == pytest.approx(check.statistic, abs=1e-9)
    assert check.degrees_of_freedom == 4 * (check.lags - 1) - 2
    assert 0 < check.p_value <= 1


def test_vecm_deterministic_intercept_and_units_are_explicit() -> None:
    x = _process(360)
    x += np.array([50.0, 25.0])
    model = fit_vecm(x, rank=1, lagged_differences=1, deterministic="ci")
    unit = np.array([1e4, 0.01])
    extended = np.vstack((x, [[-100.0, 500.0]]))
    converted = fit_vecm(extended[:-1] * unit, rank=1, lagged_differences=1, deterministic="ci")
    np.testing.assert_allclose(converted.predict(4).mean / unit, model.predict(4).mean, atol=1e-9)
    assert converted.n_observations == len(x)


def test_chronological_and_model_specification_validation() -> None:
    x = _process(75)
    t = pd.date_range("2021-01-01", periods=len(x), freq="D")
    frame = pd.DataFrame(x, index=t, columns=["a", "b"])
    assert fit_vecm(frame, rank=1, lagged_differences=0, deterministic="n").predict(1).mean.shape == (1, 2)
    for invalid in (
        frame.iloc[::-1],
        frame.drop(index=t[6]),
        frame.rename(columns={"b": "a"}),
        x[:, :1],
        np.c_[x, x[:, 0]],
    ):
        with pytest.raises(DataValidationError):
            johansen_rank(invalid, deterministic_order=-1, lagged_differences=1)
    for rank in (0, 2, True):
        with pytest.raises(DataValidationError, match="rank"):
            fit_vecm(x, rank=rank, lagged_differences=1, deterministic="n")
    with pytest.raises(DataValidationError, match="whiteness"):
        fit_vecm(x, rank=1, lagged_differences=1, deterministic="n", whiteness_lags=2)
    with pytest.raises(DataValidationError, match="deterministic"):
        johansen_rank(x, deterministic_order=2, lagged_differences=1)
    with pytest.raises(DataValidationError, match="significance"):
        johansen_rank(x, deterministic_order=0, lagged_differences=1, significance=math.nan)
