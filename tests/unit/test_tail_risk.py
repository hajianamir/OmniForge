"""Independent tail inverse, likelihood score, and threshold-stability fixtures."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import root

from omniforge.core.exceptions import DataValidationError, ForecastingError
from omniforge.forecasting import fit_gpd_pot, gpd_threshold_sensitivity


def _sample(shape: float, scale: float, offset: float, n: int = 4_000) -> np.ndarray:
    q = (0.5 + np.arange(n)) / n
    z = -np.log1p(-q)
    return offset + scale * (np.expm1(shape * z) / shape if shape else z)


@pytest.mark.parametrize("shape", [-0.28, 0.0, 0.30, 0.55])
def test_pot_recovers_known_tail_and_probability_inverse(shape: float) -> None:
    tail = _sample(shape, 1.6, 7.0)
    values = np.r_[np.linspace(1, 7, len(tail)), tail]
    fit = fit_gpd_pot(values, threshold=7.0)
    assert fit.exceedances == len(tail)
    assert fit.exceedance_rate == 0.5
    assert fit.shape == pytest.approx(shape, abs=0.014)
    assert fit.scale == pytest.approx(1.6, rel=0.013)
    assert fit.diagnostics.fitted_cdf_distance < 0.003
    assert fit.diagnostics.mean_excess == pytest.approx(float(np.mean(tail - 7.0)))
    assert fit.survival_probability(7.0) == 0.5
    assert fit.level_for_exceedance_probability(0.5) == 7.0
    for p in (0.25, 0.05, 0.01, 0.001):
        expected = 7 + 1.6 * (((0.5 / p) ** shape - 1) / shape if shape else math.log(0.5 / p))
        level = fit.return_level(1 / p)
        assert level == pytest.approx(expected, rel=0.02)
        assert fit.survival_probability(level) == pytest.approx(p, rel=1e-11)
    if shape < 0:
        assert fit.survival_probability(7.0 - fit.scale / fit.shape + 1) == 0.0


@pytest.mark.parametrize("shape", [-0.25, 0.18, 0.5])
def test_pot_parameters_compare_to_independent_score_equations(shape: float) -> None:
    baseline = _sample(shape, 1.8, 0, n=1900)
    x = np.r_[0.0, baseline]

    def score(par: tuple[float, float]) -> tuple[float, float]:
        xi, sig = par
        relative = baseline / sig
        inner = 1 + xi * relative
        if np.any(inner <= 0):
            return (100.0, 100.0)
        average = float(np.mean(relative / inner))
        return (float(np.mean(np.log(inner))) / xi**2 - (1 + 1 / xi) * average, -1 + (1 + xi) * average)

    reference = root(score, (shape, 1.8))
    assert reference.success
    result = fit_gpd_pot(x, threshold=0)
    assert (result.shape, result.scale) == pytest.approx(tuple(reference.x), rel=6e-4, abs=5e-5)


def test_threshold_sensitivity_tracks_shape_scale_and_units() -> None:
    xi, sig = 0.19, 2.0
    x = np.r_[0.0, _sample(xi, sig, 0.0, n=12_000)]
    thresholds = [0.0, 1.0, 2.5, 4.0]
    grid = gpd_threshold_sensitivity(x, thresholds=thresholds)
    for item, threshold in zip(grid, thresholds, strict=True):
        assert item.threshold == threshold
        assert item.shape == pytest.approx(xi, abs=0.012)
        assert item.scale == pytest.approx(sig + threshold * xi, rel=0.014)
        assert item.diagnostics.mean_excess == pytest.approx((sig + threshold * xi) / (1 - xi), rel=0.016)
        assert item.return_level(100) == pytest.approx(grid[0].return_level(100), rel=0.01)
    adjusted = fit_gpd_pot(20 + 12.0 * x, threshold=20)
    assert adjusted.return_level(100) == pytest.approx(20 + 12 * grid[0].return_level(100), rel=1e-10)
    assert [item.exceedances for item in grid] == sorted((item.exceedances for item in grid), reverse=True)


def test_pot_rejects_ambiguous_or_out_of_support_requests() -> None:
    x = np.arange(100, dtype=float)
    for threshold in (True, math.inf, math.nan, -1, 61):
        with pytest.raises(DataValidationError):
            fit_gpd_pot(x, threshold=threshold)
    with pytest.raises(DataValidationError, match="vary"):
        fit_gpd_pot(np.r_[np.zeros(40), np.ones(50)], threshold=0)
    with pytest.raises(DataValidationError, match="ascending"):
        gpd_threshold_sensitivity(x, thresholds=[10.0, 10.0])
    with pytest.raises(ForecastingError, match="regular GPD"):
        fit_gpd_pot(x, threshold=40)
    valid = fit_gpd_pot(np.r_[0.0, _sample(0.3, 1.5, 0)], threshold=0)
    for p in (0, 1.0, True, math.nan):
        with pytest.raises(DataValidationError):
            valid.level_for_exceedance_probability(p)
    with pytest.raises(DataValidationError, match="below"):
        valid.survival_probability(-1)
    with pytest.raises(DataValidationError, match="exceed one"):
        valid.return_level(1)
