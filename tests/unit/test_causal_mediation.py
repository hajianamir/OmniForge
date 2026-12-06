"""Independent weighted g-computation and confounding-bound verification."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy.optimize import brentq

from omniforge.causal import e_value, linear_mediation
from omniforge.core.exceptions import DataValidationError


@pytest.mark.parametrize(
    "rr, interval", [(3.9, (1.8, 8.6)), (0.3, (0.21, 0.6)), (1.1, (0.9, 1.7)), (1.0, (1.0, 1.0)), (1.8, None)]
)
def test_e_value_inverts_equal_strength_confounding_bound(rr: float, interval: tuple[float, float] | None) -> None:
    def invert(target: float) -> float:
        away = max(target, 1 / target)
        return brentq(lambda s: s * s / (2 * s - 1) - away, 1.0, 4 * away)

    result = e_value(rr, confidence_interval=interval)
    assert result.point_e_value == pytest.approx(invert(rr))
    reciprocal = e_value(1 / rr, confidence_interval=None if interval is None else (1 / interval[1], 1 / interval[0]))
    assert result.point_e_value == pytest.approx(reciprocal.point_e_value)
    if interval is None:
        assert result.confidence_interval_e_value is None
    else:
        assert result.confidence_interval_e_value == pytest.approx(invert(max(interval[0], min(1.0, interval[1]))))
        assert result.confidence_interval_e_value == pytest.approx(reciprocal.confidence_interval_e_value)


def test_e_value_large_but_finite_risk_ratio() -> None:
    assert e_value(8e307).point_e_value == pytest.approx(1.6e308)
    with pytest.raises(DataValidationError, match="range"):
        e_value(1e-310)


@pytest.mark.parametrize(
    "rr,interval",
    [
        (0, None),
        (-1, None),
        (True, None),
        (math.inf, None),
        (math.nan, None),
        (2, (3, 4)),
        (2, (3, 1)),
        (2, (1,)),
        (2, (0, 3)),
    ],
)
def test_e_value_rejects_invalid_scales_and_bounds(rr: float, interval: tuple[float, float] | None) -> None:
    with pytest.raises(DataValidationError):
        e_value(rr, confidence_interval=interval)


def test_factorial_structural_equations_recover_natural_effects() -> None:
    a, c, err_m, err_y = np.array(list(itertools.product([0.0, 1.0], [1.0, 3.0], [-2.0, 2.0], [-1.0, 1.0]))).T
    m = 0.5 + 2 * a + 0.25 * c + err_m
    y = 3 * a + 4 * m + 1.5 * a * m + 0.7 * c + err_y
    result = linear_mediation(a, m, y, covariates=c)
    # Structural interventions over the same exogenous population.
    m0, m1 = m - 2 * a, m - 2 * a + 2
    y00, y10, y11 = 4 * m0 + 0.7 * c + err_y, 3 + 5.5 * m0 + 0.7 * c + err_y, 3 + 5.5 * m1 + 0.7 * c + err_y
    assert result.natural_direct.estimate == pytest.approx(np.mean(y10 - y00))
    assert result.natural_indirect.estimate == pytest.approx(np.mean(y11 - y10))
    assert result.total.estimate == pytest.approx(np.mean(y11 - y00))
    assert result.n_control == result.n_treated == 8
    assert result.mediator_support_overlaps
    affine = linear_mediation(a, 20 - 3 * m, -4 * y + 14, covariates=c - 100)
    assert affine.natural_direct.estimate == pytest.approx(-4 * result.natural_direct.estimate)
    assert affine.natural_indirect.estimate == pytest.approx(-4 * result.natural_indirect.estimate)
    assert affine.total.standard_error == pytest.approx(4 * result.total.standard_error)
    assert affine.direct_indirect_covariance == pytest.approx(16 * result.direct_indirect_covariance, abs=1e-12)


def _weighted_gformula(
    a: NDArray[np.float64],
    m: NDArray[np.float64],
    y: NDArray[np.float64],
    c: NDArray[np.float64],
    w: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Weighted regression by QR and explicit counterfactual prediction."""
    ones, zeros = np.ones_like(a), np.zeros_like(a)
    mw = np.sqrt(w)
    q, r = np.linalg.qr(np.column_stack((ones, a, c)) * mw[:, None])
    b = np.linalg.solve(r, q.T @ (mw * m))
    q, r = np.linalg.qr(np.column_stack((ones, a, m, a * m, c)) * mw[:, None])
    t = np.linalg.solve(r, q.T @ (mw * y))
    m0 = np.column_stack((ones, zeros, c)) @ b
    m1 = np.column_stack((ones, ones, c)) @ b
    y00 = np.column_stack((ones, zeros, m0, zeros, c)) @ t
    y10 = np.column_stack((ones, ones, m0, m0, c)) @ t
    y11 = np.column_stack((ones, ones, m1, m1, c)) @ t
    return np.array([np.average(y10 - y00, weights=w), np.average(y11 - y10, weights=w)])


@pytest.mark.parametrize("seed", [9, 164, 800, 672])
def test_joint_mediation_covariance_matches_finite_weight_perturbations(seed: int) -> None:
    rng = np.random.default_rng(seed)
    c = rng.normal(size=(55, 2))
    a = (c[:, 0] + rng.normal(size=len(c)) > 0.15).astype(float)
    m = 1.3 * a + c[:, 0] - c[:, 1] + rng.normal(size=len(c))
    y = 2 * m + 0.5 * a * m + a - c[:, 0] + rng.normal(size=len(c)) * (1 + a)
    result = linear_mediation(a, m, y, covariates=c, confidence_level=0.9)
    weights = np.ones(len(a))
    expected = _weighted_gformula(a, m, y, c, weights)
    influence = []
    for row in range(len(a)):
        delta = np.zeros(len(a))
        delta[row] = 1e-4
        influence.append(
            (_weighted_gformula(a, m, y, c, weights + delta) - _weighted_gformula(a, m, y, c, weights - delta)) / 2e-4
        )
    influences = np.asarray(influence)
    expected_cov = influences.T @ influences
    assert (result.natural_direct.estimate, result.natural_indirect.estimate) == pytest.approx(expected)
    assert result.direct_indirect_covariance == pytest.approx(expected_cov[0, 1], rel=5e-7)
    assert result.natural_direct.standard_error**2 == pytest.approx(expected_cov[0, 0], rel=5e-8)
    assert result.natural_indirect.standard_error**2 == pytest.approx(expected_cov[1, 1], rel=5e-8)
    assert result.total.standard_error**2 == pytest.approx(expected_cov.sum(), rel=5e-8)
    e, se = result.total.estimate, result.total.standard_error
    assert result.total.confidence_interval == pytest.approx((e - 1.6448536269514722 * se, e + 1.6448536269514722 * se))


def test_mediation_input_and_overlap_contract() -> None:
    a = np.repeat([0, 1], 6)
    m = np.arange(12.0)
    y = (m + 1.0) ** 2
    assert not linear_mediation(a, m, y).mediator_support_overlaps
    for aa, mm, yy, cc in [
        (a[:9], m, y, None),
        (a + 1, m, y, None),
        (a, a, y, None),
        (a, m, y, m),
        (a, m, y, np.arange(13.0)),
        (a, np.ma.array(m, mask=a > 0), y, None),
        (pd.Series(a), pd.Series(m), pd.Series(y).iloc[::-1], None),
    ]:
        with pytest.raises(DataValidationError):
            linear_mediation(aa, mm, yy, covariates=cc)
    for level in [True, math.nan, 0, 1]:
        with pytest.raises(DataValidationError, match="confidence"):
            linear_mediation(a, m, y, confidence_level=level)
