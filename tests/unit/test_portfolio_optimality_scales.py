"""Compare Markowitz solver output with independent bounded optimality oracles."""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from omniforge.core.exceptions import OptimizationError
from omniforge.optimization import OptimizationEngine


@pytest.mark.parametrize("scale", [1e-16, 1e-8, 1.0, 1e8])
@pytest.mark.parametrize("risk_aversion", [0.0, 2.0])
def test_zero_covariance_budget_matches_bounded_linear_oracle(scale: float, risk_aversion: float) -> None:
    # Under [-0.05, 0.6] bounds, budget is exhausted by the top two returns.
    # The remaining two assets stay at their lower bounds.
    means = np.array([1.0, 3.0, -4.0, 2.0]) * scale
    oracle = np.array([-0.05, 0.6, -0.05, 0.5])
    result = OptimizationEngine().optimize_portfolio(
        means, np.zeros((4, 4)), min_weight=-0.05, max_weight=0.6, risk_aversion=risk_aversion,
    )
    assert result.optimal
    assert list(result.solution.values()) == pytest.approx(oracle, abs=1e-12)
    assert result.objective_value == pytest.approx(float(means @ oracle), rel=1e-14, abs=0.0)
    assert result.details["normalized_optimality_gap"] < 1e-12


def _bounded_quadratic_oracle(means: np.ndarray, hessian: np.ndarray, low: float, high: float) -> np.ndarray:
    """Enumerate all faces and solve the equality-constrained stationary system on each face."""
    candidates = []
    n = len(means)
    for face in product((low, None, high), repeat=n):
        free = np.array([i for i, value in enumerate(face) if value is None], dtype=int)
        fixed = np.array([i for i, value in enumerate(face) if value is not None], dtype=int)
        w = np.zeros(n)
        w[fixed] = [face[i] for i in fixed]
        if free.size:
            system = np.block([
                [hessian[np.ix_(free, free)], np.ones((free.size, 1))],
                [np.ones((1, free.size)), np.zeros((1, 1))],
            ])
            target = np.r_[means[free] - hessian[np.ix_(free, fixed)] @ w[fixed], 1.0 - w[fixed].sum()]
            w[free] = np.linalg.solve(system, target)[:-1]
        if abs(w.sum() - 1) < 1e-10 and np.all((w >= low - 1e-10) & (w <= high + 1e-10)):
            candidates.append(w)
    return max(candidates, key=lambda w: float(means @ w - 0.5 * w @ hessian @ w))


@pytest.mark.parametrize("scale", [1e-16, 1e-8, 1.0, 1e8])
@pytest.mark.parametrize("common_covariance", [0.0, 10000.0])
def test_bounded_quadratic_weights_are_invariant_to_objective_scaling(
    scale: float, common_covariance: float,
) -> None:
    factors = np.array([[1.0, 0.2, 0.1, 0.0], [0.0, 1.8, -0.3, 0.1],
                        [0.3, 0.0, 1.4, 0.1], [0.1, 0.2, 0.0, 2.3]])
    covariance = factors @ factors.T
    means = np.array([1.3, 2.5, 0.1, -0.2])
    low, high, risk = 0.02, 0.42, 1.3
    oracle = _bounded_quadratic_oracle(means, risk * covariance, low, high)
    assert np.count_nonzero(np.isclose(oracle, [high] * 4)) >= 1
    input_covariance = scale * (covariance + common_covariance)
    result = OptimizationEngine().optimize_portfolio(
        scale * means, input_covariance, min_weight=low, max_weight=high, risk_aversion=risk,
    )
    assert result.optimal
    assert list(result.solution.values()) == pytest.approx(oracle, abs=1e-7)
    expected_utility = scale * means @ oracle - 0.5 * risk * oracle @ input_covariance @ oracle
    assert result.objective_value == pytest.approx(expected_utility, rel=1e-9, abs=0)
    assert result.details["normalized_optimality_gap"] < result.details["normalized_optimality_tolerance"]


def test_portfolio_refuses_a_feasible_but_nonoptimal_solver_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "omniforge.optimization.solvers.minimize",
        lambda *args, **kwargs: SimpleNamespace(success=True, x=np.array([0.5, 0.5]), nit=1),
    )
    with pytest.raises(OptimizationError, match="optimality tolerance"):
        OptimizationEngine().optimize_portfolio([0.0, 1e-8], [[1e-8, 0.0], [0.0, 1e-8]])
