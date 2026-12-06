"""Cross-fitting data-flow and independent weighted regression oracles."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression

from omniforge.causal import fit_orthogonal_learner
from omniforge.causal.orthogonal_learners import OrthogonalLearnerMethod
from omniforge.core.exceptions import CausalInferenceError, DataValidationError


class _EmpiricalClassifier(BaseEstimator):
    def fit(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> _EmpiricalClassifier:
        self.classes_ = np.array([1, 0])  # Deliberately reversed.
        self.rate = float(y.mean())
        self.training_rows = x[:, -1].copy()
        return self

    def predict_proba(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        assert not set(x[:, -1]) & set(self.training_rows)
        return np.tile([self.rate, 1 - self.rate], (len(x), 1))


class _HonestLinear(BaseEstimator):
    def fit(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> _HonestLinear:
        self.model = LinearRegression().fit(x[:, :-1], y)
        self.training_rows = x[:, -1].copy()
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        assert not set(x[:, -1]) & set(self.training_rows)
        return self.model.predict(x[:, :-1])


def _sample(seed: int, n: int) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 3))
    a = (rng.uniform(size=n) < (0.47 + 0.08 * x[:, 1])).astype(float)
    y = 2 + x[:, 0] - x[:, 1] + a * (1.1 + 2 * x[:, 0] + 0.8 * x[:, 2]) + rng.normal(scale=0.7, size=n)
    return x, a, y


@pytest.mark.parametrize("method", ["r", "dr"])
def test_nuisance_complements_and_final_stage_match_independent_direct_solve(method: OrthogonalLearnerMethod) -> None:
    x, a, y = _sample(8383, 303)
    identifiers = np.linspace(-1, 1, len(x))
    x_with_ids = np.c_[x, identifiers]
    prop = _EmpiricalClassifier()
    out = _HonestLinear()
    result = fit_orthogonal_learner(
        x_with_ids,
        a,
        y,
        method=method,
        folds=4,
        random_seed=1593,
        propensity_model=prop,
        outcome_model=out,
        cate_model=LinearRegression(),
    )
    assert not hasattr(prop, "training_rows")
    assert not hasattr(out, "training_rows")
    assert set(result.nuisance.fold) == set(range(4))
    e, m, m0, m1 = [np.empty_like(a) for _ in range(4)]
    design = np.c_[np.ones(len(a)), x]
    for fold in range(4):
        held = result.nuisance.fold == fold
        training = ~held
        assert min(a[held].sum(), (1 - a[held]).sum()) >= 1
        e[held] = a[training].mean()
        for group, expectation in ((training, m), (training & (a == 0), m0), (training & (a == 1), m1)):
            coefficients, *_ = np.linalg.lstsq(design[group], y[group], rcond=None)
            expectation[held] = design[held] @ coefficients
    np.testing.assert_array_equal(result.nuisance.propensity, e)
    assert not result.nuisance.propensity.flags.writeable
    assert result.required_overlap_margin == 0.05
    assert result.observed_overlap_margin == pytest.approx(min(e.min(), 1 - e.max()))
    x2 = np.c_[design, identifiers]
    if method == "r":
        np.testing.assert_allclose(result.nuisance.marginal_outcome, m, atol=1e-12)
        assert result.nuisance.control_outcome is None and result.nuisance.treated_outcome is None
        coefficients = np.linalg.lstsq(x2 * (a - e)[:, None], y - m, rcond=None)[0]
    else:
        assert result.nuisance.marginal_outcome is None
        np.testing.assert_allclose(result.nuisance.control_outcome, m0, atol=1e-12)
        np.testing.assert_allclose(result.nuisance.treated_outcome, m1, atol=1e-12)
        augmented = (a * y / e + (1 - a / e) * m1) - ((1 - a) * y / (1 - e) + (1 - (1 - a) / (1 - e)) * m0)
        coefficients = np.linalg.lstsq(x2, augmented, rcond=None)[0]
    held_x = np.random.default_rng(271).uniform(-1, 1, size=(91, 4))
    np.testing.assert_allclose(result.predict(held_x), np.c_[np.ones(len(held_x)), held_x] @ coefficients, atol=1e-11)


@pytest.mark.parametrize("method", ["r", "dr"])
def test_learners_recover_heterogeneity_on_untouched_covariates(method: OrthogonalLearnerMethod) -> None:
    x, a, y = _sample(750, 3000)
    xt, _, _ = _sample(751, 180)
    true_effect = 1.1 + 2 * xt[:, 0] + 0.8 * xt[:, 2]
    model = fit_orthogonal_learner(x, a, y, method=method, cate_model=LinearRegression())
    root_mean_square_error = float(np.sqrt(np.mean((model.predict(xt) - true_effect) ** 2)))
    assert root_mean_square_error < 0.12
    assert model.n_control + model.n_treated == len(x)


@pytest.mark.parametrize("method", ["r", "dr"])
def test_overlap_violations_fail_without_silent_clipping(method: OrthogonalLearnerMethod) -> None:
    x = np.linspace(-4, 4, 200)[:, None]
    a = (x[:, 0] > 0).astype(float)
    with pytest.raises(CausalInferenceError, match="overlap") as error:
        fit_orthogonal_learner(x, a, x[:, 0] + a, method=method, minimum_overlap=0.08)
    assert error.value.context["violating_rows"] > 50


def test_cate_rejects_bad_roles_and_feature_identity() -> None:
    x, a, y = _sample(602, 150)
    X = pd.DataFrame(x, columns=["A", "B", "C"])
    A, Y = pd.Series(a), pd.Series(y)
    fit = fit_orthogonal_learner(X, A, Y, method="dr", outcome_model=LinearRegression())
    assert fit.predict(X[:7]).shape == (7,)
    with pytest.raises(DataValidationError, match="columns"):
        fit.predict(X[["B", "A", "C"]])
    with pytest.raises(DataValidationError, match="index"):
        fit_orthogonal_learner(X, A, Y.iloc[::-1], method="dr")
    with pytest.raises(DataValidationError, match="enough rows"):
        fit_orthogonal_learner(x, np.arange(len(x)) < 4, y, method="r")
    with pytest.raises(DataValidationError, match="folds"):
        fit_orthogonal_learner(x, a, y, method="r", folds=True)


class _InvalidPropensity(_EmpiricalClassifier):
    def predict_proba(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return super().predict_proba(x) * 1.1


class _WrongPredictionRows(_HonestLinear):
    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.append(super().predict(x), 0)


def test_invalid_estimator_outputs_remain_structured_library_errors() -> None:
    x, a, y = _sample(83, 120)
    x = np.c_[x, np.arange(len(x))]
    with pytest.raises(CausalInferenceError, match="valid labelled probabilities") as bad_propensity:
        fit_orthogonal_learner(x, a, y, method="dr", propensity_model=_InvalidPropensity())
    assert isinstance(bad_propensity.value.__cause__, DataValidationError)
    with pytest.raises(CausalInferenceError, match="aligned finite predictions") as bad_regression:
        fit_orthogonal_learner(x, a, y, method="r", outcome_model=_WrongPredictionRows())
    assert isinstance(bad_regression.value.__cause__, DataValidationError)
