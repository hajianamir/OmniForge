"""Honesty audit and independent adaptive-weight moment solve using the real GRF."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from omniforge.causal import fit_honest_causal_forest
from omniforge.core.exceptions import DataValidationError, DependencyMissingError


def _sample(seed: int, n: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, 3))
    effect = np.where(x[:, 0] < 0, -1.5, 2.2)
    prop = 0.35 + 0.2 * (x[:, 1] + 1)
    a = rng.binomial(1, prop)
    mu = 2 * x[:, 1] - 3 * x[:, 2]
    y = mu + a * effect + rng.normal(0, 0.25, len(x))
    return x, a, y, prop, mu + effect * prop


def test_honesty_and_held_out_effects_match_local_moment_oracle() -> None:
    pytest.importorskip("econml.grf")
    x, a, y, e, m = _sample(173, 1100)
    fitted = fit_honest_causal_forest(
        x, a, y, design="external_nuisance", propensity=e, marginal_outcome=m, n_trees=52, random_seed=192
    )
    splits = fitted.honest_splits()
    assert len(splits) == 52
    held, *_ = _sample(537, 100)
    held[:, 0] = np.where(held[:, 0] < 0, -0.6, 0.6)
    weights = np.zeros((len(held), len(x)))
    for tree, s in zip(fitted._backend.estimators_, splits, strict=True):
        assert len(s.structure_rows) + len(s.estimation_rows) == int(0.45 * len(x))
        assert not set(s.structure_rows) & set(s.estimation_rows)
        indices = list(s.estimation_rows)
        membership = tree.apply(held)[:, None] == tree.apply(x[indices])[None, :]
        assert membership.sum(axis=1).min() > 0
        weights[:, indices] += membership / membership.sum(axis=1, keepdims=True)
    design = np.column_stack((a - e, np.ones(len(a))))
    independent = []
    for w in weights:
        root = np.sqrt(w)
        independent.append(np.linalg.lstsq(design * root[:, None], (y - m) * root, rcond=None)[0][0])
    predicted = fitted.predict(held)
    np.testing.assert_allclose(predicted, independent, atol=2e-8)
    assert np.mean(np.abs(predicted - np.where(held[:, 0] < 0.0, -1.5, 2.2))) < 0.20


def test_randomized_design_pointwise_inference_and_schema() -> None:
    pytest.importorskip("econml.grf")
    x, _, _, _, _ = _sample(129, 920)
    a = np.random.default_rng(91).binomial(1, 0.5, len(x))
    y = x[:, 1] + np.where(x[:, 0] < 0, -1.5, 2.0) * a
    frame = pd.DataFrame(x, columns=["first", "second", "third"])
    fitted = fit_honest_causal_forest(
        frame, pd.Series(a), pd.Series(y), design="randomized", n_trees=48, inference=True
    )
    held = pd.DataFrame([[0.6, 0.1, 0], [-0.6, 0.2, 0]], columns=frame.columns)
    result = fitted.predict_interval(held, confidence_level=0.9)
    np.testing.assert_allclose(result.effect, fitted.predict(held))
    np.testing.assert_allclose(result.effect, (2.0, -1.5), atol=0.25)
    assert np.all(result.lower < result.effect) and np.all(result.upper > result.effect)
    with pytest.raises(DataValidationError, match="match training"):
        fitted.predict(held.loc[:, ["third", "second", "first"]])


def test_overlap_and_optional_backend_contract() -> None:
    x, a, y, prop, mu = _sample(7, 100)
    with pytest.raises(DataValidationError, match="overlap"):
        fit_honest_causal_forest(x, a * 0, y, design="randomized")
    prop[4] = 0.995
    with pytest.raises(DataValidationError, match="overlap"):
        fit_honest_causal_forest(x, a, y, design="external_nuisance", propensity=prop, marginal_outcome=mu)
    if importlib.util.find_spec("econml") is None:
        with pytest.raises(DependencyMissingError, match="EconML"):
            fit_honest_causal_forest(x, a, y, design="randomized", n_trees=12)
