"""Real optional backends and train-only held-out geometry fixtures."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from omniforge.core.exceptions import DataValidationError, DependencyMissingError
from omniforge.features import fit_manifold
from omniforge.features.manifold import ManifoldMethod


def _curve(t: np.ndarray, group: np.ndarray) -> np.ndarray:
    return np.column_stack((np.sin(t), np.cos(t), t / 3, group * 10 + np.sin(t / 2), group * 5 + np.cos(t / 2)))


@pytest.mark.parametrize("method,dependency", [("umap", "umap"), ("pacmap", "pacmap")])
def test_training_and_heldout_geometry_with_real_backends(method: ManifoldMethod, dependency: str) -> None:
    pytest.importorskip(dependency)
    rng = np.random.default_rng(347)
    train = _curve(rng.uniform(0, 7, 135), np.repeat([0, 1, 2], 45))
    held = _curve(rng.uniform(0, 7, 33), np.repeat([0, 1, 2], 11))
    projection = fit_manifold(train, method=method, n_neighbors=8, random_seed=211)
    old = projection.training_embedding
    coords = projection.transform(held)
    assert old.shape == (135, 2) and coords.shape == (33, 2)
    assert np.std(coords, axis=0).min() > 0.1
    neighbors = np.argsort(cdist(coords, old), axis=1)[:, :5]
    assert np.mean((neighbors // 45) == np.repeat([0, 1, 2], 11)[:, None]) > 0.88
    orig_nn = np.argsort(cdist(held, train), axis=1)[:, :10]
    overlap = [len(set(close) & set(expected)) for close, expected in zip(neighbors, orig_nn, strict=True)]
    assert np.mean(overlap) > 2.7
    np.testing.assert_array_equal(projection.training_embedding, old)
    duplicate = fit_manifold(train, method=method, n_neighbors=8, random_seed=211)
    np.testing.assert_allclose(duplicate.training_embedding, old, atol=2e-6)
    train[:] = np.nan  # Mutate the actual caller buffer, not a copy of that buffer.
    np.testing.assert_allclose(projection.transform(held), coords, atol=2e-6)


def test_pacmap_defaults_restore_backend_seed_and_keep_persisted_basis() -> None:
    pac = pytest.importorskip("pacmap.pacmap")
    before = pac._RANDOM_STATE
    train = pd.DataFrame(np.random.default_rng(83).normal(size=(57, 5)), columns=list("abcde"))
    projection = fit_manifold(train, method="pacmap", n_neighbors=5, random_seed=12)
    held = train.iloc[:8].copy()
    z = projection.transform(held)
    fit_manifold(train, method="pacmap", n_neighbors=5, random_seed=19)
    train.iloc[:, :] = np.nan
    np.testing.assert_allclose(z, projection.transform(held), atol=2e-6)
    assert pac._RANDOM_STATE == before
    with pytest.raises(DataValidationError, match="column schema"):
        projection.transform(held.loc[:, list("edcba")])


@pytest.mark.parametrize("method,dependency", [("umap", "umap"), ("pacmap", "pacmap")])
def test_backends_remain_optional_and_input_validation_is_independent(method: ManifoldMethod, dependency: str) -> None:
    with pytest.raises(DataValidationError, match="nonconstant"):
        fit_manifold(np.ones((80, 6)), method=method, n_neighbors=8)
    if importlib.util.find_spec(dependency) is None:
        with pytest.raises(DependencyMissingError, match="optional"):
            fit_manifold(np.random.default_rng(1).normal(size=(60, 6)), method=method, n_neighbors=8)
