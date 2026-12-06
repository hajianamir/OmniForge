"""Train/holdout geometry checks and a Cholesky conditional-moment oracle."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy.linalg import orthogonal_procrustes

from omniforge.core.exceptions import DataValidationError
from omniforge.features import fit_inverse_regression
from omniforge.features.inverse_regression import InverseRegressionMethod


def _reference(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    held: NDArray[np.float64],
    method: InverseRegressionMethod,
    slices: int,
    components: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    center = np.mean(x, axis=0)
    lower = np.linalg.cholesky(np.cov(x, rowvar=False, ddof=0))
    x_white = np.linalg.solve(lower, (x - center).T).T
    h_white = np.linalg.solve(lower, (held - center).T).T
    # Balanced distinct levels are used in this fixture. The conditional
    # moment oracle forms groups using labels, not implementation cutpoints.
    groups = [x_white[y == label] for label in np.unique(y)]
    assert len(groups) == slices
    if method == "sir":
        conditional_means = np.vstack([group.mean(axis=0) for group in groups])
        kernel = np.cov(conditional_means, rowvar=False, ddof=0)
    else:
        identity = np.eye(x.shape[1])
        terms = [np.linalg.matrix_power(identity - np.cov(group, rowvar=False, ddof=0), 2) for group in groups]
        kernel = np.mean(terms, axis=0)
    vals, dirs = np.linalg.eigh(kernel)
    return vals[::-1], h_white @ dirs[:, -components:]


@pytest.mark.parametrize("method", ["sir", "save"])
@pytest.mark.parametrize("seed", [22, 63, 127])
def test_kernels_and_held_out_geometry_match_independent_whitened_oracle(
    method: InverseRegressionMethod, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    y = np.repeat([-2.0, 0.0, 1.0, 5.0], 41)
    x = rng.normal(size=(len(y), 5))
    x[:, 0] += 2 * y
    x[:, 1] *= 1 + y**2
    x = x @ rng.normal(size=(5, 5))
    held = rng.normal(size=(23, 5)) + 6
    transform = fit_inverse_regression(x, y, method=method, n_slices=4, n_components=2)
    expected_eigenvalues, expected = _reference(x, y, held, method, 4, 2)
    actual = transform.transform(held)
    rotation, _ = orthogonal_procrustes(actual, expected)
    np.testing.assert_allclose(actual @ rotation, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(transform.eigenvalues, expected_eigenvalues, atol=1e-12)
    assert transform.slice_counts == (41,) * 4
    assert transform.slice_upper_bounds == (-2.0, 0.0, 1.0)
    assert transform.n_components == 2
    np.testing.assert_allclose(np.cov(transform.transform(x), rowvar=False, ddof=0), np.eye(2), atol=1e-12)
    np.testing.assert_allclose(transform.transform(held[:1]), actual[:1], atol=1e-12)


def test_sir_finds_direction_expressed_as_conditional_mean() -> None:
    rng = np.random.default_rng(1103)
    x, held = rng.normal(size=(3000, 4)), rng.normal(size=(300, 4))
    direction = np.array([1.0, 2.0, -1.0, 3.0])
    y = x @ direction + 0.4 * rng.normal(size=len(x))
    projection = fit_inverse_regression(x, y, method="sir")
    assert abs(np.corrcoef(projection.transform(held)[:, 0], held @ direction)[0, 1]) > 0.995


def test_save_finds_symmetric_direction_not_identified_by_sir() -> None:
    rng = np.random.default_rng(500)
    draws = rng.normal(size=(6000, 4))
    x = np.vstack((draws, -draws))
    direction = np.array([2.0, -1.0, 4.0, 0.0])
    y = np.tile((draws @ direction) ** 2, 2)
    with pytest.raises(DataValidationError, match="eigenspace"):
        fit_inverse_regression(x, y, method="sir", n_slices=6)
    save = fit_inverse_regression(x, y, method="save", n_slices=6)
    held = rng.normal(size=(200, 4))
    assert abs(np.corrcoef(save.transform(held)[:, 0], held @ direction)[0, 1]) > 0.995


def test_ties_and_labelled_schema_never_silently_realign() -> None:
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(30, 3)), columns=["x", "y", "z"])
    response = pd.Series(np.repeat([0.0, 1.0, 2.0], [6, 20, 4]))
    x["z"] += response
    projection = fit_inverse_regression(x, response, method="sir", n_slices=12)
    assert projection.slice_counts == (6, 20, 4)
    assert projection.transform(x.iloc[::-1]).shape == (30, 1)
    for other in [x[["z", "y", "x"]], x.to_numpy(), x.drop(columns="x"), x.assign(extra=0)]:
        with pytest.raises(DataValidationError, match="columns"):
            projection.transform(other)
    with pytest.raises(DataValidationError, match="same unique index"):
        fit_inverse_regression(x, response.iloc[::-1], method="sir")
    with pytest.raises(DataValidationError, match="unique feature"):
        fit_inverse_regression(x.rename(columns={"z": "x"}), response, method="sir")


def test_unidentified_and_unsafe_fit_inputs_fail() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 3))
    y = np.arange(20.0)
    with pytest.raises(DataValidationError, match="full-rank"):
        fit_inverse_regression(np.column_stack((x, x[:, 2])), y, method="sir")
    with pytest.raises(DataValidationError, match="three training"):
        fit_inverse_regression(x, y, method="save", n_slices=9)
    with pytest.raises(DataValidationError, match="distinct response"):
        fit_inverse_regression(x, y * 0, method="sir")
    with pytest.raises(DataValidationError, match="distinct response"):
        fit_inverse_regression(x, y, method="sir", n_slices=2, n_components=2)
    for bad in [True, 0, 4]:
        with pytest.raises(DataValidationError, match="component count"):
            fit_inverse_regression(x, y, method="sir", n_components=bad)
    projection = fit_inverse_regression(x, y, method="sir")
    with pytest.raises(DataValidationError, match="feature count"):
        projection.transform(x[:, :2])
    with pytest.raises(DataValidationError, match="finite"):
        projection.transform(x * np.nan)
