"""Supervised sufficient-dimension reduction by inverse conditional moments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import numeric_array, validate_alignment

InverseRegressionMethod = Literal["sir", "save"]


def _columns(features: ArrayLike) -> pd.Index | None:
    if not isinstance(features, pd.DataFrame):
        return None
    if not features.columns.is_unique:
        raise DataValidationError("Inverse regression requires unique feature columns.")
    return features.columns.copy(deep=True)


def _count(value: int, minimum: int, maximum: int, name: str) -> int:
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, (bool, np.bool_))
        or not minimum <= value <= maximum
    ):
        raise DataValidationError(f"Inverse regression {name} must be an integer between {minimum} and {maximum}.")
    return int(value)


@dataclass(frozen=True, slots=True, eq=False)
class InverseRegressionProjection:
    """Fitted preprocessing and directions. Transform never uses a response."""

    method: InverseRegressionMethod
    eigenvalues: tuple[float, ...]
    slice_counts: tuple[int, ...]
    slice_upper_bounds: tuple[float, ...]
    _scale: NDArray[np.float64] = field(repr=False)
    _mean: NDArray[np.float64] = field(repr=False)
    _directions: NDArray[np.float64] = field(repr=False)
    _schema: pd.Index | None = field(repr=False)

    @property
    def n_components(self) -> int:
        return int(self._directions.shape[1])

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Project held-out rows using the fitted feature schema and preprocessing."""
        schema = _columns(features)
        if (self._schema is None and schema is not None) or (
            self._schema is not None and (schema is None or not schema.equals(self._schema))
        ):
            raise DataValidationError(
                "Inverse regression feature columns must match training columns in the same order."
            )
        x = numeric_array(features, dimensions=(2,), minimum_rows=1)
        if x.shape[1] != len(self._mean):
            raise DataValidationError("Inverse regression feature count must match the fitted projection.")
        with np.errstate(over="ignore", invalid="ignore"):
            projected = ((x / self._scale) - self._mean) @ self._directions
        if not np.isfinite(projected).all():
            raise DataValidationError("Inverse regression projection exceeds the supported numeric range.")
        return projected


def fit_inverse_regression(
    features: ArrayLike,
    response: ArrayLike,
    *,
    method: InverseRegressionMethod,
    n_components: int = 1,
    n_slices: int = 8,
) -> InverseRegressionProjection:
    """Fit SIR or SAVE to ordered scalar response values on training rows only.

    Whiten with the training empirical covariance. Split by empirical response
    quantiles without breaking response ties. SIR averages outer products of
    slice means; SAVE averages squared deviations of slice covariances from
    identity. All covariances use population denominators. If ties collapse
    quantiles, the result reports the actual slices. SAVE needs at least three
    rows in every realized slice and can be noisy even with more rows.

    SIR exploits changing conditional means and assumes linearity of inverse
    conditional expectations in the sufficient coordinates; SAVE also uses
    conditional variances, under an additional constant-variance assumption.
    Neither method selects dimension or proves sufficiency. A symmetric
    response may hide its directions from SIR. Rank-deficient feature designs
    and numerically unidentified requested directions are rejected.
    """
    if method not in ("sir", "save"):
        raise DataValidationError("Inverse regression method must be 'sir' or 'save'.")
    schema = _columns(features)
    validate_alignment(features, response)
    x = numeric_array(features, dimensions=(2,), minimum_rows=4)
    y = numeric_array(response, dimensions=(1,), minimum_rows=4)
    rows, width = x.shape
    if len(y) != rows or width >= rows:
        raise DataValidationError("Inverse regression needs aligned rows and more rows than feature columns.")
    components = _count(n_components, 1, width, "component count")
    slices = _count(n_slices, 2, rows, "slice count")
    quantile_ranks = (np.arange(1, slices, dtype=np.int64) * rows - 1) // slices
    cuts = np.unique(np.sort(y)[quantile_ranks])
    cuts = cuts[cuts < y.max()]
    codes = np.searchsorted(cuts, y, side="left")
    counts = np.bincount(codes, minlength=len(cuts) + 1)
    if len(counts) < 2 or (method == "sir" and components >= len(counts)):
        raise DataValidationError("Too few distinct response slices for the requested inverse regression dimension.")
    if method == "save" and np.any(counts < 3):
        raise DataValidationError(
            "SAVE needs at least three training observations in every realized slice.",
            suggestions=["Decrease the requested number of slices or increase the sample size."],
        )
    scale = np.max(np.abs(x), axis=0)
    scale[scale == 0] = 1
    x /= scale
    mean = x.mean(axis=0)
    x -= mean
    try:
        left, singular, right = np.linalg.svd(x, full_matrices=False)
        if singular[-1] <= singular[0] * max(1e-12, np.finfo(float).eps * max(x.shape)):
            raise DataValidationError("Inverse regression requires a full-rank training feature covariance.")
        # Whiten in the right-singular-vector basis. Lift the kernel
        # directions back to preprocessed feature coordinates at the end.
        root_n = np.sqrt(float(rows))
        whitened = left * root_n
        kernel = np.zeros((width, width))
        identity = np.eye(width)
        order = np.argsort(codes, kind="stable")
        start = 0
        for group_size in counts:
            count = int(group_size)
            block = whitened[order[start : start + count]]
            center = block.mean(axis=0)
            if method == "sir":
                contribution = np.outer(center, center)
            else:
                centered = block - center
                difference = identity - (centered.T @ centered) / count
                contribution = difference @ difference
            kernel += (count / rows) * contribution
            start += count
        eigenvalues, vectors = np.linalg.eigh(kernel)
    except np.linalg.LinAlgError as exc:
        raise DataValidationError("Inverse regression matrix decomposition did not converge.") from exc
    tolerance = max(1e-12, eigenvalues[-1] * width * np.finfo(float).eps)
    boundary = width - components
    if eigenvalues[boundary] <= tolerance or (
        boundary and eigenvalues[boundary] - eigenvalues[boundary - 1] <= tolerance
    ):
        raise DataValidationError(
            "Requested inverse regression subspace is not identified by a separated kernel eigenspace."
        )
    directions = ((right.T * root_n) / singular) @ vectors[:, -1 : -components - 1 : -1]
    for j in range(components):
        pivot = int(np.argmax(np.abs(directions[:, j])))
        if directions[pivot, j] < 0:
            directions[:, j] *= -1
    for arr in (scale, mean, directions):
        arr.setflags(write=False)
    return InverseRegressionProjection(
        method,
        tuple(map(float, np.maximum(eigenvalues[::-1], 0.0))),
        tuple(map(int, counts)),
        tuple(map(float, cuts)),
        scale,
        mean,
        directions,
        schema,
    )
