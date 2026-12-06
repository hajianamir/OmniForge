"""Train-only UMAP and PaCMAP embeddings with held-out projection."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from omniforge.core.exceptions import DataValidationError, DependencyMissingError, FeatureEngineeringError
from omniforge.evaluation._inference_inputs import numeric_array, rng_for_seed

ManifoldMethod = Literal["umap", "pacmap"]
_PACMAP_LOCK = RLock()


@contextmanager
def _pacmap_seed(module: Any, seed: int) -> Iterator[None]:
    # PaCMAP 0.9 uses a module-level seed for pair generation. Restore it
    # after each use and serialize our calls across models with distinct seeds.
    with _PACMAP_LOCK:
        previous = module._RANDOM_STATE
        module._RANDOM_STATE = seed
        try:
            yield
        finally:
            module._RANDOM_STATE = previous


def _backend(method: ManifoldMethod) -> Any:
    try:
        if method == "umap":
            import umap

            return umap
        import pacmap.pacmap

        return pacmap.pacmap
    except ImportError as exc:
        raise DependencyMissingError(
            f"{method.upper()} requires its optional CPU backend.",
            suggestions=["Install OmniForge with the manifold extra."],
        ) from exc


def _integer(x: int, lower: int, upper: int, name: str) -> int:
    if not isinstance(x, (int, np.integer)) or isinstance(x, (bool, np.bool_)) or not lower <= x <= upper:
        raise DataValidationError(f"{name} must be an integer between {lower} and {upper}.")
    return int(x)


def _matrix(x: ArrayLike, *, minimum: int) -> NDArray[np.float64]:
    values = numeric_array(x, dimensions=(2,), minimum_rows=minimum)
    if len(values) > 50_000 or np.max(np.abs(values)) > 1e15:
        raise DataValidationError(
            "Manifold inputs require manageable row counts and scales; rescale from training data first."
        )
    return values


def _coordinates(path: object, rows: int, width: int) -> NDArray[np.float64]:
    try:
        embedding = numeric_array(path, dimensions=(2,), minimum_rows=rows)  # type: ignore[arg-type]
    except DataValidationError as exc:
        raise FeatureEngineeringError("Manifold backend produced nonfinite embedding coordinates.") from exc
    if embedding.shape != (rows, width):
        raise FeatureEngineeringError("Manifold backend returned an unexpected embedding shape.")
    return embedding


@dataclass(frozen=True, slots=True, eq=False)
class ManifoldProjection:
    method: ManifoldMethod
    n_neighbors: int
    n_components: int
    random_seed: int
    _schema: pd.Index | None = field(repr=False)
    _width: int = field(repr=False)
    _embedding: NDArray[np.float64] = field(repr=False)
    _model: Any = field(repr=False)
    _basis: NDArray[np.float64] | None = field(repr=False)

    @property
    def training_embedding(self) -> NDArray[np.float64]:
        return self._embedding.copy()

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Place held-out observations in the existing training embedding."""
        schema = features.columns if isinstance(features, pd.DataFrame) else None
        if (self._schema is None and schema is not None) or (
            self._schema is not None and (schema is None or not schema.equals(self._schema))
        ):
            raise DataValidationError("Manifold transform requires the fitted column schema and order.")
        x = _matrix(features, minimum=1)
        if x.shape[1] != self._width:
            raise DataValidationError("Manifold transform requires the fitted feature count.")
        try:
            if self.method == "pacmap":
                with _pacmap_seed(_backend("pacmap"), self.random_seed):
                    result = self._model.transform(x, basis=self._basis, init="pca", save_pairs=False)
            else:
                result = self._model.transform(x)
        except (ValueError, RuntimeError, OverflowError) as exc:
            raise FeatureEngineeringError("Manifold backend could not transform held-out observations.") from exc
        return _coordinates(result, len(x), self.n_components)


def fit_manifold(
    features: ArrayLike,
    *,
    method: ManifoldMethod,
    n_components: int = 2,
    n_neighbors: int = 10,
    random_seed: int = 42,
) -> ManifoldProjection:
    """Fit an optional Euclidean manifold backend on training features only.

    UMAP uses seeded optimization. PaCMAP optimizes neighbor, mid-near and
    further pairs and places new observations relative to stored training
    anchors. Transform can depend on held-out batch composition; neither
    method treats an embedding coordinate as a physical distance.
    """
    if method not in ("umap", "pacmap"):
        raise DataValidationError("Manifold method must be 'umap' or 'pacmap'.")
    rng_for_seed(random_seed)
    seed = int(random_seed)
    x = _matrix(features, minimum=12)
    limit = min(int(x.shape[1]) - 1, 16)
    width = _integer(n_components, 2, limit, "Embedding dimension")
    maximum_neighbors = (len(x) - 1) // 4 if method == "pacmap" else len(x) - 1
    neighbors = _integer(n_neighbors, 2, min(200, maximum_neighbors), "Embedding neighbors")
    schema = features.columns.copy(deep=True) if isinstance(features, pd.DataFrame) else None
    if schema is not None and not schema.is_unique:
        raise DataValidationError("Manifold input requires distinct feature columns.")
    if not np.any(np.ptp(x, axis=0) > 0):
        raise DataValidationError("An embedding needs nonconstant training observations.")
    backend = _backend(method)
    try:
        if method == "umap":
            fitted = backend.UMAP(
                n_neighbors=neighbors,
                n_components=width,
                metric="euclidean",
                random_state=seed,
                transform_seed=seed,
                n_jobs=1,
                init="random",
                compatibility_layout=False,
            ).fit(x)
        else:
            # Supplying original training anchors is portable across PaCMAP
            # nearest-neighbor backends and does not serialize the index.
            with _pacmap_seed(backend, seed):
                fitted = backend.PaCMAP(
                    n_neighbors=neighbors, n_components=width, distance="euclidean", random_state=seed, save_tree=False
                ).fit(x, init="pca", save_pairs=False)
    except (ValueError, RuntimeError, OverflowError) as exc:
        raise FeatureEngineeringError("Manifold backend fitting failed; check geometry, scale and neighbors.") from exc
    embedded = _coordinates(fitted.embedding_, len(x), width)
    return ManifoldProjection(
        method, neighbors, width, seed, schema, int(x.shape[1]), embedded, fitted, x if method == "pacmap" else None
    )
