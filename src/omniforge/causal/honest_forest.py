"""Honest generalized random forests for a binary treatment contrast."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from omniforge.core.exceptions import CausalInferenceError, DataValidationError, DependencyMissingError
from omniforge.evaluation._inference_inputs import numeric_array, rng_for_seed, validate_alignment

ForestDesign = Literal["randomized", "external_nuisance"]


@dataclass(frozen=True, slots=True)
class HonestTreeSplit:
    structure_rows: tuple[int, ...]
    estimation_rows: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class ForestEffectInterval:
    effect: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    confidence_level: float


@dataclass(frozen=True, slots=True, eq=False)
class HonestCausalForest:
    design: ForestDesign
    n_observations: int
    n_treated: int
    n_trees: int
    random_seed: int
    inference: bool
    _width: int = field(repr=False)
    _schema: pd.Index | None = field(repr=False)
    _backend: Any = field(repr=False)

    def honest_splits(self) -> tuple[HonestTreeSplit, ...]:
        """Audit the two disjoint positional row sets used by every fitted tree."""
        return tuple(_honest_splits(self._backend, self.n_observations, self.n_trees))

    def _features(self, covariates: ArrayLike) -> NDArray[np.float64]:
        schema = covariates.columns if isinstance(covariates, pd.DataFrame) else None
        if (self._schema is None and schema is not None) or (
            self._schema is not None and (schema is None or not schema.equals(self._schema))
        ):
            raise DataValidationError("Honest forest prediction columns must match training columns in order.")
        x = numeric_array(covariates, dimensions=(2,), minimum_rows=1)
        if x.shape[1] != self._width or np.max(np.abs(x)) > 1e15:
            raise DataValidationError(
                "Honest forest prediction requires the fitted feature width and representable scales."
            )
        return x

    def predict(self, covariates: ArrayLike) -> NDArray[np.float64]:
        """Estimate the binary-treatment contrast at new covariates."""
        x = self._features(covariates)
        try:
            return _path(self._backend.predict(x), len(x))
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            raise CausalInferenceError("Honest forest effect prediction failed.") from exc

    def predict_interval(self, covariates: ArrayLike, *, confidence_level: float = 0.95) -> ForestEffectInterval:
        """Return pointwise little-bag intervals, not simultaneous uncertainty bands."""
        if not self.inference:
            raise DataValidationError("Fit with inference=True before requesting intervals.")
        if (
            not isinstance(confidence_level, Real)
            or isinstance(confidence_level, (bool, np.bool_))
            or not 0 < confidence_level < 1
        ):
            raise DataValidationError("Forest confidence level must be strictly between zero and one.")
        x = self._features(covariates)
        try:
            point, lower, upper = (
                _path(v, len(x)) for v in self._backend.predict(x, interval=True, alpha=1 - float(confidence_level))
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            raise CausalInferenceError("Honest forest interval prediction failed.") from exc
        if np.any(lower > point) or np.any(upper < point):
            raise CausalInferenceError("Honest forest returned malformed pointwise intervals.")
        return ForestEffectInterval(point, lower, upper, float(confidence_level))


def _path(x: object, rows: int) -> NDArray[np.float64]:
    p = np.asarray(x, dtype=float)
    if p.shape != (rows, 1) or not np.isfinite(p).all():
        raise CausalInferenceError("Honest forest did not return finite, aligned effects.")
    return p[:, 0].copy()


def _honest_splits(model: Any, n: int, trees: int) -> Iterator[HonestTreeSplit]:
    subsamples = model.get_subsample_inds()
    if len(subsamples) != trees or len(model.estimators_) != trees:
        raise CausalInferenceError("Honest forest did not report the declared number of trees.")
    for tree, subsample in zip(model.estimators_, subsamples, strict=True):
        rows = np.asarray(subsample, dtype=np.intp)
        a, b = tree.get_train_test_split_inds()
        if (
            rows.ndim != 1
            or len(rows) == 0
            or np.any((rows < 0) | (rows >= n))
            or not len(a)
            or not len(b)
            or len(np.unique(rows)) != len(rows)
            or not np.array_equal(np.sort(np.r_[a, b]), np.arange(len(rows)))
        ):
            raise CausalInferenceError("Forest honesty audit could not verify disjoint structure and estimation rows.")
        yield HonestTreeSplit(tuple(map(int, rows[a])), tuple(map(int, rows[b])))


def _int(value: int, low: int, high: int, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or not low <= value <= high:
        raise DataValidationError(f"{name} must be an integer between {low} and {high}.")
    return int(value)


def fit_honest_causal_forest(
    covariates: ArrayLike,
    treatment: ArrayLike,
    outcome: ArrayLike,
    *,
    design: ForestDesign,
    propensity: ArrayLike | None = None,
    marginal_outcome: ArrayLike | None = None,
    minimum_overlap: float = 0.05,
    n_trees: int = 120,
    min_leaf: int | None = None,
    random_seed: int = 42,
    inference: bool = False,
) -> HonestCausalForest:
    """Fit an honest generalized random forest on a single binary contrast.

    Use ``randomized`` for constant-probability assignment independent of X.
    Use ``external_nuisance`` for residualized estimation, supplying estimates
    of E[A|X] and E[Y|X] trained on a separate, independent pilot cohort.
    The SDK cannot verify the origin of these estimates. It rejects weak
    empirical arm overlap or out-of-range supplied propensities. Local splits
    enforce variance constraints on both halves; this does not establish
    positivity at arbitrary prediction points. Causal interpretation requires
    no interference, conditional exchangeability, and appropriate study design.
    """
    if design not in ("randomized", "external_nuisance") or not isinstance(inference, bool):
        raise DataValidationError("Declare a supported forest design and a boolean inference setting.")
    rng_for_seed(random_seed)
    if (
        not isinstance(minimum_overlap, Real)
        or isinstance(minimum_overlap, (bool, np.bool_))
        or not 0 < minimum_overlap < 0.5
    ):
        raise DataValidationError("Forest minimum overlap must be between zero and one half.")
    validate_alignment(covariates, treatment, outcome, propensity, marginal_outcome)
    x = numeric_array(covariates, dimensions=(2,), minimum_rows=80)
    a = numeric_array(treatment, dimensions=(1,), minimum_rows=80)
    y = numeric_array(outcome, dimensions=(1,), minimum_rows=80)
    n = len(x)
    if len(a) != n or len(y) != n or not np.isin(a, (0, 1)).all():
        raise DataValidationError("Forest requires aligned covariates, outcomes and binary treatment.")
    treated = int(a.sum())
    if min(treated, n - treated) < max(12, n * minimum_overlap):
        raise DataValidationError("Forest treatment arms have insufficient empirical overlap.")
    trees = _int(n_trees, 8, 512, "Tree count")
    leaf = min(12, n // 10) if min_leaf is None else _int(min_leaf, 2, n // 10, "Minimum leaf rows")
    if n * trees > 12_000_000 or (inference and (trees < 32 or trees % 4)):
        raise DataValidationError("Forest exceeds audit capacity or inference needs >=32 trees divisible by four.")
    schema = covariates.columns.copy(deep=True) if isinstance(covariates, pd.DataFrame) else None
    if schema is not None and not schema.is_unique:
        raise DataValidationError("Forest input requires unique covariate columns.")
    if design == "external_nuisance":
        if propensity is None or marginal_outcome is None:
            raise DataValidationError("Residualized forest requires both externally fitted nuisance vectors.")
        p = numeric_array(propensity, dimensions=(1,), minimum_rows=n)
        m = numeric_array(marginal_outcome, dimensions=(1,), minimum_rows=n)
        if p.shape != a.shape or m.shape != y.shape or np.min(np.minimum(p, 1 - p)) < minimum_overlap:
            raise DataValidationError(
                "External nuisance vectors must be aligned and satisfy the propensity overlap bound."
            )
        with np.errstate(over="ignore", invalid="ignore"):
            a -= p
            y -= m
    elif propensity is not None or marginal_outcome is not None:
        raise DataValidationError("Declare the external_nuisance design when supplying nuisance estimates.")
    if np.max(np.abs(x)) > 1e15 or np.max(np.abs(y)) > 1e15 or not math.isfinite(float(np.max(np.abs(y)))):
        raise DataValidationError("Forest training scale exceeds the supported range; rescale the inputs.")
    try:
        from econml.grf import CausalForest
    except ImportError as exc:
        raise DependencyMissingError(
            "Honest GRF requires EconML.", suggestions=["Install OmniForge with the causal-discovery extra."]
        ) from exc
    try:
        forest = CausalForest(
            n_estimators=trees,
            min_samples_leaf=leaf,
            min_samples_split=2 * leaf,
            max_samples=0.45,
            min_var_fraction_leaf=0.1,
            min_var_leaf_on_val=True,
            n_jobs=1,
            random_state=int(random_seed),
            honest=True,
            inference=inference,
        ).fit(x, a, y)
        for _ in _honest_splits(forest, n, trees):
            pass
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise CausalInferenceError(
            "Honest forest fitting failed; inspect sample size, overlap and numeric scale."
        ) from exc
    return HonestCausalForest(design, n, treated, trees, int(random_seed), inference, int(x.shape[1]), schema, forest)
