"""Cross-fitted R and doubly robust learners for heterogeneous binary treatment effects."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from omniforge.core.exceptions import CausalInferenceError, DataValidationError
from omniforge.evaluation._inference_inputs import numeric_array, rng_for_seed, validate_alignment

OrthogonalLearnerMethod = Literal["r", "dr"]


@dataclass(frozen=True, slots=True, eq=False)
class OrthogonalNuisanceEvidence:
    """Out-of-fold nuisance prediction evidence in the input ordering."""

    fold: NDArray[np.intp]
    propensity: NDArray[np.float64]
    marginal_outcome: NDArray[np.float64] | None
    control_outcome: NDArray[np.float64] | None
    treated_outcome: NDArray[np.float64] | None


@dataclass(frozen=True, slots=True, eq=False)
class FittedOrthogonalLearner:
    method: OrthogonalLearnerMethod
    n_control: int
    n_treated: int
    required_overlap_margin: float
    observed_overlap_margin: float
    random_seed: int
    nuisance: OrthogonalNuisanceEvidence
    _width: int = field(repr=False)
    _schema: pd.Index | None = field(repr=False)
    _cate: Any = field(repr=False)

    def predict(self, covariates: ArrayLike) -> NDArray[np.float64]:
        """Predict CATE for supplied pretreatment covariates; no outcomes needed."""
        schema = covariates.columns if isinstance(covariates, pd.DataFrame) else None
        if (self._schema is None and schema is not None) or (
            self._schema is not None and (schema is None or not schema.equals(self._schema))
        ):
            raise DataValidationError("CATE prediction columns must match training columns and order.")
        x = numeric_array(covariates, dimensions=(2,), minimum_rows=1)
        if x.shape[1] != self._width:
            raise DataValidationError("CATE prediction covariates do not match the fitted feature count.")
        return _prediction(self._cate, x, "CATE")


def _prediction(regressor: Any, x: NDArray[np.float64], stage: str) -> NDArray[np.float64]:
    try:
        return _model_prediction(regressor, x)
    except (AttributeError, ValueError, TypeError, OverflowError, DataValidationError) as exc:
        raise CausalInferenceError(f"{stage} regressor did not produce aligned finite predictions.") from exc


def _model_prediction(regressor: Any, x: NDArray[np.float64]) -> NDArray[np.float64]:
    prediction = numeric_array(regressor.predict(x), dimensions=(1,), minimum_rows=len(x))
    if len(prediction) != len(x):
        raise DataValidationError("Regression prediction row count must match its inputs.")
    return prediction


def _train(
    prototype: Any,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    stage: str,
    weights: NDArray[np.float64] | None = None,
) -> Any:
    try:
        model = clone(prototype)
        if weights is None:
            model.fit(x, y)
        else:
            model.fit(x, y, sample_weight=weights)
        return model
    except (AttributeError, ValueError, TypeError, OverflowError) as exc:
        raise CausalInferenceError(
            f"{stage} estimator could not be fitted on its designated rows.",
            suggestions=["Use sklearn-compatible estimators; the R-stage final estimator needs sample_weight."],
        ) from exc


def _propensity(classifier: Any, x: NDArray[np.float64]) -> NDArray[np.float64]:
    try:
        classes = np.asarray(classifier.classes_)
        if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
            raise DataValidationError("Classifier probability columns must identify treatment levels.")
        probability = numeric_array(classifier.predict_proba(x), dimensions=(2,), minimum_rows=len(x))
        if (
            probability.shape != (len(x), 2)
            or not ((probability >= 0.0) & (probability <= 1.0)).all()
            or not np.allclose(probability.sum(axis=1), 1.0, atol=1e-7, rtol=0.0)
        ):
            raise DataValidationError("Invalid binary treatment probabilities.")
        return probability[:, int(np.flatnonzero(classes == 1)[0])]
    except (AttributeError, ValueError, TypeError, OverflowError, DataValidationError) as exc:
        raise CausalInferenceError(
            "The propensity model must return valid labelled probabilities for both treatment arms."
        ) from exc


def fit_orthogonal_learner(
    covariates: ArrayLike,
    treatment: ArrayLike,
    outcome: ArrayLike,
    *,
    method: OrthogonalLearnerMethod,
    folds: int = 5,
    minimum_overlap: float = 0.05,
    random_seed: int = 42,
    propensity_model: Any = None,
    outcome_model: Any = None,
    cate_model: Any = None,
) -> FittedOrthogonalLearner:
    """Cross-fit nuisance models and fit one CATE predictor for new covariates.

    Each stratified fold fits fresh nuisance estimators on its complement.
    The R-learner minimizes residualized squared loss, and the DR-learner
    regresses augmented inverse-probability scores on the covariates. Both
    reject estimated overlap violations rather than clipping/omitting rows.
    These are IID, binary-treatment point estimators. Causal interpretation
    requires consistency, no interference, conditional unconfoundedness on
    pretreatment covariates, overlap, and adequate nuisance estimation. The
    evidence arrays are out-of-fold predictions, not external validation of
    the CATE stage. Tune models without reusing the final test partition.
    Custom estimators are cloned; include preprocessing within each estimator.
    """
    if method not in ("r", "dr"):
        raise DataValidationError("Orthogonal learner method must be 'r' or 'dr'.")
    rng_for_seed(random_seed)
    if not isinstance(folds, (int, np.integer)) or isinstance(folds, (bool, np.bool_)) or not 2 <= folds <= 10:
        raise DataValidationError("Cross-fitting folds must be an integer between two and ten.")
    if (
        not isinstance(minimum_overlap, Real)
        or isinstance(minimum_overlap, (bool, np.bool_))
        or not 1e-6 <= minimum_overlap < 0.5
    ):
        raise DataValidationError("Minimum overlap must be in [1e-6, 0.5).")
    validate_alignment(covariates, treatment, outcome)
    x = numeric_array(covariates, dimensions=(2,), minimum_rows=20)
    a = numeric_array(treatment, dimensions=(1,), minimum_rows=20)
    y = numeric_array(outcome, dimensions=(1,), minimum_rows=20)
    if a.shape != (len(x),) or y.shape != a.shape or not np.isin(a, [0.0, 1.0]).all():
        raise DataValidationError("Orthogonal learners need equal-length covariates, binary treatment, and outcomes.")
    n_treated = int(a.sum())
    n_control = len(a) - n_treated
    if min(n_treated, n_control) < max(folds, 5):
        raise DataValidationError("Every arm must have enough rows for the declared stratified cross-fit.")
    schema = covariates.columns.copy(deep=True) if isinstance(covariates, pd.DataFrame) else None
    if schema is not None and not schema.is_unique:
        raise DataValidationError("CATE requires unique covariate columns.")
    seed = int(random_seed)
    classifier = (
        propensity_model
        if propensity_model is not None
        else make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    )
    regressor = (
        outcome_model
        if outcome_model is not None
        else HistGradientBoostingRegressor(
            random_state=seed,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=10,
        )
    )
    effect_model = (
        cate_model
        if cate_model is not None
        else HistGradientBoostingRegressor(
            random_state=seed,
            max_iter=150,
            max_leaf_nodes=10,
            min_samples_leaf=15,
        )
    )
    fold_index = np.empty(len(a), dtype=np.intp)
    e = np.empty_like(a)
    m = np.empty_like(y) if method == "r" else None
    m0, m1 = (np.empty_like(y), np.empty_like(y)) if method == "dr" else (None, None)
    splitter = StratifiedKFold(n_splits=int(folds), shuffle=True, random_state=seed)
    for i, (training, holdout) in enumerate(splitter.split(x, a)):
        fold_index[holdout] = i
        clf = _train(classifier, x[training], a[training], "Propensity")
        e[holdout] = _propensity(clf, x[holdout])
        if m is not None:
            fitted = _train(regressor, x[training], y[training], "Marginal outcome")
            m[holdout] = _prediction(fitted, x[holdout], "Marginal outcome")
        else:
            for arm, dest in ((0.0, m0), (1.0, m1)):
                assert dest is not None
                arm_rows = training[a[training] == arm]
                fitted = _train(regressor, x[arm_rows], y[arm_rows], "Arm-specific outcome")
                dest[holdout] = _prediction(fitted, x[holdout], "Arm-specific outcome")
    overlap = np.minimum(e, 1.0 - e)
    margin = float(overlap.min())
    if margin < minimum_overlap:
        raise CausalInferenceError(
            "Out-of-fold propensities violate the requested overlap bound.",
            context={"violating_rows": int(np.count_nonzero(overlap < minimum_overlap))},
            suggestions=["Review overlap or redesign the target population; no rows were silently clipped."],
        )
    with np.errstate(over="ignore", invalid="ignore"):
        if m is not None:
            residual = a - e
            target = (y - m) / residual
            final = _train(
                effect_model, x, numeric_array(target, dimensions=(1,), minimum_rows=len(y)), "R-CATE", residual**2
            )
        else:
            m0 = cast(NDArray[np.float64], m0)
            m1 = cast(NDArray[np.float64], m1)
            target = (m1 - m0) + a * (y - m1) / e - (1 - a) * (y - m0) / (1 - e)
            final = _train(effect_model, x, numeric_array(target, dimensions=(1,), minimum_rows=len(y)), "DR-CATE")
    for v in (fold_index, e, m, m0, m1):
        if v is not None:
            v.setflags(write=False)
    return FittedOrthogonalLearner(
        method,
        n_control,
        n_treated,
        float(minimum_overlap),
        margin,
        seed,
        OrthogonalNuisanceEvidence(fold_index, e, m, m0, m1),
        int(x.shape[1]),
        schema,
        final,
    )
