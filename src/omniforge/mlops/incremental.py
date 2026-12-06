"""Bounded, ordered partial fitting with batch-prequential evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.linear_model import SGDClassifier, SGDRegressor

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import numeric_array, rng_for_seed

IncrementalTask = Literal["classification", "regression"]
_MAX_ROWS = 1_000_000
_MAX_BATCH = 50_000


def _count(value: int, lower: int, upper: int, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or not lower <= value <= upper:
        raise DataValidationError(f"{name} must be an integer between {lower} and {upper}.")
    return int(value)


def _identifiers(ids: Sequence[str], *, maximum: int = _MAX_ROWS) -> tuple[str, ...]:
    if not isinstance(ids, (tuple, list)) or len(ids) > maximum:
        raise DataValidationError("Row IDs must be provided as a bounded list or tuple.")
    if any(not isinstance(x, str) or not x.strip() or len(x) > 256 for x in ids) or len(set(ids)) != len(ids):
        raise DataValidationError("Row IDs must be distinct nonblank strings of at most 256 characters.")
    return tuple(ids)


@dataclass(frozen=True, slots=True)
class IncrementalSnapshot:
    batches: int
    trained_rows: int
    scored_rows: int
    mean_loss: float | None
    accuracy: float | None


@dataclass(frozen=True, slots=True)
class IncrementalBatch:
    """Predictions and metrics produced before any row of this batch was fitted."""

    sequence: int
    predictions: tuple[float, ...] | None
    mean_loss: float | None
    accuracy: float | None
    snapshot: IncrementalSnapshot


class IncrementalEstimator:
    """Seeded SGD estimation with fixed feature width and optional reserved IDs.

    Regression uses squared loss; classification uses log loss with a fixed
    vocabulary of integer labels 0..n_classes-1. Input features must already
    be prepared without looking at future or reserved test data. A cold batch
    trains but is not scored. Later batches are fully scored with the previous
    estimator before one partial_fit. This differs from scoring each row with
    an update between rows. Call serially, in stream order.
    """

    def __init__(
        self,
        *,
        task: IncrementalTask,
        n_features: int,
        n_classes: int | None = None,
        random_seed: int = 42,
        reserved_ids: Sequence[str] = (),
        max_rows: int = _MAX_ROWS,
    ) -> None:
        self._width = _count(n_features, 1, 10_000, "Feature count")
        self._max_rows = _count(max_rows, 1, _MAX_ROWS, "Training row cap")
        rng_for_seed(random_seed)
        self._reserved = frozenset(_identifiers(reserved_ids))
        self._seen: set[str] = set()
        self._task = task
        self._classes: NDArray[np.int64] | None = None
        self._model: SGDClassifier | SGDRegressor
        if task == "classification" and n_classes is not None:
            self._classes = np.arange(_count(n_classes, 2, 100, "Class count"), dtype=np.int64)
            self._model = SGDClassifier(loss="log_loss", random_state=int(random_seed), shuffle=False)
        elif task == "regression" and n_classes is None:
            self._model = SGDRegressor(loss="squared_error", random_state=int(random_seed), shuffle=False)
        else:
            raise DataValidationError("Specify classification with n_classes, or regression without n_classes.")
        self._state = IncrementalSnapshot(0, 0, 0, None, None)
        self._correct = 0

    def _features(self, features: ArrayLike) -> NDArray[np.float64]:
        x = numeric_array(features, dimensions=(2,), minimum_rows=1)
        if x.shape[1] != self._width or len(x) > _MAX_BATCH:
            raise DataValidationError("Features must have the fitted width and at most 50,000 rows per batch.")
        return x

    def snapshot(self) -> IncrementalSnapshot:
        return self._state

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Predict without updating the estimator or prequential metrics."""
        if not self._state.batches:
            raise DataValidationError("Train an initial batch before making predictions.")
        return numeric_array(self._model.predict(self._features(features)), dimensions=(1,), minimum_rows=1)

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Probability columns are in declared class order."""
        if not self._state.batches or not isinstance(self._model, SGDClassifier):
            raise DataValidationError("Probability predictions require a trained incremental classifier.")
        return self._probabilities(self._model, self._features(features))

    @staticmethod
    def _probabilities(model: SGDClassifier, x: NDArray[np.float64]) -> NDArray[np.float64]:
        probability = numeric_array(model.predict_proba(x), dimensions=(2,), minimum_rows=len(x))
        if (
            np.any(probability < 0)
            or np.any(probability > 1)
            or not np.allclose(probability.sum(axis=1), 1, atol=1e-12)
        ):
            raise DataValidationError("Incremental classifier returned invalid probabilities.")
        return probability

    def update(
        self, features: ArrayLike, targets: ArrayLike, *, row_ids: Sequence[str], sequence: int
    ) -> IncrementalBatch:
        """Consume the next batch; invalid batches leave model and metrics unchanged."""
        previous = self._state
        if _count(sequence, 1, self._max_rows, "Batch sequence") != previous.batches + 1:
            raise DataValidationError("Batch sequence must immediately follow the last committed batch.")
        ids = _identifiers(row_ids, maximum=_MAX_BATCH)
        x = self._features(features)
        y = numeric_array(targets, dimensions=(1,), minimum_rows=1)
        if len(x) != len(ids) or len(y) != len(ids):
            raise DataValidationError("Features, targets and IDs must identify the same batch rows.")
        if self._seen.intersection(ids) or self._reserved.intersection(ids):
            raise DataValidationError("A batch contains already trained or reserved holdout rows.")
        if previous.trained_rows + len(ids) > self._max_rows:
            raise DataValidationError("Incremental training row cap exceeded.")
        if self._classes is not None and not np.isin(y, self._classes).all():
            raise DataValidationError("Targets must be in the declared classification vocabulary.")
        batch_loss = None
        batch_accuracy = None
        predictions = None
        scored = previous.scored_rows
        mean = previous.mean_loss
        correct = self._correct
        if previous.batches:
            pred: NDArray[np.float64] | NDArray[np.intp]
            if isinstance(self._model, SGDClassifier):
                p = self._probabilities(self._model, x)
                pred = p.argmax(axis=1)
                hits = int(np.count_nonzero(pred == y))
                batch_accuracy = hits / len(x)
                correct += hits
                batch_loss = float(
                    np.mean(-np.log(np.maximum(p[np.arange(len(x)), y.astype(np.int64)], np.finfo(float).tiny)))
                )
            else:
                pred = numeric_array(self._model.predict(x), dimensions=(1,), minimum_rows=len(x))
                with np.errstate(over="ignore", invalid="ignore"):
                    batch_loss = float(np.mean(np.square(pred - y)))
            if not math.isfinite(batch_loss):
                raise DataValidationError("Prequential loss exceeds the numeric range; rescale the inputs.")
            predictions = tuple(map(float, pred))
            scored += len(x)
            mean = batch_loss if mean is None else mean + (batch_loss - mean) * (len(x) / scored)
        # Train a private candidate. A failed backend call cannot partially
        # update coefficients, batch receipts, or the prequential ledger.
        candidate = deepcopy(self._model)
        try:
            if isinstance(candidate, SGDClassifier):
                candidate.partial_fit(x, y.astype(np.int64), classes=self._classes)
            else:
                candidate.partial_fit(x, y)
        except (ValueError, FloatingPointError, OverflowError) as exc:
            raise DataValidationError("Incremental partial_fit failed; check the feature and target scales.") from exc
        if not np.isfinite(candidate.coef_).all() or not np.isfinite(candidate.intercept_).all():
            raise DataValidationError("Incremental partial_fit produced nonfinite parameters.")
        state = IncrementalSnapshot(
            previous.batches + 1,
            previous.trained_rows + len(x),
            scored,
            mean,
            correct / scored if self._task == "classification" and scored else None,
        )
        self._model = candidate
        self._seen.update(ids)
        self._correct = correct
        self._state = state
        return IncrementalBatch(sequence, predictions, batch_loss, batch_accuracy, state)
