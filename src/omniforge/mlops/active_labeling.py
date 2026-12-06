"""Replayable active labeling on a frozen pool with held-out row protection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import xlogy

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import numeric_array, rng_for_seed
from omniforge.mlops.incremental import (
    IncrementalBatch,
    IncrementalEstimator,
    IncrementalSnapshot,
    _count,
    _identifiers,
)

QueryPolicy = Literal["entropy", "margin", "random"]


@dataclass(frozen=True, slots=True)
class LabelQuery:
    sequence: int
    model_revision: int
    policy: QueryPolicy
    row_ids: tuple[str, ...]
    priorities: tuple[float, ...]


class ActiveLabelingSession:
    """Seed an incremental classifier, then request and commit whole label batches.

    The pool is a private positional copy. Candidate IDs are ordered
    lexicographically before ranking; uncertainty ties break by ID. Random
    priorities use a per-query seed derived from the base seed and sequence.
    Excluded holdout IDs may appear in the supplied feature table but are
    never passed to the classifier when scoring the pool or while fitting.
    There is one pending batch at a time. Replay requires the same pool,
    initial labels, requests, submissions, and numerical environment.
    Query-selected observations cannot be used as unbiased test evidence.
    """

    def __init__(
        self,
        features: ArrayLike,
        *,
        row_ids: Sequence[str],
        n_classes: int,
        budget: int,
        random_seed: int = 42,
        holdout_ids: Sequence[str] = (),
    ) -> None:
        ids = _identifiers(row_ids, maximum=50_000)
        self._features = numeric_array(features, dimensions=(2,), minimum_rows=1)
        if len(self._features) != len(ids):
            raise DataValidationError("Active pool IDs must match feature rows.")
        excluded = frozenset(_identifiers(holdout_ids))
        self._locations = {i: j for j, i in enumerate(ids) if i not in excluded}
        self._budget = _count(budget, 1, len(self._locations), "Query label budget")
        rng_for_seed(random_seed)
        self._seed = int(random_seed)
        self._classes = _count(n_classes, 2, 100, "Class count")
        self._model = IncrementalEstimator(
            task="classification",
            n_features=int(self._features.shape[1]),
            n_classes=self._classes,
            random_seed=self._seed,
            reserved_ids=holdout_ids,
        )
        self._labelled: set[str] = set()
        self._pending: LabelQuery | None = None
        self._history: list[LabelQuery] = []
        self._used = 0

    @property
    def pending(self) -> LabelQuery | None:
        return self._pending

    @property
    def history(self) -> tuple[LabelQuery, ...]:
        return tuple(self._history)

    @property
    def remaining_budget(self) -> int:
        return self._budget - self._used - (len(self._pending.row_ids) if self._pending else 0)

    def snapshot(self) -> IncrementalSnapshot:
        """Training counts and post-seeding metrics; selected-row metrics are biased."""
        return self._model.snapshot()

    def _commit(self, ids: tuple[str, ...], labels: Mapping[str, int]) -> IncrementalBatch:
        if any(i not in self._locations or i in self._labelled for i in ids):
            raise DataValidationError("Labels refer to a held-out, unknown, or already labelled row.")
        targets = [_count(labels[i], 0, self._classes - 1, "Class label") for i in ids]
        result = self._model.update(
            self._features[[self._locations[i] for i in ids]],
            targets,
            row_ids=ids,
            sequence=self._model.snapshot().batches + 1,
        )
        self._labelled.update(ids)
        return result

    def seed(self, labels: Mapping[str, int]) -> IncrementalBatch:
        """Initialize once with explicitly selected examples covering all classes."""
        if self._labelled or not isinstance(labels, Mapping):
            raise DataValidationError("Active labeling requires exactly one initial seed set.")
        ids = _identifiers(list(labels))
        values = {_count(labels[i], 0, self._classes - 1, "Class label") for i in ids}
        if len(values) != self._classes:
            raise DataValidationError("Initial seed labels must cover the complete class vocabulary.")
        return self._commit(tuple(sorted(ids)), labels)

    def query(self, count: int, *, policy: QueryPolicy = "entropy") -> LabelQuery:
        """Return one new batch of requested IDs and their selection priorities."""
        if not self._labelled or self._pending is not None:
            raise DataValidationError("Seed the session and commit any pending query before requesting another.")
        if policy not in ("entropy", "margin", "random"):
            raise DataValidationError("Query policy must be entropy, margin or random.")
        candidates = sorted(self._locations.keys() - self._labelled)
        n = _count(count, 1, min(self.remaining_budget, len(candidates)), "Query count")
        sequence = len(self._history) + 1
        if policy == "random":
            score = np.random.default_rng([self._seed, sequence]).random(len(candidates))
        else:
            probabilities = self._model.predict_proba(self._features[[self._locations[i] for i in candidates]])
            if policy == "entropy":
                score = -np.sum(xlogy(probabilities, probabilities), axis=1)
            else:
                top = np.partition(probabilities, kth=-2, axis=1)[:, -2:]
                score = 1.0 - (top[:, 1] - top[:, 0])
        order = np.argsort(-score, kind="stable")[:n]
        self._pending = LabelQuery(
            sequence,
            self._model.snapshot().batches,
            policy,
            tuple(candidates[i] for i in order),
            tuple(float(score[i]) for i in order),
        )
        return self._pending

    def submit(self, query: LabelQuery, labels: Mapping[str, int]) -> IncrementalBatch:
        """Commit exactly one pending batch. Duplicate or stale submissions fail."""
        if self._pending is None or query != self._pending:
            raise DataValidationError("Label submission does not match the pending query.")
        if not isinstance(labels, Mapping) or set(labels) != set(query.row_ids):
            raise DataValidationError("Submit exactly the pending row IDs with no extras or omissions.")
        result = self._commit(query.row_ids, labels)
        self._used += len(query.row_ids)
        self._history.append(query)
        self._pending = None
        return result

    def predict_proba(self, features: ArrayLike) -> np.ndarray:
        """Score separate evaluation features without querying or updating the session."""
        return self._model.predict_proba(features)
