"""Runtime-only, aligned binary scores emitted by the native holdout producer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omniforge.core.exceptions import DataValidationError
from omniforge.core.performance import compute_df_fingerprint
from omniforge.evaluation.metrics import validate_model_probabilities
from omniforge.models.base import BaseOmniForgeModel

MAX_AUC_ROWS = 10_000


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class NativeAUCEvidence:
    row_ids: pd.Index
    payload_fingerprints: tuple[str, str]
    truth: NDArray[np.float64]
    champion_scores: NDArray[np.float64]
    baseline_scores: NDArray[np.float64]
    positive_class: str
    baseline_name: str
    source: Literal["internal_split", "split_lock"]

    @classmethod
    def capture(
        cls, X: pd.DataFrame, y: np.ndarray, row_ids: pd.Index, champion: BaseOmniForgeModel,
        reference_X: pd.DataFrame, reference: BaseOmniForgeModel, *, source: Literal["internal_split", "split_lock"],
    ) -> NativeAUCEvidence:
        n = len(row_ids)
        if not (4 <= n <= MAX_AUC_ROWS and y.shape == (n,) and n == len(X) == len(reference_X) and row_ids.is_unique
                and X.index.equals(reference_X.index)):
            raise DataValidationError("Held-out AUC requires aligned, uniquely indexed rows within the evidence limit.")
        if not champion.supports_class_probabilities or not reference.supports_class_probabilities:
            raise DataValidationError("Both fitted models must produce binary class probabilities.")
        a, classes = validate_model_probabilities(champion.predict_proba(X), classes=champion.classes_,
                                                   expected_rows=n, expected_index=X.index)
        b, reference_classes = validate_model_probabilities(reference.predict_proba(reference_X), classes=reference.classes_,
                                                              expected_rows=n, expected_index=reference_X.index)
        if len(classes) != 2 or len(reference_classes) != 2 or not np.isin(y, classes).all():
            raise DataValidationError("The held-out outcome and both models must share the same binary class support.")
        negative, positive = classes
        column = np.flatnonzero(reference_classes == positive)
        if len(column) != 1 or not (reference_classes == negative).any():
            raise DataValidationError("The two models do not share the same binary class support.")
        truth = (y == positive).astype(np.float64)
        if not 2 <= truth.sum() <= n - 2:
            raise DataValidationError("At least two observations of each class are required on the holdout.")
        # Back arrays with immutable bytes so even a caller holding a reference
        # cannot set the writeable flag and change scores after publication.
        def frozen(values: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.frombuffer(values.tobytes(), dtype=np.float64)

        return cls(row_ids.copy(deep=True), cls.fingerprints(X.set_axis(row_ids), y), frozen(truth), frozen(a[:, 1]), frozen(b[:, column[0]]),
                   str(positive), reference.name, source)

    @staticmethod
    def fingerprints(X: pd.DataFrame, outcomes: np.ndarray) -> tuple[str, str]:
        return compute_df_fingerprint(X), compute_df_fingerprint(pd.DataFrame({"outcome": outcomes}, index=X.index))
