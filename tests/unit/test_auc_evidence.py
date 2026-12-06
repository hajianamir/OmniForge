from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from omniforge.automl.backends import AutoMLBackendHub
from omniforge.core.exceptions import DataValidationError, EvaluationError
from omniforge.evaluation.auc_evidence import NativeAUCEvidence
from omniforge.models.base import BaseOmniForgeModel


def _model(name: str, classes: list[str], probabilities: object) -> Mock:
    model = Mock(spec=BaseOmniForgeModel)
    model.name = name
    model.classes_ = np.array(classes)
    model.supports_class_probabilities = True
    model.predict_proba.return_value = probabilities
    return model


def test_capture_uses_the_same_positive_class_when_model_column_order_differs() -> None:
    rows = pd.Index([130, 11, 28, 12, 70])
    X = pd.DataFrame({"x": [0, 3, 1, 2, 4]}, index=rows)
    y = np.array(["B", "A", "A", "B", "A"])
    a = [0.17, 0.29, 0.12, 0.71, 0.59]
    b = [0.66, 0.56, 0.44, 0.89, 0.39]
    model = _model("model", ["A", "B"], pd.DataFrame({"A": 1 - np.array(a), "B": a}, index=rows))
    ref = _model("reference", ["B", "A"], pd.DataFrame({"B": b, "A": 1 - np.array(b)}, index=rows))
    evidence = NativeAUCEvidence.capture(X, y, rows, model, X, ref, source="internal_split")
    np.testing.assert_array_equal(evidence.truth, [1, 0, 0, 1, 0])
    np.testing.assert_array_equal(evidence.champion_scores, a)
    np.testing.assert_array_equal(evidence.baseline_scores, b)
    assert evidence.positive_class == "B" and evidence.row_ids.equals(rows)
    model.predict_proba.assert_called_once_with(X)
    ref.predict_proba.assert_called_once_with(X)


@pytest.mark.parametrize("cause,error", [("duplicate", DataValidationError), ("label", DataValidationError),
    ("hard_labels", DataValidationError), ("missing_class", DataValidationError), ("order", EvaluationError),
    ("nonfinite", EvaluationError), ("rows", EvaluationError), ("normalization", EvaluationError)])
def test_capture_does_not_fall_back_to_labels_or_realign_bad_inputs(cause: str, error: type[Exception]) -> None:
    rows = pd.Index([40, 11, 28, 12])
    X = pd.DataFrame({"x": [0, 3, 1, 2]}, index=rows)
    y = np.array(["B", "A", "A", "B"])
    probabilities = pd.DataFrame({"A": [0.1, 0.2, 0.3, 0.4], "B": [0.9, 0.8, 0.7, 0.6]}, index=rows)
    model = _model("model", ["A", "B"], probabilities)
    ref = _model("reference", ["A", "B"], probabilities.copy())
    if cause == "duplicate":
        rows = pd.Index([40, 11, 28, 28])
    elif cause == "label":
        y[-1] = "X"
    elif cause == "missing_class":
        y[-1] = "A"
    elif cause == "hard_labels":
        ref.supports_class_probabilities = False
    elif cause == "order":
        ref.predict_proba.return_value = probabilities[["B", "A"]]
    elif cause == "nonfinite":
        probabilities.loc[40, "A"] = np.nan
    elif cause == "rows":
        ref.predict_proba.return_value = probabilities.iloc[::-1]
    else:
        probabilities.loc[40, "A"] = 0.4
    with pytest.raises(error):
        NativeAUCEvidence.capture(X, y, rows, model, X, ref, source="split_lock")
    model.predict.assert_not_called()
    ref.predict.assert_not_called()


def test_native_sdk_does_not_capture_row_scores_without_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(787)
    x = rng.normal(size=82)
    frame = pd.DataFrame({"x": x, "outcome": (x + rng.normal(size=x.size) > 0).astype(int)})
    capture = Mock(wraps=NativeAUCEvidence.capture)
    monkeypatch.setattr(NativeAUCEvidence, "capture", capture)
    result = AutoMLBackendHub.run(frame, "outcome", time_budget_seconds=10, strict_native_duplicates=True)
    assert result.auc_holdout is None
    capture.assert_not_called()
