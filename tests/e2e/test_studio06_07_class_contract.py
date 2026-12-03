"""Workbench prediction and interpretability preserve fitted label and row identities."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api import workbench as wb
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal, TaskType
from omniforge.evaluation.interpretability import InterpretabilityEngine
from omniforge.ui.state import get_session_state, record_active_holdout

PREFIX = "/api/workbench"


class FixtureClassifier:
    task_type = TaskType.BINARY_CLASSIFICATION
    supports_class_probabilities = True

    def __init__(
        self, classes: list[str] | None = None, *, probability_fault: str | None = None, label_fault: str | None = None,
    ) -> None:
        self.classes_ = np.array(classes if classes is not None else ["low", "high"])
        self.probability_fault = probability_fault
        self.label_fault = label_fault

    def predict(self, data: pd.DataFrame) -> np.ndarray | pd.Series:
        valid = np.where(data["x"].to_numpy() > 0, "high", "low")
        if self.label_fault == "outside_classes":
            return np.repeat("other", len(data))
        if self.label_fault == "extra_label":
            return np.r_[valid, "low"]
        if self.label_fault == "missing":
            return np.repeat(None, len(data))
        if self.label_fault == "index":
            return pd.Series(valid, index=pd.RangeIndex(start=100, stop=100 + len(data)))
        return valid

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray | pd.DataFrame:
        high = 0.5 + 0.3 * np.tanh(data["x"].to_numpy())
        probabilities = {"low": 1.0 - high, "high": high}
        matrix = np.column_stack([probabilities[label] for label in self.classes_])
        match self.probability_fault:
            case "unnormalized":
                return np.zeros_like(matrix)
            case "out_of_bounds":
                return np.tile([1.1, -0.1], (len(data), 1))
            case "wrong_shape":
                return np.zeros((len(data), 3))
            case "nan":
                return np.full_like(matrix, np.nan)
            case "wrong_columns":
                return pd.DataFrame(matrix, index=data.index, columns=self.classes_[::-1])
            case "wrong_index":
                return pd.DataFrame(matrix, index=pd.RangeIndex(100, 100 + len(data)), columns=self.classes_)
            case "perturbation_only" if len(data) > 1:
                return np.zeros_like(matrix)
        return pd.DataFrame(matrix, index=data.index, columns=self.classes_)


def _session(model: FixtureClassifier) -> tuple[dict[str, Any], dict[str, str]]:
    session = f"class-contract-{uuid.uuid4().hex}"
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id=get_settings().default_tenant_id)
    state = get_session_state(wb._sid(session, principal))
    X = pd.DataFrame({"x": [-2.0, -1.0, 1.0, 2.0], "noise": [0, 1, 0, 1]}, index=[19, 21, 24, 26])
    y = pd.Series(["low", "low", "high", "high"], index=X.index)
    state.update({
        "uap_active_model": model,
        "uap_active_model_name": "Fixture",
        "uap_active_feature_cols": list(X.columns),
        "uap_active_X_test": X,
        "uap_active_y_test": y,
    })
    record_active_holdout(state)
    return state, {"X-Session-ID": session}


def test_single_prediction_probabilities_are_paired_with_the_fitted_classes() -> None:
    semantic_probabilities = []
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        for order in (["low", "high"], ["high", "low"]):
            _, headers = _session(FixtureClassifier(order))
            result = client.post(f"{PREFIX}/s06/predict-single", json={"record": {"x": 2.0, "noise": 1}}, headers=headers)
            assert result.status_code == 200, result.text
            body = result.json()
            assert body["prediction"] == "high"
            assert body["probability_classes"] == order
            assert body["probability_error"] is None
            semantic_probabilities.append(dict(zip(order, body["probabilities"], strict=True)))
    assert semantic_probabilities[0] == semantic_probabilities[1]
    assert semantic_probabilities[0]["high"] == pytest.approx(0.5 + 0.3 * np.tanh(2.0))


@pytest.mark.parametrize("fault", ["unnormalized", "out_of_bounds", "wrong_shape", "nan", "wrong_columns", "wrong_index"])
def test_single_prediction_keeps_valid_labels_when_probability_output_is_invalid(fault: str) -> None:
    _, headers = _session(FixtureClassifier(probability_fault=fault))
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        result = client.post(f"{PREFIX}/s06/predict-single", json={"record": {"x": 2.0, "noise": 1}}, headers=headers)
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["prediction"] == "high"
    assert body["probabilities"] is None
    assert body["probability_classes"] is None
    assert body["probability_error"]


@pytest.mark.parametrize("fault", ["outside_classes", "extra_label", "missing", "index"])
def test_single_prediction_and_explain_reject_invalid_predicted_labels(fault: str) -> None:
    _, headers = _session(FixtureClassifier(label_fault=fault))
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        single = client.post(f"{PREFIX}/s06/predict-single", json={"record": {"x": 2.0, "noise": 1}}, headers=headers)
        explain = client.post(f"{PREFIX}/s07/explain", json={"row_index": 2}, headers=headers)
    assert single.status_code == explain.status_code == 422
    assert "prepared model inputs" not in single.json()["detail"]


def test_explanations_explain_the_same_class_when_columns_are_permuted() -> None:
    results = []
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        for order in (["low", "high"], ["high", "low"]):
            _, headers = _session(FixtureClassifier(order))
            result = client.post(f"{PREFIX}/s07/explain", json={"row_index": 2}, headers=headers)
            assert result.status_code == 200, result.text
            results.append(result.json())
        requested = client.post(f"{PREFIX}/s07/explain", json={"row_index": 2, "class_label": "low"}, headers=headers)
        unsupported = client.post(f"{PREFIX}/s07/explain", json={"row_index": 2, "class_label": "other"}, headers=headers)
    assert results[0] == results[1]
    result = results[0]
    assert result["heldout_rows"] == 4 and result["row_index"] == 2
    assert result["explanation_class"] == "high" and result["explanation_response"] == "class_probability"
    assert result["global_importance_metric"] == "accuracy"
    assert result["local_explanation"]["prediction"] == pytest.approx(0.5 + 0.3 * np.tanh(1.0), abs=1e-6)
    assert requested.status_code == 200 and requested.json()["explanation_class"] == "low"
    assert requested.json()["local_explanation"]["prediction"] == pytest.approx(0.5 - 0.3 * np.tanh(1.0), abs=1e-6)
    assert unsupported.status_code == 422


def test_explain_validates_generated_probability_batches_and_keeps_accuracy_importance() -> None:
    _, headers = _session(FixtureClassifier(probability_fault="perturbation_only"))
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        result = client.post(f"{PREFIX}/s07/explain", json={"row_index": 2}, headers=headers)
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["global_importance"] and body["global_importance_metric"] == "accuracy"
    assert body["local_explanation"] is None and body["pdp"] is None
    assert "sum to one" in body["explanation_error"]


def test_explain_rejects_misaligned_or_changed_heldout_rows() -> None:
    state, headers = _session(FixtureClassifier())
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        y = state["uap_active_y_test"]
        state["uap_active_y_test"] = y.iloc[::-1]
        mismatched = client.post(f"{PREFIX}/s07/explain", json={"row_index": 0}, headers=headers)
        state["uap_active_y_test"] = pd.Series(y.to_numpy()[::-1], index=y.index)
        different = client.post(f"{PREFIX}/s07/explain", json={"row_index": 0}, headers=headers)
        state["uap_active_y_test"] = y
        state["uap_active_feature_cols"] = list(reversed(state["uap_active_feature_cols"]))
        wrong_schema = client.post(f"{PREFIX}/s07/explain", json={"row_index": 0}, headers=headers)
    assert mismatched.status_code == 400
    assert different.status_code == 409
    assert wrong_schema.status_code == 409


def test_explanatory_sdk_preserves_semantic_probability_under_class_permutation() -> None:
    X = pd.DataFrame({"x": [-1.0, 2.0]}, index=[3, 5])
    forward = FixtureClassifier(["low", "high"])
    reversed_ = FixtureClassifier(["high", "low"])
    expected, first_kind = InterpretabilityEngine.prediction_response(forward, X)
    actual, second_kind = InterpretabilityEngine.prediction_response(reversed_, X)
    np.testing.assert_array_equal(actual, expected)
    assert first_kind == second_kind == "class_probability"
