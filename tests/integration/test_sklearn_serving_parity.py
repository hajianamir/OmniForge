from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.core.types import ModelStage
from omniforge.mlops.registry import ModelRegistry
from omniforge.mlops.serving import ModelServingEngine
from omniforge.models.base import SklearnEstimatorAdapter


def _pipeline() -> Pipeline:
    prepare = ColumnTransformer([
        ("numeric", SimpleImputer(), ["amount"]),
        ("category", OneHotEncoder(handle_unknown="ignore"), ["segment"]),
    ])
    return make_pipeline(prepare, LogisticRegression())


@pytest.mark.integration
def test_mixed_type_pipeline_preserves_predictions_through_signed_registry_and_serving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    training = pd.DataFrame({
        "amount": [1.0, np.nan, 4.0, 8.0, 10.0, 11.0],
        "segment": pd.Categorical(["A", "A", None, "B", "B", "B"]),
    })
    labels = np.array(["stay", "stay", "stay", "leave", "leave", "leave"])
    native = _pipeline().fit(training, labels)
    adapted = SklearnEstimatorAdapter(_pipeline()).fit(training, labels)
    records = [
        {"segment": "A", "amount": None},
        {"segment": "unknown", "amount": 3.0},
        {"segment": None, "amount": 9.0},
    ]
    frame = pd.DataFrame(records)
    frame["segment"] = pd.Categorical(frame["segment"])
    probabilities = native.predict_proba(frame)
    predictions = native.predict(frame)
    assert adapted.feature_names_ == ["amount", "segment"]
    assert adapted.metadata_.classes == native.classes_.tolist()
    assert adapted.supports_class_probabilities
    np.testing.assert_array_equal(adapted.predict(frame), predictions)
    np.testing.assert_allclose(adapted.predict_proba(frame), probabilities)

    registry = ModelRegistry(tmp_path / "registry.db", tmp_path / "artifacts")
    registered = registry.register_model(native, "commercial_pipeline", stage=ModelStage.STAGING)
    loaded, _ = registry.load_model("commercial_pipeline", version=registered.version)
    np.testing.assert_array_equal(loaded.predict(frame), predictions)
    np.testing.assert_allclose(loaded.predict_proba(frame), probabilities)

    engine = ModelServingEngine(registry=registry)
    engine.deploy_from_registry("commercial", "commercial_pipeline", stage=ModelStage.STAGING)
    direct = engine.predict("commercial", frame, return_probabilities=True)
    np.testing.assert_array_equal(direct["predictions"], predictions)
    np.testing.assert_allclose(direct["probabilities"], probabilities)

    # Expose the already-deployed engine through the normal authenticated REST scoring route.
    monkeypatch.setattr("omniforge.api.main.ModelServingEngine", lambda **_: engine)
    client = TestClient(create_app())
    response = client.post(
        "/api/v1/serving/commercial/predict",
        headers={"X-API-Key": get_api_key()},
        json={"records": records, "return_probabilities": True},
    )
    assert response.status_code == 200, response.text
    np.testing.assert_array_equal(response.json()["predictions"], predictions)
    np.testing.assert_allclose(response.json()["probabilities"], probabilities)


@pytest.mark.integration
def test_array_pipeline_retains_native_missing_value_semantics() -> None:
    data = np.array([[0.0], [2.0], [4.0], [12.0]])
    native = make_pipeline(SimpleImputer(strategy="mean"), LogisticRegression()).fit(data, [0, 0, 0, 1])
    model = SklearnEstimatorAdapter(native)
    query = np.array([[np.nan], [10.0]])
    np.testing.assert_allclose(model.predict_proba(query), native.predict_proba(query))


@pytest.mark.integration
def test_adapter_distinguishes_hard_label_projection_from_native_probabilities() -> None:
    data = np.array([[0.0], [2.0], [4.0], [12.0]])
    native = make_pipeline(SimpleImputer(), LinearSVC()).fit(data, [0, 0, 1, 1])
    model = SklearnEstimatorAdapter(native)
    assert not model.supports_class_probabilities
    np.testing.assert_array_equal(model.predict_proba(data).argmax(axis=1), native.predict(data))
