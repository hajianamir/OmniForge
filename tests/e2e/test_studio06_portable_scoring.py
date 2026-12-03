"""Regressions for prepared-input scoring and portable approximation disclosures."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

from omniforge.api import workbench
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.evaluation.equations import ModelEquationExtractor, portable_formula_warning

BASE = "/api/workbench/s06"


@pytest.fixture
def client_state(monkeypatch: pytest.MonkeyPatch):
    state = {}
    monkeypatch.setattr(workbench, "get_session_state", lambda _sid: state)
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        yield client, state


def test_legacy_routes_reject_missing_malformed_and_nonfinite_prepared_inputs(client_state) -> None:
    client, state = client_state
    features = pd.DataFrame({"raw": [0, 1, 0, 1], "engineered": [0, 0, 1, 1]})
    state.update(
        uap_active_model=LinearRegression().fit(features, 10 + 2 * features.raw + 5 * features.engineered),
        uap_active_model_target="outcome",
        uap_active_feature_cols=list(features.columns),
    )
    for record in ({"raw": 1}, *({"raw": 1, "engineered": v} for v in (None, "broken", "inf", "-inf"))):
        result = client.post(f"{BASE}/predict-single", json={"record": record})
        assert result.status_code == 422, result.text
    valid = client.post(f"{BASE}/predict-single", json={"record": {"engineered": 1, "raw": 1}})
    assert valid.status_code == 200, valid.text
    assert valid.json()["prediction"] == pytest.approx(17)

    for source in ("raw\n1\n", "raw,engineered\n1,1\n1,broken\n", "raw,engineered\n1,\n", "raw,engineered\n1,inf\n"):
        result = client.post(f"{BASE}/predict-batch", files={"file": ("incoming.csv", source, "text/csv")})
        assert result.status_code == 422, result.text
        assert "uap_future_prediction_result" not in state
    valid = client.post(f"{BASE}/predict-batch", files={"file": ("incoming.csv", "engineered,raw\n1,1\n", "text/csv")})
    assert valid.status_code == 200, valid.text
    assert valid.json()["preview"][0]["predicted_outcome"] == pytest.approx(17)


def test_low_fidelity_download_is_labeled_for_inspection(client_state) -> None:
    client, state = client_state
    X = pd.DataFrame(np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (150, 1)), columns=["x1", "x2"])
    y = X.x1 ^ X.x2
    model = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X.iloc[:200], y.iloc[:200])
    ref = X.iloc[200:]
    assert model.score(ref, y.iloc[200:]) == 1
    equation = ModelEquationExtractor.extract(model, X_reference=ref, feature_names=list(X.columns))
    assert equation.surrogate_fidelity_r2 is not None and equation.surrogate_fidelity_r2 < 0
    assert "Weak surrogate fidelity" in (equation.portable_formula_warning or "")
    assert "inspection only" in equation.formula_python
    state["uap_active_model_equation"] = equation.model_dump()
    response = client.get(f"{BASE}/export-formula")
    assert response.status_code == 200, response.text
    assert '_inspection.py"' in response.headers["content-disposition"]
    assert "Standalone Analytical Approximation" in response.text
    assert "Weak surrogate fidelity" in response.text and "inspection only" in response.text
    assert "80 reserved reference rows" in response.text
    compile(response.text, "<portable-inspection>", "exec")


def test_formula_warning_distinguishes_unverified_and_exact() -> None:
    assert "unverified" in (portable_formula_warning("exact_decision_rules", None, {}) or "")
    assert portable_formula_warning("exact_closed_form", None, {}) is None
    reserved = {"scope": "randomly_reserved_reference_rows", "n_evaluation": 40}
    assert portable_formula_warning("architecture_plus_surrogate", 0.8, reserved) is None


@pytest.mark.parametrize("validation", [
    {"n_evaluation": 40},
    {"scope": "randomly_reserved_reference_rows"},
    {"scope": "training_reference_rows", "n_evaluation": 40},
    {"scope": "randomly_reserved_reference_rows", "n_evaluation": 0},
    {"scope": "randomly_reserved_reference_rows", "n_evaluation": True},
])
def test_legacy_surrogate_high_r2_requires_reserved_evaluation(client_state, validation) -> None:
    client, state = client_state
    state["uap_active_model_equation"] = {
        "equation_type": "architecture_plus_surrogate",
        "surrogate_fidelity_r2": 0.99,
        "surrogate_validation": validation,
        "formula_python": "def predict_outcome(row):\n    return 1",
    }
    response = client.get(f"{BASE}/export-formula")
    assert response.status_code == 200, response.text
    assert '_inspection.py"' in response.headers["content-disposition"]
    assert "Surrogate fidelity is unverified" in response.text
