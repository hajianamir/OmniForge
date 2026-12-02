"""Operational readings and quick training use explicit Studio 14 contracts."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app

BASE = "/api/workbench"


@pytest.fixture()
def client() -> Iterator[TestClient]:
    x = np.arange(40, dtype=float)
    frame = pd.DataFrame({"signal": x, "flow": x % 7, "target": 50 + 3 * x - (x % 7)})
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as service:
        upload = service.post(
            f"{BASE}/s01/upload", files={"file": ("training.csv", frame.to_csv(index=False), "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        yield service


def test_quick_train_rejects_unknown_method_and_declares_single_fit(client: TestClient) -> None:
    unknown = client.post(f"{BASE}/s14/quick-train", json={"method": "ridg_typo"})
    assert unknown.status_code == 422
    non_outcome = client.post(f"{BASE}/s14/quick-train", json={"method": "ridge", "target": "signal"})
    assert non_outcome.status_code == 400
    fitted = client.post(f"{BASE}/s14/quick-train", json={"method": " Random_Forest "})
    assert fitted.status_code == 200, fitted.text
    body = fitted.json()
    assert body["method"] == "random_forest" and body["training_mode"] == "single_model_quick_fit"
    assert body["family"] == "Tree Ensemble" and body["evaluation"]["partition"] == "test"


def test_missing_fitted_columns_reject_but_partial_values_can_use_fitted_imputation(client: TestClient) -> None:
    fitted = client.post(f"{BASE}/s14/quick-train", json={"method": "ridge"})
    assert fitted.status_code == 200, fitted.text
    absent = client.post(f"{BASE}/s14/evaluate-single", json={"record": {"signal": 10}, "actual_value": 80})
    assert absent.status_code == 400
    absent_body = absent.json()
    assert "fitted model inputs are absent" in str(absent_body)
    accepted = client.post(f"{BASE}/s14/evaluate-single", json={
        "record": {"signal": 10, "flow": None}, "actual_value": 80,
    })
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["row_counts"]["scored_rows"] == 1
    assert accepted.json()["input_scope"]["rows_without_observed_inputs"] == 0
    leaking = client.post(f"{BASE}/s14/evaluate-single", json={
        "record": {"signal": 10, "flow": 2}, "actual_col": "flow", "actual_value": 80,
    })
    assert leaking.status_code == 400
    missing = client.post(f"{BASE}/s14/evaluate-single", json={
        "record": {"signal": "inf", "flow": None}, "actual_value": 80,
    })
    assert missing.status_code == 200, missing.text
    assert missing.json()["row_counts"]["scored_rows"] == 0
    assert missing.json()["input_scope"]["rows_without_observed_inputs"] == 1


def test_missing_row_inputs_and_missing_observation_have_distinct_counts(client: TestClient) -> None:
    fitted = client.post(f"{BASE}/s14/quick-train", json={"method": "ridge"})
    assert fitted.status_code == 200, fitted.text
    incoming = pd.DataFrame({
        "signal": [10.0, np.nan, 20.0], "flow": [2.0, np.nan, np.nan], "observed": [78.0, 80.0, np.nan],
    })
    result = client.post(
        f"{BASE}/s14/evaluate-file", data={"actual_col": "observed"},
        files={"file": ("operational.csv", incoming.to_csv(index=False), "text/csv")},
    )
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["row_counts"]["input_rows"] == 3
    assert body["row_counts"]["scored_rows"] == 2
    assert body["row_counts"]["metric_evaluable_rows"] == body["row_counts"]["compliance_evaluable_rows"] == 1
    assert body["input_scope"] == {
        "required_columns": ["signal", "flow"], "rows_without_observed_inputs": 1,
        "observed_outcome_column": "observed", "outcome_rows": 2,
    }
    absent_row, absent_actual = body["telemetry_rows"][1:]
    assert absent_row["model_pred"] is None and absent_row["status"] == "UNAVAILABLE"
    assert absent_row["alert_reason"] == "All fitted input values are missing."
    assert absent_actual["model_pred"] is not None and absent_actual["status"] == "UNAVAILABLE"
    assert body["system_status"] != "NORMAL"


def test_score_only_model_sensitivities_disclose_scope_and_omit_observed_residual(client: TestClient) -> None:
    for method in ("ridge", "random_forest"):
        trained = client.post(f"{BASE}/s14/quick-train", json={"method": method})
        assert trained.status_code == 200, trained.text
    result = client.post(f"{BASE}/s14/evaluate-single", json={"record": {"signal": 10, "flow": 2}})
    assert result.status_code == 200, result.text
    body = result.json()
    sensitivity = body["root_cause_analysis"]
    assert sensitivity["mean_actual_vs_baseline_delta"] is None
    assert sensitivity["mean_unexplained_residual"] is None
    assert "Estimated model sensitivities" in sensitivity["summary_narrative"]
    assert sensitivity["attribution_bridge"]["cohort_rows"] == 1
    assert sensitivity["attribution_bridge"]["features_attempted"] == 2
    assert body["input_scope"]["outcome_rows"] == 0
    assert body["row_counts"]["scored_rows"] == 1
    assert body["row_counts"]["compliance_evaluable_rows"] == 0
