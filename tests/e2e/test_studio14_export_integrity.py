"""Supervisory exports retain the complete scored cohort and metric definition."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterator
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from omniforge.api import workbench as wb
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal, TaskType
from omniforge.mlops.supervisory_monitor import SupervisoryPredictionMonitor
from omniforge.ui.state import get_session_state, load_new_dataset


@pytest.fixture()
def workspace() -> Iterator[tuple[TestClient, dict]]:
    session = uuid4().hex
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id=get_settings().default_tenant_id)
    state = get_session_state(wb._sid(session, principal))
    ref = pd.DataFrame({"x": np.arange(20, dtype=float), "target": np.arange(20, dtype=float)})
    load_new_dataset(state, ref, "reference", "test", default_target="target")
    state.update(
        uap_active_model=LinearRegression().fit(ref[["x"]], ref["target"]),
        uap_active_model_target="target", uap_active_model_name="Test regression", uap_active_feature_cols=["x"],
    )
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": session}) as client:
        yield client, state


def test_supervisory_downloads_bind_all_rows_to_the_displayed_result(workspace: tuple[TestClient, dict]) -> None:
    client, state = workspace
    x = np.linspace(0.123456789123, 1.234567891234, 600)
    actual = x + 0.000000000123
    actual[-2], actual[-1] = 10.0, np.nan
    sample_ids = ["=formula"] + ["repeated-id"] * (len(x) - 1)
    incoming = pd.DataFrame({"x": x, "observed": actual, "sample_id": sample_ids})
    response = client.post(
        "/api/workbench/s14/evaluate-file", data={"actual_col": "observed", "id_col": "sample_id"},
        files={"file": ("samples.csv", incoming.to_csv(index=False), "text/csv")},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["row_counts"] == {
        "input_rows": 600, "scored_rows": 600, "metric_evaluable_rows": 599, "compliance_evaluable_rows": 599,
        "telemetry_preview_rows": 500, "export_rows": 600,
    }
    assert len(result["telemetry_rows"]) == 500
    exact = state["uap_supervisory_scored_df"]
    assert exact["row_position"].to_list() == list(range(1, 601))
    assert exact.loc[598, "status"] == "BREACH"
    assert exact.loc[599, "status"] == "UNAVAILABLE"

    for fmt in ("csv", "xlsx"):
        exported = client.get(f"/api/workbench/s14/export/{fmt}", params={"evaluation_id": result["evaluation_id"]})
        assert exported.status_code == 200, exported.text if fmt == "csv" else exported.status_code
        assert exported.headers["X-OmniForge-Export-Rows"] == "600"
        assert exported.headers["X-OmniForge-Evaluation-ID"] == result["evaluation_id"]
        content = io.BytesIO(exported.content)
        actual_export = pd.read_csv(content) if fmt == "csv" else pd.read_excel(content)
        assert actual_export["row_position"].to_list() == list(range(1, 601))
        assert actual_export.loc[0, "row_id"] == "'=formula"
        assert actual_export.loc[598, "status"] == "BREACH"
        assert actual_export.loc[599, "status"] == "UNAVAILABLE"
        assert actual_export.loc[0, "abs_error"] > 1e-10
        if fmt == "csv":
            raw_rows = list(csv.DictReader(io.StringIO(exported.text)))
            for col in ("model_pred", "abs_error"):
                np.testing.assert_array_equal(
                    [float(row[col]) if row[col] else np.nan for row in raw_rows], exact[col],
                )
        else:
            np.testing.assert_allclose(actual_export["model_pred"], exact["model_pred"], atol=0, rtol=1e-15)
    stale = client.get("/api/workbench/s14/export/csv", params={"evaluation_id": "superseded"})
    assert stale.status_code == 409

    # A previous-version preview artifact cannot provide a complete, full-precision download.
    state["uap_supervisory_scored_df"] = exact.iloc[:500]
    assert client.get("/api/workbench/s14/export/csv").status_code == 409


def test_percentage_eligibility_uses_only_nonzero_actuals_and_keeps_absolute_alarms(
    workspace: tuple[TestClient, dict],
) -> None:
    _, state = workspace

    class ConfirmedRegressor:
        task_type = TaskType.REGRESSION

        @staticmethod
        def predict(X: pd.DataFrame) -> np.ndarray:
            return X["x"].to_numpy()

    state["uap_active_model"] = ConfirmedRegressor()
    batch = pd.DataFrame({"x": [0.5, 1.1e-10, -1.2e-10, 5.0], "target": [0, 1e-10, -1e-10, np.nan]})
    monitor = SupervisoryPredictionMonitor()
    result = monitor.evaluate_incoming(state, batch, model_id="active_champion", max_pct_error=15.0)
    kpis = result["kpis"]
    assert kpis["mape_pct"] == pytest.approx(15.0)
    assert (kpis["mape_eligible_rows"], kpis["mape_omitted_rows"]) == (2, 1)
    assert result["row_counts"]["metric_evaluable_rows"] == 3
    assert result["row_counts"]["compliance_evaluable_rows"] == 2
    assert result["telemetry_rows"][0]["pct_error"] is None
    assert result["telemetry_rows"][0]["status"] == "UNAVAILABLE"
    assert result["telemetry_rows"][2]["status"] == "BREACH"
    scaled = monitor.evaluate_incoming(state, batch * 1e5, model_id="active_champion", max_pct_error=15.0)
    assert scaled["kpis"]["mape_pct"] == kpis["mape_pct"]
    assert scaled["telemetry_rows"][2]["status"] == "BREACH"

    absolute = monitor.evaluate_incoming(state, batch.iloc[:1], model_id="active_champion", max_abs_error=0.1)
    assert absolute["kpis"]["mae"] == 0.5
    assert absolute["kpis"]["mape_pct"] is None
    assert absolute["row_counts"]["compliance_evaluable_rows"] == 1
    assert absolute["alarms"][0]["reason"].startswith("|Err|")
    score_only = monitor.evaluate_incoming(state, batch[["x"]], model_id="active_champion")
    assert score_only["row_counts"]["scored_rows"] == 4
    assert score_only["row_counts"]["compliance_evaluable_rows"] == 0
    assert score_only["telemetry_rows"][0]["status"] == "UNAVAILABLE"

    class ComparisonRegressor(ConfirmedRegressor):
        @staticmethod
        def predict(X: pd.DataFrame) -> np.ndarray:
            return 2.0 * X["x"].to_numpy()

    state["uap_baseline_models"] = {"target": {"comparison": {"model": ComparisonRegressor(), "feature_cols": ["x"]}}}
    matched = monitor.evaluate_incoming(state, batch, model_id="active_champion")
    assert matched["kpis"]["baseline_mape_pct"] == pytest.approx(130.0)
    assert (matched["kpis"]["baseline_mape_eligible_rows"], matched["kpis"]["baseline_mape_omitted_rows"]) == (2, 1)


def test_classification_artifact_keeps_full_precision_confidence(workspace: tuple[TestClient, dict]) -> None:
    _, state = workspace

    class ConfirmedClassifier:
        task_type = TaskType.BINARY_CLASSIFICATION
        classes_ = np.array(["A", "B"])

        @staticmethod
        def predict(X: pd.DataFrame) -> np.ndarray:
            return np.where(X["x"] < 0.0, "A", "B")

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            positive = np.where(self.predict(X) == "B", 0.7323456789123, 0.2676543210877)
            return np.column_stack([1.0 - positive, positive])

    state["uap_active_model"] = ConfirmedClassifier()
    incoming = pd.DataFrame({"x": np.arange(-300, 300, dtype=float), "target": ["A"] * 300 + ["B"] * 299 + ["C"]})
    result = SupervisoryPredictionMonitor().evaluate_incoming(state, incoming, model_id="active_champion")
    assert result["row_counts"]["scored_rows"] == 600
    assert result["row_counts"]["metric_evaluable_rows"] == 599
    exact = state["uap_supervisory_scored_df"]
    assert exact.loc[599, "confidence_pct"] == pytest.approx(73.23456789123, rel=1e-14)
    assert exact.loc[599, "status"] == "UNAVAILABLE"


def test_cusum_display_preserves_the_late_crossing_and_xlsx_uses_all_observations(
    workspace: tuple[TestClient, dict],
) -> None:
    client, state = workspace
    state["uap_supervisory_result"] = {"spc_limits": {"center": 0.0, "sigma": 1.0}, "kpis": {"n_records": 500}}
    state["uap_supervisory_residual_sequence"] = np.r_[np.zeros(445), np.full(55, 2.0)]
    request = {"studio_id": "14", "chart_id": "cusum_sequential_control"}
    preview = client.post("/api/workbench/charts/generate", json=request)
    assert preview.status_code == 200, preview.text
    payload = preview.json()
    assert payload["kpis"]["Alarm Points"] == 53
    assert payload["kpis"]["First Change-Point"] == 448
    assert payload["kpis"]["Computed Observations"] == 500
    assert payload["kpis"]["Displayed Observations"] == 420
    assert next(point for point in payload["data"]["points"] if point["step"] == 448)["alarm"]
    assert payload["data"]["points"][-1]["step"] == 500

    downloaded = client.post("/api/workbench/charts/export", json={**request, "format": "xlsx"})
    assert downloaded.status_code == 200
    exported = pd.read_excel(io.BytesIO(downloaded.content), sheet_name="Chart_Data")
    assert exported["Observation_Index"].to_list() == list(range(1, 501))
    assert exported["Exceeds_H_Limit"].sum() == 53
