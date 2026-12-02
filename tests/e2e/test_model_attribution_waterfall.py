"""Attribution output preserves signed terms and the independent model endpoint."""

from __future__ import annotations

import io
import uuid
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from omniforge.api import workbench as wb
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal, TaskType
from omniforge.evaluation.interpretability import InterpretabilityEngine
from omniforge.mlops.supervisory_monitor import SupervisoryPredictionMonitor
from omniforge.ui.state import get_session_state, load_new_dataset, record_active_holdout

CHART = {"chart_id": "model_attribution_waterfall", "studio_id": "07"}


class FeatureFixture:
    task_type = TaskType.REGRESSION

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if X.shape[1] == 1:
            return X.iloc[:, 0].to_numpy(dtype=float) ** 2
        return X.prod(axis=1).to_numpy(dtype=float)


def _session(X: pd.DataFrame, estimator: FeatureFixture) -> tuple[dict[str, Any], dict[str, str]]:
    session = f"attribution-{uuid.uuid4().hex}"
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id=get_settings().default_tenant_id)
    state = get_session_state(wb._sid(session, principal))
    y = pd.Series(estimator.predict(X), index=X.index, name="outcome")
    load_new_dataset(state, X.assign(outcome=y), "Analytic fixture", "Synthetic", default_target="outcome")
    state.update({
        "uap_active_model": estimator,
        "uap_active_model_name": "Analytic",
        "uap_active_model_target": "outcome",
        "uap_active_feature_cols": list(X.columns),
        "uap_active_X_test": X,
        "uap_active_y_test": y,
    })
    record_active_holdout(state)
    return state, {"X-Session-ID": session}


@pytest.mark.parametrize(
    ("values", "anchor", "signed_delta", "endpoint"),
    [([2, 0, 0, 10], 1.0, 3.0, 4.0), ([0, -1, 1, 10, -10], 0.0, 0.0, 0.0)],
)
def test_waterfall_uses_scored_anchor_and_keeps_measured_feature_sign(
    values: list[int], anchor: float, signed_delta: float, endpoint: float,
) -> None:
    _, headers = _session(pd.DataFrame({"square_input": values}), FeatureFixture())
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        response = client.post("/api/workbench/charts/generate", headers=headers, json=CHART)
    assert response.status_code == 200, response.text
    chart = response.json()
    assert chart["analysis_scope"]["row_index"] == 0
    assert chart["analysis_scope"]["cohort_rows"] == len(values)
    assert chart["kpis"]["Method"] == "Single-feature replacement"
    bars = chart["data"]["bars"]
    assert bars[0]["end"] == anchor
    assert bars[1]["label"] == "square_input" and bars[1]["delta"] == signed_delta
    assert bars[-1]["end"] == endpoint == chart["kpis"]["Predicted response"]
    assert chart["data"]["unattributed_change"] == 0


def test_interacting_features_keep_separate_remainder_in_json_and_excel() -> None:
    X = pd.DataFrame({"first_feature": [2, 0, 0, 0], "second_feature": [2, 0, 0, 0]})
    model = FeatureFixture()
    sdk = InterpretabilityEngine().local_feature_replacements(model, X)
    assert sdk["contributions"] == {"first_feature": 4.0, "second_feature": 4.0}
    assert sdk["prediction"] == 4.0 and sdk["unattributed_change"] == -4.0
    _, headers = _session(X, model)
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        response = client.post("/api/workbench/charts/generate", headers=headers, json=CHART)
        workbook = client.post("/api/workbench/charts/export", headers=headers, json={**CHART, "format": "xlsx"})
    assert response.status_code == workbook.status_code == 200
    bars = response.json()["data"]["bars"]
    assert [row["delta"] for row in bars] == [0.0, 4.0, 4.0, -4.0, 4.0]
    assert bars[-2]["role"] == "remainder" and bars[-2]["end"] == bars[-1]["end"] == 4.0
    book = load_workbook(io.BytesIO(workbook.content), data_only=True)
    assert book["Chart_Visual"]._images and not book["Chart_Visual"]._charts
    rows = list(book["Chart_Data"].values)
    assert rows[-2] == ("Unattributed", "remainder", 8, -4, 4)
    assert rows[-1] == ("Predicted response", "total", 0, 4, 4)
    metadata = dict(list(book["Statistical_Metadata"].values)[1:])
    assert metadata["Attribution · cohort rows"] == 4


def test_waterfall_reuses_the_selected_studio07_shap_explanation() -> None:
    _, headers = _session(pd.DataFrame({"x": [2, 0, 1, 10]}), FeatureFixture())
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        explanation = client.post("/api/workbench/s07/explain", headers=headers, json={"row_index": 2})
        assert explanation.status_code == 200, explanation.text
        response = client.post("/api/workbench/charts/generate", headers=headers, json=CHART)
    assert response.status_code == 200, response.text
    chart = response.json()
    assert chart["analysis_scope"]["source"] == "Studio 07" and chart["analysis_scope"]["row_index"] == 2
    local = explanation.json()["local_explanation"]
    assert chart["data"]["bars"][0]["end"] == local["expected_value"]
    assert chart["data"]["bars"][1]["delta"] == local["attributions"]["x"]
    assert chart["data"]["bars"][-1]["end"] == local["prediction"] == 1.0


def test_supervisory_waterfall_uses_the_same_focused_cohort_as_the_drivers() -> None:
    X = pd.DataFrame({"a": [2, 0, 0, 0], "b": [2, 0, 0, 0], "c": [2, 0, 0, 0]})
    model = FeatureFixture()
    state, headers = _session(X, model)
    analysis, diagnostics = SupervisoryPredictionMonitor._analyze_root_causes(
        estimator=model, X_primary=X, ref_df=X.iloc[1:], preds_scalar=model.predict(X),
        base_scalar=np.full(len(X), 100.0), actuals_scalar=None, response_class=None, target_name="outcome",
        breach_indices=[0],
    )
    state["uap_supervisory_result"] = {"root_cause_analysis": analysis}
    assert analysis["attribution_bridge"]["contributions"] == {"a": 4.0, "b": 4.0, "c": 4.0}
    assert analysis["attribution_bridge"]["unattributed_change"] == diagnostics[0]["unattributed_model_change"] == -4.0
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        response = client.post("/api/workbench/charts/generate", headers=headers, json={**CHART, "studio_id": "14"})
    assert response.status_code == 200, response.text
    chart = response.json()
    assert chart["analysis_scope"]["source"] == "Studio 14"
    assert chart["analysis_scope"]["cohort_rows"] == 1
    assert chart["data"]["bars"][0]["end"] == 0.0
    assert chart["data"]["bars"][-1]["end"] == 8.0 == chart["kpis"]["Predicted response"]
