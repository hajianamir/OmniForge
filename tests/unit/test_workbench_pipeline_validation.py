"""Invalid DAG requests must fail before execution or result publication."""

from __future__ import annotations

from uuid import uuid4

import pandas as pd
from fastapi.testclient import TestClient

from omniforge.api import workbench
from omniforge.api.auth import jwt_manager
from omniforge.api.main import create_app
from omniforge.core.types import Principal


def test_pipeline_rejects_unexecutable_requests_before_recording_results() -> None:
    principal = Principal(subject="scientist", roles=["data_scientist"], tenant_id=uuid4().hex)
    headers = {"Authorization": f"Bearer {jwt_manager.create_token(principal)}"}
    state = workbench.get_session_state(workbench._sid("default", principal))
    state["uap_df"] = pd.DataFrame({"x": range(20)})
    with TestClient(create_app()) as client:
        for payload in (
            {"stages": []},
            {"stages": ["forecasting"]},
            {"stages": ["automl"]},
            {"stages": ["automl"], "target": "absent"},
        ):
            response = client.post("/api/workbench/s10/run", json=payload, headers=headers)
            assert response.status_code == 422, response.text
            assert state.get("uap_dag_result") is None
        response = client.post("/api/workbench/s10/run", json={"stages": ["quality", "eda"]}, headers=headers)
        assert response.status_code == 200, response.text
        assert list(response.json()["execution"]["step_outputs"]) == ["step_1_quality", "step_2_eda"]
