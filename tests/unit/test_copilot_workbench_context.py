"""Workbench Copilot context must follow the current study and target selection."""
from __future__ import annotations

from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.studios import s13_copilot
from omniforge.api.studios.schemas import CopilotReq
from omniforge.copilot.agent import OmniForgeCopilotAgent
from omniforge.core.types import Principal


def test_workbench_context_invalidates_old_memory_and_tracks_target(monkeypatch: pytest.MonkeyPatch) -> None:
    state: dict = {"uap_df": pd.DataFrame({"x": [1, 2], "price": [3, 4]}),
                   "uap_targets": ["price"], "uap_dataset_name": "same-name"}
    wb = s13_copilot._wb()
    monkeypatch.setattr(wb, "_sid", lambda _: "test")
    monkeypatch.setattr(wb, "get_session_state", lambda _: state)
    monkeypatch.setattr(wb, "get_analysis_dataframe", lambda _, frame: frame)
    principal = Principal(subject="test", roles=["admin"], tenant_id="test")

    def status() -> dict:
        return s13_copilot.s13_chat(CopilotReq(message="Workspace status"), "test", principal)

    assert status()["execution_mode"] == "local_commands"
    original: OmniForgeCopilotAgent = state["uap_copilot"]
    assert original.memory.working_state["active_target"] == "price"
    original.memory.set_model("old", object())
    status()
    assert state["uap_copilot"] is original
    state["uap_df"].loc[0, "x"] = 99
    status()
    assert state["uap_copilot"] is not original
    assert not state["uap_copilot"].memory.working_state["models"]
    state["uap_targets"] = ["x", "price"]
    status()
    assert state["uap_copilot"].memory.working_state["active_target"] is None
    state["uap_active_model"] = object()
    state["uap_active_model_name"] = "Studio06 champion"
    state["uap_active_model_target"] = "price"
    assert "Studio06 champion" in status()["reply"]
    assert not state["uap_copilot"].memory.working_state["models"]
    state["uap_df"] = None
    status()
    assert not state["uap_copilot"].memory.working_state["datasets"]


def test_http_questions_and_negation_do_not_mutate_dataset() -> None:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        uploaded = client.post("/api/workbench/s01/upload", files={
            "file": ("sample.csv", "x,price\n1,3\n2,4\n3,5\n", "text/csv"),
        })
        assert uploaded.status_code == 200
        for prompt in ["What is AutoML?", "Do not clean my data", "Predict price", "Run AutoML target=missing"]:
            response = client.post("/api/workbench/s13/chat", json={"message": prompt})
            assert response.status_code == 200, response.text
            assert response.json()["tool_calls"] == []
            assert response.json()["provider_used"] == "local_deterministic_planner"
        state = client.get("/api/workbench/state").json()
        assert state["n_rows"] == 3
        assert state["active_model_name"] is None
