from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import jwt_manager
from omniforge.api.main import create_app
from omniforge.core.types import Principal


@pytest.mark.parametrize("route", ["forecast", "causal", "optimize", "simulate"])
def test_studio08_rejects_viewer_before_validation_or_execution(route):
    token = jwt_manager.create_token(Principal(subject="viewer", roles=["viewer"], tenant_id="permission-audit"))
    with TestClient(create_app()) as client:
        response = client.post(f"/api/workbench/s08/{route}", json={}, headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 403, response.text


def test_viewer_cannot_execute_workbench_analysis_and_analyst_can_validate_forecast():
    def headers(role):
        token = jwt_manager.create_token(Principal(subject="same", roles=[role], tenant_id="permission-audit"))
        return {"Authorization": f"Bearer {token}"}

    with TestClient(create_app()) as client:
        viewer = headers("viewer")
        for route in (
            "s01/advanced_audit",
            "s01/quality",
            "s01/profile",
            "s02/advanced_mining",
            "s02/anomaly",
            "s02/clustering",
            "s02/mining",
            "s04/eda",
            "s04/hypothesis",
            "s07/explain",
            "charts/generate",
            "s09/graph",
            "s09/nlp",
            "s09/vision",
            "s09/recommend",
            "s09/survival",
        ):
            response = client.post(f"/api/workbench/{route}", json={}, headers=viewer)
            assert response.status_code == 403, (route, response.text)
        analyst = headers("analyst")
        for route in ("forecast", "simulate", "optimize", "causal"):
            assert client.post(f"/api/workbench/s08/{route}", json={}, headers=analyst).status_code == 422
        assert client.post("/api/workbench/s06/automl", json={}, headers=analyst).status_code == 403


@pytest.mark.parametrize("path", ["/api/v1/copilot/chat", "/api/workbench/s13/chat"])
def test_copilot_scope_changes_reset_memory_and_bind_tenant(monkeypatch, path):
    from omniforge.api import main
    from omniforge.core.logging import get_tenant_context

    def headers(role, tenant="scope-test"):
        principal = Principal(subject="same", roles=[role], tenant_id=tenant)
        return {"Authorization": f"Bearer {jwt_manager.create_token(principal)}", "X-Session-ID": "role-change"}

    observed = []

    def observe(event, **fields):
        if event == "omniforge_api_error":
            observed.append(get_tenant_context())

    monkeypatch.setattr(main.logger, "warning", observe)
    with TestClient(create_app()) as client:
        assert client.post(path, json={"message": "help"}, headers=headers("viewer")).status_code == 403
        if path.endswith("/s13/chat"):
            for role in ["data_scientist", "analyst"]:
                response = client.post(path, json={"message": "help"}, headers=headers(role))
                assert response.status_code == 200, response.text
                assert len(response.json()["history"]) == 2
        else:
            for tenant in ["tenant-one", "tenant-two"]:
                response = client.post(
                    path, json={"message": "help", "provider": "not-configured"}, headers=headers("analyst", tenant)
                )
                assert response.status_code == 400, response.text
            assert observed[-2:] == ["tenant-one", "tenant-two"]
