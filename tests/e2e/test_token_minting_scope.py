from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import jwt_manager
from omniforge.api.main import create_app
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal


@pytest.mark.parametrize("credential_location", ["header", "body"])
@pytest.mark.parametrize("role,foreign", [("platform_admin", False), ("viewer", True), ("platform_admin", True)])
def test_api_key_cannot_expand_scope(monkeypatch, credential_location, role, foreign):
    monkeypatch.setenv("OMNIFORGE_SECURITY__API_KEY", "test-scoped-mint-key")
    get_settings.cache_clear()
    try:
        tenant = get_settings().default_tenant_id
        payload = {"username": "recipient", "role": role, "tenant_id": tenant + "-foreign" if foreign else tenant}
        headers = {}
        if credential_location == "header":
            headers["X-API-Key"] = "test-scoped-mint-key"
        else:
            payload["api_key"] = "test-scoped-mint-key"
        with TestClient(create_app()) as client:
            assert client.post("/api/v1/auth/token", json=payload, headers=headers).status_code == 403
    finally:
        get_settings.cache_clear()


def test_scoped_key_and_platform_admin_positive_controls(monkeypatch):
    monkeypatch.setenv("OMNIFORGE_SECURITY__API_KEY", "test-scoped-mint-key")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as client:
            response = client.post("/api/v1/auth/token", headers={"X-API-Key": "test-scoped-mint-key"},
                                   json={"username": "recipient", "role": "admin",
                                         "tenant_id": get_settings().default_tenant_id})
            assert response.status_code == 200
            caller = Principal(subject="operator", roles=["platform_admin"], tenant_id="control")
            token = jwt_manager.create_token(caller)
            response = client.post("/api/v1/auth/token", headers={"Authorization": f"Bearer {token}"},
                                   json={"username": "recipient", "role": "platform_admin", "tenant_id": "foreign"})
            assert response.status_code == 200
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("route", ["/api/v1/copilot/chat", "/api/workbench/s13/chat"])
@pytest.mark.parametrize("role,expected", [("viewer", 403), ("admin", 200), ("platform_admin", 200)])
def test_http_copilot_scope_is_derived_per_request(monkeypatch, route, role, expected):
    from omniforge.copilot.agent import CopilotResponse, OmniForgeCopilotAgent

    def plan(self, message, *, registry):
        registry.invoke("generate_demo_data", {"dataset_name": "audit-scope"})
        return CopilotResponse(reply="generated", provider_used="local")
    monkeypatch.setattr(OmniForgeCopilotAgent, "_chat_local_planner", plan)
    token = jwt_manager.create_token(Principal(subject="same-user", roles=[role], tenant_id="audit-scope"))
    with TestClient(create_app()) as client:
        response = client.post(route, json={"message": "generate demo data"},
                               headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == expected, response.text
