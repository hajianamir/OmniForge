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
        response = client.post(f"/api/workbench/s08/{route}", json={},
                               headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 403, response.text
