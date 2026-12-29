from __future__ import annotations

from fastapi.testclient import TestClient

from omniforge.api.auth import get_current_principal
from omniforge.api.main import create_app
from omniforge.core.types import Principal
from omniforge.mlops.registry import ModelRegistry


def test_monitoring_policy_route_permissions_and_tenant_scope(tmp_path, monkeypatch):
    from omniforge.api import workbench

    stores = {}

    def registry(principal):
        stores.setdefault(principal.tenant_id, ModelRegistry.for_tenant(principal.tenant_id, tmp_path))
        return stores[principal.tenant_id]

    monkeypatch.setattr(workbench, "get_tenant_registry", registry)
    app = create_app()
    app.dependency_overrides[get_current_principal] = lambda: Principal(subject="viewer", roles=["viewer"], tenant_id="one")
    with TestClient(app) as client:
        path = "/api/v1/registry/example/monitoring/require"
        assert client.post(path).status_code == 403
        app.dependency_overrides[get_current_principal] = lambda: Principal(subject="admin", roles=["admin"], tenant_id="one")
        assert client.post(path).status_code == 200
        assert client.post(path).status_code == 200
        assert stores.keys() == {"one"}
        app.dependency_overrides[get_current_principal] = lambda: Principal(subject="admin", roles=["admin"], tenant_id="two")
        assert client.post(path).status_code == 200
        assert stores["one"].db_path != stores["two"].db_path
        binding_path = "/api/v1/registry/example/v1/monitoring"
        assert client.post(binding_path, json={"evidence_path": "/tmp/arbitrary.db"}).status_code == 422
        app.dependency_overrides[get_current_principal] = lambda: Principal(subject="viewer", roles=["viewer"], tenant_id="two")
        assert client.post(binding_path, json={}).status_code == 403
