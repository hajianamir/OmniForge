"""Catalog sample KPI coverage through the authenticated API."""

from __future__ import annotations

import math

from fastapi.testclient import TestClient

from omniforge.api.auth import jwt_manager
from omniforge.api.main import create_app
from omniforge.core.types import Principal


def test_all_catalog_samples_report_kpi_availability() -> None:
    with TestClient(create_app()) as client:
        token = client.post(
            "/api/v1/auth/token",
            json={"username": "sample-auditor", "role": "admin", "tenant_id": "sample-audit"},
            headers={"Authorization": "Bearer " + jwt_manager.create_token(
                Principal(subject="test-bootstrap", roles=["platform_admin"], tenant_id="ops"))},
        )
        assert token.status_code == 200
        headers = {"Authorization": f"Bearer {token.json()['access_token']}"}
        catalog = client.get("/api/v1/domains", headers=headers)
        assert catalog.status_code == 200
        domains = catalog.json()["domains"]
        assert len(domains) == 18

        unavailable = {
            "finance": {
                "expected_loss_ratio": ["default_probability_predictions"],
                "expected_loss_total": ["default_probability_predictions"],
            },
            "healthcare": {"high_risk_cohort_pct": ["patient_risk_predictions"]},
        }
        for domain in domains:
            name = domain["name"]
            response = client.get(f"/api/v1/domains/{name}/sample", headers=headers)
            assert response.status_code == 200, (name, response.text)
            sample = response.json()
            assert sample["n_rows"] == 50
            statuses = sample["kpi_availability"]
            assert set(statuses) == set(domain["kpis"]), name
            for kpi, result in statuses.items():
                missing = unavailable.get(name, {}).get(kpi)
                if missing is not None:
                    assert result == {"status": "unavailable", "reason": "missing_inputs", "missing_inputs": missing}
                    assert kpi not in sample["kpis"]
                    assert domain["sample_kpi_inputs"][kpi]["predictions"] == missing[0]
                else:
                    value = sample["kpis"][kpi]
                    assert math.isfinite(value)
                    assert result == {"status": "available", "value": value}
