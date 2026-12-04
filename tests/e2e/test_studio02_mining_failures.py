"""Independent Studio 02 calculations survive component-level failures."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api import workbench
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.studios import s02_mining
from omniforge.models.clustering.clusterer import ClusteringEngine


@pytest.fixture
def study_client():
    rng = np.random.default_rng(191)
    frame = pd.DataFrame(rng.normal(size=(70, 4)), columns=["x", "y", "z", "target"])
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        response = client.post(
            "/api/workbench/s01/upload",
            files={"file": ("mining.csv", frame.to_csv(index=False), "text/csv")},
        )
        assert response.status_code == 200, response.text
        assert client.post("/api/workbench/targets", json={"targets": ["target"]}).status_code == 200
        yield client


def _fail(*args, **kwargs):
    raise RuntimeError("private source data")


def _assert_response_cached(client, response, key):
    assert response.status_code == 200, response.text
    assert "private source data" not in response.text
    body = response.json()
    cached = client.get("/api/workbench/results").json()["results"][key]
    assert cached == {k: v for k, v in body.items() if k != "state"}
    return body


@pytest.mark.parametrize(
    ("owner", "method", "key"),
    [
        (workbench.AssociationRuleMiner, "mine", "association_rules"),
        (workbench.SubgroupDiscoveryMiner, "discover", "subgroups"),
        (workbench.ManifoldProjector, "project", "manifold"),
    ],
)
def test_standard_partial_results_persist(study_client, monkeypatch, owner, method, key):
    monkeypatch.setattr(owner, method, _fail)
    response = study_client.post("/api/workbench/s02/mining", json={"mode": "complete"})
    body = _assert_response_cached(study_client, response, "s02_mining")
    statuses = body["component_status"]
    assert statuses[key] == {"status": "failed", "message": body[key]["error"]}
    assert {name for name, row in statuses.items() if row["status"] == "completed"} == {
        "association_rules", "subgroups", "manifold",
    } - {key}
    if key != "manifold":
        assert "scatter" in body["manifold"]


@pytest.mark.parametrize(
    ("owner", "method", "key"),
    [
        (s02_mining, "subgroup_beam_search_report", "beam_subgroups"),
        (ClusteringEngine, "bootstrap_stability_ari", "cluster_stability_ari"),
        (ClusteringEngine, "hopkins_statistic", "hopkins_clustering_tendency"),
    ],
)
def test_advanced_partial_results_persist(study_client, monkeypatch, owner, method, key):
    monkeypatch.setattr(owner, method, _fail)
    response = study_client.post("/api/workbench/s02/advanced_mining?target_col=target")
    body = _assert_response_cached(study_client, response, "s02_advanced_mining")
    statuses = body["component_status"]
    assert statuses[key]["status"] == "failed"
    assert {name for name, row in statuses.items() if row["status"] == "completed"} == {
        "beam_subgroups", "cluster_stability_ari", "hopkins_clustering_tendency", "distance_correlation",
    } - {key}


def test_advanced_distance_correlation_preserves_successful_pairs(study_client, monkeypatch):
    original = s02_mining.distance_correlation

    def fail_one_predictor(x, y):
        if x.name == "x":
            _fail()
        return original(x, y)

    monkeypatch.setattr(s02_mining, "distance_correlation", fail_one_predictor)
    response = study_client.post("/api/workbench/s02/advanced_mining?target_col=target")
    body = _assert_response_cached(study_client, response, "s02_advanced_mining")
    assert body["component_status"]["distance_correlation"]["status"] == "partial"
    assert body["distance_correlation"]["x"]["error"]
    assert body["distance_correlation"]["y"]["n"] == 70
    scope = body["analysis_scope"]["distance_correlation"]
    assert scope["attempted_predictors"] == 3
    assert scope["evaluated_predictors"] == 2
    assert scope["predictor_status"]["x"]["status"] == "failed"
