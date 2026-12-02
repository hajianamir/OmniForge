"""Explicit subgroup events and observed comparison cohorts in Studio 02."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.models.mining.miner import SubgroupDiscoveryMiner, subgroup_beam_search_report


def test_numerical_beam_finds_lower_tail_and_intervals_on_eligible_rows() -> None:
    numeric = np.arange(84, dtype=float)
    values = np.where(numeric < 20.0, 5.0, 1.0)
    values[-4:] = [np.inf, -np.inf, np.nan, np.nan]
    numeric[[5, 65]] = [np.nan, np.inf]
    frame = pd.DataFrame({"x": numeric, "outcome": values})
    report = subgroup_beam_search_report(frame, "outcome", beam_width=10)
    assert report["status"] == "available"
    assert report["eligible_target_rows"] == 80 and report["excluded_target_rows"] == 4
    top = report["subgroups"][0]
    assert top["conditions"][0].startswith("x <= ")
    assert top["subgroup_mean"] == pytest.approx(4.8)
    assert top["lift"] > 2.0
    for row in report["subgroups"]:
        assert row["support"] >= 10 and row["complement_size"] >= 10
        assert row["eligible_rows"] == row["support"] + row["complement_size"] == 78
        assert row["excluded_predictor_rows"] == 2
    assert any(" < x <= " in row["conditions"][0] for row in report["subgroups"])
    assert any(row["conditions"][0].startswith("x > ") for row in report["subgroups"])

    unavailable = subgroup_beam_search_report(frame.assign(outcome=[1.0] * 10 + [np.inf] * 74), "outcome")
    assert unavailable["status"] == "unavailable"
    assert unavailable["reason_code"] == "insufficient_target_rows"
    assert unavailable["eligible_target_rows"] == 10


def test_studio02_categorical_subgroups_require_an_explicit_event_without_stopping_other_analyses() -> None:
    rows = np.arange(60)
    study = pd.DataFrame({
        "x": rows, "noise": rows % 11, "target": np.where(rows < 15, "down", "up"),
    })
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        upload = client.post(
            "/api/workbench/s01/upload", files={"file": ("subgroup.csv", study.to_csv(index=False), "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        assert client.post("/api/workbench/targets", json={"targets": ["target"]}).status_code == 200

        mine = "/api/workbench/s02/mining"
        advanced = "/api/workbench/s02/advanced_mining?target_col=target"
        cfg = {"mode": "custom", "tasks": ["subgroups", "manifold"]}
        standard = client.post(mine, json=cfg)
        assert standard.status_code == 200, standard.text
        assert standard.json()["subgroups"]["reason_code"] == "positive_category_required"
        assert "scatter" in standard.json()["manifold"]

        diagnostic = client.post(advanced, json={})
        assert diagnostic.status_code == 200, diagnostic.text
        assert diagnostic.json()["analysis_scope"]["beam_search"]["reason_code"] == "positive_category_required"
        assert diagnostic.json()["beam_subgroups"] == []
        assert diagnostic.json()["cluster_stability_ari"]

        standard = client.post(mine, json={**cfg, "positive_category": "down"})
        assert standard.status_code == 200, standard.text
        discovery = standard.json()["subgroups"]
        assert discovery["status"] == "available"
        assert discovery["metric_label"] == "Rate(target=down)"
        assert discovery["global_baseline"] == 0.25
        assert discovery["test_method"] == "fisher_exact"
        assert discovery["subgroups"][0]["wracc"] == 0.1875
        assert discovery["subgroups"][0]["subgroup_value"] == 1.0

        diagnostic = client.post(advanced, json={"positive_category": "down"})
        assert diagnostic.status_code == 200, diagnostic.text
        beam = diagnostic.json()
        assert beam["analysis_scope"]["beam_search"]["eligible_target_rows"] == 60
        assert beam["analysis_scope"]["beam_search"]["positive_category"] == "down"
        assert beam["beam_subgroups"][0]["subgroup_mean"] == 1.0
        assert beam["beam_subgroups"][0]["lift"] == 4.0
        unknown = client.post(advanced, json={"positive_category": "absent"})
        assert unknown.status_code == 200, unknown.text
        assert unknown.json()["analysis_scope"]["beam_search"]["reason_code"] == "positive_category_unobserved"
        assert unknown.json()["cluster_stability_ari"]

    permuted = study.sample(frac=1.0, random_state=19)
    reference = SubgroupDiscoveryMiner().discover(study, "target", positive_category="down")
    reordered = SubgroupDiscoveryMiner().discover(permuted, "target", positive_category="down")
    assert reordered["subgroups"] == reference["subgroups"]
