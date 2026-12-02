"""Public-route regression tests for Studio 09 graph and survival inputs."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app


@pytest.fixture()
def client() -> Iterator[TestClient]:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as session:
        yield session


def _upload(client: TestClient, frame: pd.DataFrame) -> None:
    response = client.post(
        "/api/workbench/s01/upload",
        files={"file": ("study.csv", frame.to_csv(index=False), "text/csv")},
    )
    assert response.status_code == 200, response.text


def _exclude(client: TestClient, columns: list[str]) -> None:
    response = client.post("/api/workbench/exclusions", json={"excluded_columns": columns})
    assert response.status_code == 200, response.text


def test_graph_enforces_scope_for_explicit_columns_and_auto_detection(client: TestClient) -> None:
    frame = pd.DataFrame(
        {
            "outside_study": ["hidden_a", "hidden_b", "hidden_c", "hidden_d"],
            "source": ["a", "a", "b", "c"],
            "destination": ["b", "c", "d", "d"],
        },
    )
    _upload(client, frame)
    _exclude(client, ["outside_study"])
    options = {"run_supervised": False, "run_neural_gae": False}

    rejected = client.post(
        "/api/workbench/s09/graph",
        json={**options, "source_col": "outside_study", "target_col": "destination"},
    )
    assert rejected.status_code == 400, rejected.text
    assert "active study" in rejected.json()["detail"]

    accepted = client.post("/api/workbench/s09/graph", json=options)
    assert accepted.status_code == 200, accepted.text
    payload = accepted.json()
    assert payload["graph"]["strategy"] == "low_cardinality_columns"
    assert payload["graph"]["source_col"] == "source"
    assert payload["graph"]["target_col"] == "destination"
    assert {node["id"] for node in payload["visualization"]["nodes"]} == {"a", "b", "c", "d"}


def test_graph_correlation_fallback_uses_only_defined_pairs(client: TestClient) -> None:
    values = np.arange(1.0, 23.0)
    gaps = np.full(len(values), np.nan)
    frame = pd.DataFrame(
        {
            "a": np.r_[values, gaps],
            "b": np.r_[3 * values, gaps],
            "disjoint": np.r_[gaps, values],
        },
    )
    options = {"run_supervised": False, "run_neural_gae": False}

    _upload(client, frame)
    accepted = client.post("/api/workbench/s09/graph", json=options)
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["graph"]["edges"] == [{"source": "a", "target": "b", "abs_corr": 1.0}]

    _exclude(client, ["b"])
    rejected = client.post("/api/workbench/s09/graph", json=options)
    assert rejected.status_code == 400, rejected.text
    assert "jointly observed" in rejected.json()["detail"]


def test_survival_defaults_and_cox_use_active_study_columns(client: TestClient) -> None:
    rng = np.random.default_rng(1234)
    _upload(
        client,
        pd.DataFrame(
            {
                "excluded_covariate": rng.normal(size=20),
                "follow_up": np.arange(1, 21),
                "failure": np.tile([0, 1], 10),
                "duration": rng.normal(size=20),
            },
        ),
    )
    _exclude(client, ["excluded_covariate"])

    rejected = client.post(
        "/api/workbench/s09/survival",
        json={"duration_col": "excluded_covariate", "event_col": "failure"},
    )
    assert rejected.status_code == 400, rejected.text
    assert "active study" in rejected.json()["detail"]

    accepted = client.post("/api/workbench/s09/survival", json={})
    assert accepted.status_code == 200, accepted.text
    payload = accepted.json()
    assert (payload["duration_col"], payload["event_col"]) == ("follow_up", "failure")
    assert payload["cox"]["feature_cols"] == ["duration"]


def test_survival_validates_event_codes_and_accounts_for_censoring(client: TestClient) -> None:
    frame = pd.DataFrame(
        {"follow_up": np.arange(1, 15, dtype=float), "failure": np.zeros(14), "predictor": np.arange(14)},
    )
    request = {"duration_col": "follow_up", "event_col": "failure"}

    frame.loc[0, "failure"] = 2
    frame.loc[0, "follow_up"] = np.nan
    _upload(client, frame)
    rejected = client.post("/api/workbench/s09/survival", json=request)
    assert rejected.status_code == 400, rejected.text
    assert "0" in rejected.json()["detail"] and "1" in rejected.json()["detail"]

    frame.loc[0, "failure"] = 0
    frame.loc[1, "failure"] = np.nan
    frame.loc[2, "follow_up"] = 0
    _upload(client, frame)
    accepted = client.post("/api/workbench/s09/survival", json=request)
    assert accepted.status_code == 200, accepted.text
    payload = accepted.json()
    assert (payload["n_input_rows"], payload["n_samples"], payload["n_dropped_rows"]) == (14, 11, 3)
    assert (payload["n_events"], payload["n_censored"]) == (0, 11)
    assert payload["median_survival"] is None
    assert payload["cox"] is None
    assert "observed events" in payload["note"]
    assert all(row["survival_prob"] == 1 for row in payload["km_curve"])


def test_specialist_scope_excludes_cleaning_flags_after_workspace_restore(client: TestClient) -> None:
    rng = np.random.default_rng(733)
    signal = rng.normal(size=24)
    signal[::6] = np.nan
    _upload(
        client,
        pd.DataFrame({"follow_up": np.arange(1, 25), "failure": np.tile([0, 1], 12), "signal": signal}),
    )
    cleaned = client.post(
        "/api/workbench/s01/clean",
        json={"mode": "custom", "add_missing_indicators": True, "drop_duplicates": False, "handle_outliers": "flag"},
    )
    assert cleaned.status_code == 200, cleaned.text
    flags = cleaned.json()["state"]["audit_only_columns"]
    assert flags

    saved = client.post("/api/workbench/workspace/save", data={"project_name": "specialist-study"})
    assert saved.status_code == 200, saved.text
    headers = {"X-Session-ID": uuid4().hex}
    restored = client.post(
        "/api/workbench/workspace/load",
        headers=headers,
        files={"file": ("specialist.omniforge", saved.content, "application/octet-stream")},
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()["state"]["audit_only_columns"] == flags

    graph = client.post(
        "/api/workbench/s09/graph",
        headers=headers,
        json={"source_col": flags[0], "target_col": "failure", "run_supervised": False, "run_neural_gae": False},
    )
    assert graph.status_code == 400, graph.text
    survival = client.post(
        "/api/workbench/s09/survival",
        headers=headers,
        json={"duration_col": "follow_up", "event_col": "failure"},
    )
    assert survival.status_code == 200, survival.text
    assert survival.json()["cox"]["feature_cols"] == ["signal"]


def test_graph_reports_chronological_split_and_candidate_scope(client: TestClient) -> None:
    _upload(client, pd.DataFrame({
        "source": list("abcdefgabcc"),
        "destination": list("bcdefgaegfa"),
        "clock": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 5],
    }))
    request = {"source_col": "source", "target_col": "destination", "link_time_col": "clock", "run_neural_gae": False}
    response = client.post("/api/workbench/s09/graph", json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["topological_candidate_scope"]["total_non_edges"] == 10
    supervised = result["supervised_link_prediction"]
    assert supervised["available"], supervised
    scope = supervised["evaluation_scope"]
    assert scope["split"] == "chronological_first_observed_edge"
    assert scope["holdout_start"] == "5"
    assert (scope["positive_train"], scope["positive_holdout"]) == (8, 3)
    assert supervised["candidate_scope"]["candidates_scored"] < 10
    assert "score" in supervised["top_predictions"][0]
    assert "probability" not in supervised["top_predictions"][0]
    assert client.post("/api/workbench/s09/graph", json={**request, "link_method": "unknown"}).status_code == 400


def test_nlp_evidence_preserves_empty_scores_and_recommender_scope(client: TestClient) -> None:
    _upload(client, pd.DataFrame({
        "hidden": np.arange(504),
        "text": ["zzzzz"] * 502 + ["", None],
    }))
    _exclude(client, ["hidden"])
    result = client.post("/api/workbench/s09/nlp", json={
        "task": "zero_shot", "text_col": "text", "candidate_labels": ["finance", "weather"],
    }).json()
    assert result["input_scope"] == {
        "source": "active_dataset", "observed_documents": 502, "document_limit": 500,
        "excluded_by_limit": 2, "qa_context_source": "active_dataset",
    }
    assert result["task_evidence"]["zero_shot"] == {
        "status": "unavailable", "reason": "No supported result was produced.",
        "executed_backends": ["native_semantic_tfidf"], "pretrained_weights_loaded": False, "score_basis": None,
    }
    assert result["zero_shot"][0]["scores"] == {}
    assert result["zero_shot"][0]["confidence"] is None

    guidance = client.post("/api/workbench/s09/recommend", json={}).json()
    assert guidance["n_features"] == 1
    assert guidance["evidence"]["source"] == "active_analysis_frame"
    assert all(item.get("item") != "hidden" for item in guidance["recommendations"])


def test_dataset_nlp_cache_is_invalidated_when_text_leaves_study(client: TestClient) -> None:
    _upload(client, pd.DataFrame({"text": ["annual revenue", "today's weather"], "value": [20, 30]}))
    route = "/api/workbench/s09/nlp"
    response = client.post(route, json={"task": "zero_shot", "text_col": "text"})
    assert response.status_code == 200, response.text
    assert "s09_nlp" in client.get("/api/workbench/state").json()["cached_result_keys"]

    _exclude(client, ["text"])
    assert "s09_nlp" not in client.get("/api/workbench/state").json()["cached_result_keys"]
    assert client.post(route, json={"task": "zero_shot", "text_col": "text"}).status_code == 400

    response = client.post(route, json={"task": "zero_shot", "custom_texts": ["annual revenue"]})
    assert response.status_code == 200, response.text
    _exclude(client, [])
    assert "s09_nlp" in client.get("/api/workbench/state").json()["cached_result_keys"]
