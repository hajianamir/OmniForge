"""Screening previews bind scored row identities to the active study."""

from __future__ import annotations

import io
import uuid
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app

PREFIX = "/api/workbench"


def _upload(client: TestClient, frame: pd.DataFrame) -> dict[str, str]:
    headers = {"X-Session-ID": f"screening-{uuid.uuid4().hex}"}
    response = client.post(
        f"{PREFIX}/s01/upload",
        headers=headers,
        files={"file": ("screening.csv", frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert response.status_code == 200, response.text
    return headers


def _post(client: TestClient, headers: dict[str, str], path: str, data: dict[str, Any]) -> dict[str, Any]:
    response = client.post(f"{PREFIX}{path}", headers=headers, json=data)
    assert response.status_code == 200, response.text
    return response.json()


def _export(client: TestClient, headers: dict[str, str]) -> pd.DataFrame:
    response = client.get(f"{PREFIX}/s01/export-clean/csv", headers=headers)
    assert response.status_code == 200, response.text
    return pd.read_csv(io.BytesIO(response.content))


def _chronological_frame() -> pd.DataFrame:
    n = 35
    return pd.DataFrame({
        "Event Time": pd.date_range("2024-01-01", periods=n),
        "Raw Signal": np.arange(n),
        "target": np.arange(n),
    })


def _gap_rows(client: TestClient, headers: dict[str, str], frame: pd.DataFrame) -> list[int]:
    lock = _post(client, headers, "/split-lock", {
        "strategy": "time_series", "target_col": "target", "time_col": "Event Time", "test_size": 0.2, "gap": 3,
    })["split_lock"]
    assigned = {*lock["train_indices"], *lock["test_indices"]}
    return [i for i in range(len(frame)) if i not in assigned]


def test_clustering_keeps_unscored_gap_distinct_and_binds_commits() -> None:
    frame = _chronological_frame()
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        headers = _upload(client, frame)
        gap = _gap_rows(client, headers, frame)
        assert len(gap) == 3
        config = {"algorithm": "kmeans", "n_clusters": 2, "run_auto_k": False}
        original = _post(client, headers, "/s02/clustering", config)
        preview = _post(client, headers, "/s02/clustering", config)
        assert preview["preview_id"] != original["preview_id"]
        assert preview["unscored_rows"] == len(gap)
        assert preview["scored_rows"] == preview["scored_train_rows"] + preview["scored_test_rows"] == len(frame) - len(gap)
        assert preview["noise_count"] == 0
        assert all(not choice["is_noise"] for choice in preview["cluster_choices"])
        assert sum(choice["count"] for choice in preview["cluster_choices"]) == preview["scored_rows"]

        commit = f"{PREFIX}/s02/clustering/commit"
        stale = client.post(commit, headers=headers, json={"mode": "attach", "preview_id": original["preview_id"]})
        assert stale.status_code == 409
        noise = client.post(commit, headers=headers, json={
            "mode": "remove_clusters", "remove_cluster_ids": [-1], "preview_id": preview["preview_id"],
        })
        assert noise.status_code == 400
        assert len(_export(client, headers)) == len(frame)

        result = _post(client, headers, "/s02/clustering/commit", {"mode": "attach", "preview_id": preview["preview_id"]})
        assert result["rows_after"] == len(frame)
        exported = _export(client, headers)
        assert exported.loc[gap, "cluster_id"].isna().all()
        assert exported.drop(index=gap)["cluster_id"].isin([0, 1]).all()
        replay = client.post(commit, headers=headers, json={"mode": "attach", "preview_id": preview["preview_id"]})
        assert replay.status_code == 409


def test_dbscan_removes_only_noise_and_preserves_chronological_gap() -> None:
    frame = _chronological_frame()
    frame["Raw Signal"] = np.r_[np.repeat(0.0, 12), np.repeat(3.0, 12), 100.0, np.repeat(3.0, 10)]
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        headers = _upload(client, frame)
        gap = _gap_rows(client, headers, frame)
        preview = _post(client, headers, "/s02/clustering", {"algorithm": "dbscan", "run_auto_k": False})
        noise = [choice for choice in preview["cluster_choices"] if choice["is_noise"]]
        assert preview["noise_count"] == preview["scored_noise_rows"] == len(noise) == noise[0]["count"] == 1
        assert preview["unscored_rows"] == len(gap)
        result = _post(client, headers, "/s02/clustering/commit", {
            "mode": "remove_clusters", "remove_cluster_ids": [-1], "preview_id": preview["preview_id"],
        })
        assert result["rows_removed"] == 1
        targets = set(_export(client, headers)["target"])
        assert set(gap) <= targets
        assert set(frame["target"]) - targets == {24}


def test_anomaly_keeps_forensic_rows_out_of_active_removal_counts() -> None:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        frame = pd.DataFrame({
            "x": np.r_[np.linspace(0, 1, 29), 1000.0],
            "excluded_note": ["context"] * 30,
            "target": np.arange(30),
        })
        headers = _upload(client, frame)
        _post(client, headers, "/exclusions", {"excluded_columns": ["excluded_note"]})
        clean = _post(client, headers, "/s01/clean", {
            "mode": "custom", "outlier_method": "iqr", "handle_outliers": "remove", "drop_duplicates": False,
        })
        assert clean["state"]["n_rows"] == 29

        preview = _post(client, headers, "/s02/anomaly", {"method": "zscore", "contamination": 0.05})
        assert preview["raw_rows"] == preview["scored_raw_rows"] == len(frame)
        assert preview["active_rows"] == preview["scored_active_rows"] == 29
        assert preview["removed_raw_anomalies"] == 1
        assert preview["n_anomalies"] == preview["active_eligible_anomalies"] + 1
        outlier = next(row for row in preview["top_anomalies"] if row["x"] == 1000.0)
        assert outlier["active_removal_eligible"] is False
        assert "excluded_note" not in outlier

        payload = {"mode": "remove_anomalies", "preview_id": preview["preview_id"]}
        result = _post(client, headers, "/s02/anomaly/commit", payload)
        assert result["rows_removed"] == preview["active_eligible_anomalies"]
        assert result["rows_after"] == 29 - preview["active_eligible_anomalies"]
        replay = client.post(f"{PREFIX}/s02/anomaly/commit", headers=headers, json=payload)
        assert replay.status_code == 409


def test_anomaly_keeps_gap_rows_unscored_and_accepts_cleaned_predictor_name() -> None:
    frame = _chronological_frame()
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        headers = _upload(client, frame)
        gap = _gap_rows(client, headers, frame)
        _post(client, headers, "/s01/clean", {"mode": "custom", "standardize_column_names": True})
        second_clean = _post(client, headers, "/s01/clean", {"mode": "custom"})
        assert second_clean["cleaning_report"]["renamed_columns"] == {}
        preview = _post(client, headers, "/s02/anomaly", {"method": "mad", "features": ["raw_signal"]})
        assert preview["features_used"] == ["raw_signal"]
        assert preview["unscored_active_rows"] == len(gap)
        assert preview["scored_active_rows"] == preview["scored_raw_rows"] == len(frame) - len(gap)
        _post(client, headers, "/s02/anomaly/commit", {"mode": "attach", "preview_id": preview["preview_id"]})
        exported = _export(client, headers)
        assert exported.loc[gap, ["is_anomaly", "anomaly_score"]].isna().all().all()
        assert exported.drop(index=gap)[["is_anomaly", "anomaly_score"]].notna().all().all()


def test_screening_cannot_apply_from_a_disabled_split() -> None:
    frame = _chronological_frame()
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        headers = _upload(client, frame)
        _gap_rows(client, headers, frame)
        clustering = _post(client, headers, "/s02/clustering", {"algorithm": "kmeans", "n_clusters": 2})
        anomaly = _post(client, headers, "/s02/anomaly", {"method": "mad"})
        assert client.delete(f"{PREFIX}/split-lock", headers=headers).status_code == 200
        for route, preview in (("clustering", clustering), ("anomaly", anomaly)):
            stale = client.post(
                f"{PREFIX}/s02/{route}/commit", headers=headers, json={"mode": "attach", "preview_id": preview["preview_id"]},
            )
            assert stale.status_code == 409
        assert list(_export(client, headers)) == list(frame)
