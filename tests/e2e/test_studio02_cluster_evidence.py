"""Regressions for the clustering fit cohort, ranking, and mixed feature geometry."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.evaluation.metrics import MetricsEvaluator
from omniforge.models.clustering.clusterer import ClusteringEngine


def test_density_noise_is_excluded_from_fit_validity() -> None:
    X = np.array([[0], [0.25], [0.5], [8], [8.2], [8.4], [100.0]])
    labels = np.array([0, 0, 0, 1, 1, 1, -1])
    metrics = MetricsEvaluator.clustering_metrics(X, labels)
    assert metrics == {
        "silhouette": round(silhouette_score(X[:-1], labels[:-1]), 6),
        "calinski_harabasz": round(calinski_harabasz_score(X[:-1], labels[:-1]), 6),
        "davies_bouldin": round(davies_bouldin_score(X[:-1], labels[:-1]), 6),
    }
    single_cluster_with_noise = np.array([0, 0, 0, 0, 0, -1, -1])
    assert all(value is None for value in MetricsEvaluator.clustering_metrics(X, single_cluster_with_noise).values())
    assert all(value is None for value in MetricsEvaluator.clustering_metrics(X, np.full(len(X), -1)).values())
    assert all(value is None for value in MetricsEvaluator.clustering_metrics(X, np.arange(len(X))).values())
    repeated_labels = np.array([0, 0, 1, 1])
    assert MetricsEvaluator.clustering_metrics(np.array([[0], [0], [1], [1]]), repeated_labels) == {
        "silhouette": 1.0, "davies_bouldin": 0.0, "calinski_harabasz": None,
    }
    overlapping = MetricsEvaluator.clustering_metrics(np.array([[0], [1], [0], [1]]), repeated_labels)
    assert overlapping["davies_bouldin"] is None
    assert overlapping["calinski_harabasz"] == 0.0


def test_mixed_feature_distances_use_one_weight_per_variable(tmp_path) -> None:
    frame = pd.DataFrame({"x": [0., 0., 0., 0., 0., 1., 0.], "level": ["common"] * 4 + ["rare", "common", None]})
    engine = ClusteringEngine(algorithm="kmeans", n_clusters=2, scaler="none", feature_weights={"level": 4.0}, track_carbon=False)
    result = engine.fit_predict_with_profile(frame)
    matrix = engine._X_scaled_

    def squared(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum((a - b) ** 2))

    assert squared(matrix[0], matrix[4]) == pytest.approx(4.0)
    assert squared(matrix[0], matrix[5]) == pytest.approx(1.0)
    assert squared(matrix[0], matrix[6]) == pytest.approx(4.0)
    novel = frame.iloc[[0]].assign(level="unseen")
    mapped = engine._prepare_matrix(novel, fit_scaler=False)
    assert squared(matrix[0], mapped[0]) == pytest.approx(4.0)
    assert squared(matrix[6], mapped[0]) == pytest.approx(4.0)
    assert result.geometry["feature_weights"] == {"x": 1.0, "level": 4.0}
    assert result.geometry["categorical_features"] == ["level"]
    engine.fit(frame)
    np.testing.assert_allclose(engine._X_scaled_, matrix)
    artifact = engine.save(tmp_path / "weighted.joblib")
    reopened = ClusteringEngine.load(artifact)
    np.testing.assert_array_equal(reopened.predict(novel), engine.predict(novel))


def test_workbench_ranks_only_evaluable_candidates_and_discloses_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ClusteringEngine, "_estimate_dbscan_eps", lambda *_: 0.05)
    frame = pd.DataFrame({"sensor": [0, 0.001, 0.002, 0.003, 0.004, 10.0, 30.0, 50.0], "target": np.arange(8)})
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        upload = client.post(
            "/api/workbench/s01/upload", files={"file": ("clusters.csv", frame.to_csv(index=False), "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        cfg = {"features": ["sensor"], "scaler": "standard", "n_clusters": 2, "k_max": 2}
        response = client.post("/api/workbench/s02/clustering", json={
            **cfg, "mode": "complete", "algorithms": ["dbscan", "unknown_algorithm", "kmeans"],
            "feature_weights": {"sensor": 2.0},
        })
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["algorithm"] == "kmeans"
        assert payload["ranking"]["cohort"] == "full_fit_rows"
        assert payload["ranking"]["noise_policy"] == "exclude_label_minus_one"
        assert payload["geometry"]["feature_weights"] == {"sensor": 2.0}
        comparison = {row["algorithm"]: row for row in payload["algorithm_benchmark"]}
        assert comparison["kmeans"]["rank"] == 1
        density = comparison["dbscan"]
        assert density["fit_rows"] == 8
        assert density["assigned_rows"] == 5
        assert density["assigned_coverage"] == 5 / 8
        assert density["clusters_found"] == 1
        assert density["rank_eligible"] is False
        assert density["rank"] is density["silhouette"] is density["calinski_harabasz"] is density["davies_bouldin"] is None
        assert comparison["unknown_algorithm"]["rank"] is None
        assert comparison["unknown_algorithm"]["error"]

        degenerate = client.post("/api/workbench/s02/clustering", json={**cfg, "algorithm": "dbscan"})
        assert degenerate.status_code == 200, degenerate.text
        result = degenerate.json()
        assert result["ranking"]["status"] == "unranked_preview"
        assert result["algorithm_benchmark"][0]["rank"] is None
        assert result["metrics"]["silhouette"] is None
        assert result["scored_noise_rows"] == 3

        off_scope = client.post("/api/workbench/s02/clustering", json={**cfg, "feature_weights": {"target": 2.0}})
        assert off_scope.status_code == 422, off_scope.text


def test_degenerate_auto_k_has_no_ranked_candidate() -> None:
    constant = pd.DataFrame({"x": np.ones(8)})
    evidence = ClusteringEngine.auto_select_k(constant, k_min=2, k_max=3)
    assert evidence["best_k"] is None
    assert evidence["best_silhouette"] is None
    assert all(row["silhouette"] is None for row in evidence["curve"])
