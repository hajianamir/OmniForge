"""Workbench regression fixtures for audit-reported split failure paths."""

from __future__ import annotations

from collections.abc import Iterator
from io import StringIO
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.automl.backends import AutoMLBackendHub

PREFIX = "/api/workbench"
CLEAN = {"handle_outliers": "none", "outlier_method": "none", "drop_duplicates": False, "infer_types": False}


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(
        create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}, raise_server_exceptions=False,
    ) as session:
        yield session


def _upload(client: TestClient, frame: pd.DataFrame) -> None:
    result = client.post(PREFIX + "/s01/upload", files={"file": ("verify.csv", frame.to_csv(index=False), "text/csv")})
    assert result.status_code == 200, result.text


@pytest.mark.parametrize("route,payload", [
    ("/s14/quick-train", {"target": "target", "method": "ridge"}),
    ("/s10/run", {"stages": ["automl"], "target": "target"}),
])
def test_global_cleaning_is_rejected_before_implicit_training(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, route: str, payload: dict[str, Any],
) -> None:
    t = np.arange(60)
    signal = t.astype(float)
    signal[::13] = np.nan
    _upload(client, pd.DataFrame({"x": signal, "target": t**2.1}))
    response = client.post(PREFIX + "/s01/clean", json={**CLEAN, "impute_numeric": "median"})
    assert response.json()["cleaning_report"]["cleaning_fit_scope"] == "full_active_frame"

    fit_attempts: list[bool] = []

    def no_fit(*args: Any, **kwargs: Any) -> None:
        fit_attempts.append(True)
        raise RuntimeError("Unexpected model fit in the audit fixture")

    monkeypatch.setattr(Ridge, "fit", no_fit)
    monkeypatch.setattr(AutoMLBackendHub, "run", no_fit)
    rejected = client.post(PREFIX + route, json=payload)
    assert not fit_attempts, "An incompatible study reached a model fit"
    assert rejected.status_code == 400 and "cleaning fit" in rejected.text


def test_row_local_constant_cleaning_respects_implicit_training(client: TestClient) -> None:
    t = np.arange(60)
    signal = t.astype(float)
    signal[::13] = np.nan
    _upload(client, pd.DataFrame({"x": signal, "target": t**2.1}))
    response = client.post(PREFIX + "/s01/clean", json={**CLEAN, "impute_numeric": "constant"})
    assert response.json()["cleaning_report"]["cleaning_fit_scope"] == "row_local"
    trained = client.post(PREFIX + "/s14/quick-train", json={"target": "target", "method": "ridge"})
    assert trained.status_code == 200, trained.text
    assert trained.json()["evaluation"]["source"] == "random_split"


def test_row_order_lock_uses_only_prior_observations(client: TestClient) -> None:
    t = np.arange(40)
    signal = t.astype(float) + 100
    signal[[4, 34]] = np.nan
    _upload(client, pd.DataFrame({"signal": signal, "target": t**2}))
    assert client.post(PREFIX + "/split-lock", json={"strategy": "time_series", "target_col": "target"}).status_code == 200
    cleaned = client.post(PREFIX + "/s01/clean", json={**CLEAN, "impute_numeric": "bfill"})
    assert cleaned.status_code == 200, cleaned.text
    report = cleaned.json()["cleaning_report"]
    assert report["effective_numeric_imputation"] == "causal_ffill" and report["split_lock_leakage_safe"]
    exported = client.get(PREFIX + "/s01/export-clean/csv")
    assert exported.status_code == 200, exported.text
    result = pd.read_csv(StringIO(exported.text))
    assert result.loc[[4, 34], "signal"].tolist() == [103, 133]


def test_split_lock_request_floor_and_validation_are_consistent(client: TestClient) -> None:
    t = np.arange(100)
    _upload(client, pd.DataFrame({"clock": t, "signal": t**1.2, "target": t**2}))
    req = {"strategy": "time_series", "time_col": "clock", "target_col": "target", "test_size": 0.05}
    ok = client.post(PREFIX + "/split-lock", json=req)
    assert ok.status_code == 200, ok.text
    assert ok.json()["split_lock"]["n_test"] == 5
    assert client.post(PREFIX + "/split-lock", json={**req, "strategy": "unknown"}).status_code == 422


def test_native_automl_does_not_publish_a_duplicate_contaminated_eval(client: TestClient) -> None:
    signal = np.tile(np.arange(6), 20)
    _upload(client, pd.DataFrame({"signal": signal, "target": signal % 2}))
    response = client.post(PREFIX + "/s06/automl", json={
        "target": "target", "backend": "omniforge_native", "time_budget_seconds": 12,
    })
    assert response.status_code == 400, response.text
    assert "cross-split duplicate" in response.text


@pytest.mark.parametrize("route,payload", [
    ("/s06/automl", {"target": "target"}),
    ("/s06/nonparametric", {"target": "target"}),
    ("/s06/deep-learning", {"target": "target", "architectures": []}),
    ("/s08/forecast", {"target_col": "x", "order": "row_order", "horizon": 3}),
])
def test_nested_and_forecast_runners_stop_before_consuming_cleaning_fit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, route: str, payload: dict[str, Any],
) -> None:
    from omniforge.api.studios import s06_automl, s08_causal
    from omniforge.features.inference import WorkbenchInputPreprocessor

    t = np.arange(72)
    x = t.astype(float)
    x[::13] = np.nan
    _upload(client, pd.DataFrame({"x": x, "proxy": (t * 3) % 19, "target": t**2.1}))
    fit_rows = len(t)
    if route != "/s08/forecast":
        lock = client.post(PREFIX + "/split-lock", json={"strategy": "time_series", "target_col": "target"})
        assert lock.status_code == 200, lock.text
        fit_rows = lock.json()["split_lock"]["n_train"]
    clean = client.post(PREFIX + "/s01/clean", json={**CLEAN, "impute_numeric": "median"})
    assert clean.status_code == 200, clean.text
    assert clean.json()["cleaning_report"]["fit_rows"] == fit_rows
    attempts = []

    def blocked(*args: Any, **kwargs: Any) -> None:
        attempts.append(True)
        raise RuntimeError("Materialized cleaning reached model preparation")

    monkeypatch.setattr(AutoMLBackendHub, "run", blocked)
    monkeypatch.setattr(s06_automl.NonParametricAnalyticalSuite, "run", blocked)
    monkeypatch.setattr(WorkbenchInputPreprocessor, "fit", blocked)
    monkeypatch.setattr(s08_causal, "ForecastingEngine", blocked)
    result = client.post(PREFIX + route, json=payload)
    assert attempts == [], result.text
    assert result.status_code == 400 and "cleaning fit" in result.text


@pytest.mark.parametrize("route", ["/s06/automl", "/s06/nonparametric", "/s06/deep-learning"])
def test_precomputed_supervised_exclusions_cannot_reach_nested_training(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, route: str,
) -> None:
    from omniforge.api.studios import s06_automl
    from omniforge.features.inference import WorkbenchInputPreprocessor

    t = np.arange(100)
    _upload(client, pd.DataFrame({"a": t, "b": (t * 17) % 37, "target": t**1.6}))
    locked = client.post(PREFIX + "/split-lock", json={"strategy": "random", "target_col": "target"})
    assert locked.status_code == 200, locked.text
    prep = client.post(PREFIX + "/s05/select", json={"target": "target", "apply_to_run": True, "top_k": 1})
    assert prep.status_code == 200, prep.text
    ignored = prep.json()["run_scope"]["ignored_columns"]
    assert ignored == ["b"]
    attempts = []

    def blocked(*args: Any, **kwargs: Any) -> None:
        attempts.append(True)
        raise RuntimeError("Outer supervised selection reached nested model preparation")

    monkeypatch.setattr(AutoMLBackendHub, "run", blocked)
    monkeypatch.setattr(s06_automl.NonParametricAnalyticalSuite, "run", blocked)
    monkeypatch.setattr(WorkbenchInputPreprocessor, "fit", blocked)
    result = client.post(PREFIX + route, json={"target": "target", "ignored_columns": ignored})
    assert attempts == [], result.text
    assert result.status_code == 400 and "Studio 05" in result.text


def test_automl_replays_supervised_recipe_on_each_chronological_fit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omniforge.automl.backends import MultiLayerStackingAutoML
    from omniforge.features.workbench_selection import PreparedSelectionFoldTransform
    from omniforge.models.baselines import BaselineBenchmarkSuite

    rng = np.random.default_rng(54)
    t = np.arange(160)
    frame = pd.DataFrame({"clock": t, "early": np.where(t < 34, t, rng.normal(size=len(t))),
                          "late": np.where(t >= 34, t, rng.normal(size=len(t))), "target": t + rng.normal(0, .1, len(t))})
    _upload(client, frame)
    lock = client.post(PREFIX + "/split-lock", json={"strategy": "time_series", "time_col": "clock", "gap": 2})
    assert lock.status_code == 200, lock.text
    train = set(lock.json()["split_lock"]["train_indices"])
    prepared = client.post(PREFIX + "/s05/select", json={"target": "target", "apply_to_run": True,
                                                              "method": "f_test", "top_k": 1})
    assert prepared.status_code == 200, prepared.text
    scope = prepared.json()
    assert scope["run_scope"]["ignored_columns"] == ["early"]
    invalid = client.post(PREFIX + "/s06/automl", json={"target": "target", "prepared_selection_id": scope["run_scope_id"]})
    assert invalid.status_code == 400 and "Multi-Layer Stacker" in invalid.text

    fit_events: list[tuple[tuple[int, ...], str]] = []
    original = PreparedSelectionFoldTransform.fit_transform

    def track_fit(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        assert list(X.columns) == ["early", "late"]
        assert set(X.index) <= train  # Also excludes the embargo rows.
        np.testing.assert_allclose(y, frame.loc[X.index, "target"].to_numpy())
        observed = original(self, X, y)
        expected = max(X.columns, key=lambda name: abs(np.corrcoef(X[name], y)[0, 1]))
        assert list(observed.columns) == [expected]
        fit_events.append((tuple(X.index), expected))
        return observed

    benchmark = BaselineBenchmarkSuite.run_regression_detailed
    baseline_calls = []

    def track_bench(*args: Any, **kwargs: Any) -> Any:
        baseline_calls.append(kwargs.get("fixed_hyperparameters"))
        return benchmark(*args, **kwargs)

    monkeypatch.setattr(BaselineBenchmarkSuite, "run_regression_detailed", track_bench)
    for is_clf in (False, True):
        candidates = MultiLayerStackingAutoML()._layer1_specs(is_clf)
        assert candidates["L1_MLP"].early_stopping is False
        assert candidates["L1_HistGBM"].early_stopping is False
    monkeypatch.setattr(PreparedSelectionFoldTransform, "fit_transform", track_fit)
    monkeypatch.setattr(MultiLayerStackingAutoML, "_layer1_specs", lambda *_: {"ridge": Ridge()})
    request = {"target": "target", "prepared_selection_id": scope["run_scope_id"], "backend": "multi_layer_stacker", "cv_folds": 2}
    result = client.post(PREFIX + "/s06/automl", json=request)
    assert result.status_code == 200, result.text
    evidence = result.json()["metadata"]["evaluation"]
    assert evidence["feature_selection_fit_scope"] == "each_training_fold"
    assert baseline_calls == [True]
    assert evidence["best_score_partition"] == "test"
    assert len({rows for rows, _ in fit_events}) >= 3
    assert {feature for _, feature in fit_events} == {"early", "late"}
    prediction = client.post(PREFIX + "/s06/predict-single", json={"record": {"early": 33, "late": 43}})
    assert prediction.status_code == 200, prediction.text
    saved = client.post(PREFIX + "/workspace/save", data={"project_name": "fold-local"})
    assert saved.status_code == 200, saved.text
    loaded = client.post(PREFIX + "/workspace/load", files={
        "file": ("fold-local.omniforge", saved.content, "application/octet-stream"),
    })
    assert loaded.status_code == 200, loaded.text
    restored = client.post(PREFIX + "/s06/predict-single", json={"record": {"early": 33, "late": 43}})
    assert restored.status_code == 200, restored.text
    assert restored.json()["prediction"] == prediction.json()["prediction"]

    refreshed = client.post(PREFIX + "/s05/select", json={"target": "target", "apply_to_run": True,
                                                               "method": "f_test", "top_k": 1})
    assert refreshed.status_code == 200, refreshed.text
    stale = client.post(PREFIX + "/s06/automl", json=request)
    assert stale.status_code == 409 and "Studio 05" in stale.text
