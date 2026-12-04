"""Exercise requested Workbench DAG stages inside nested model-selection folds."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.studios.s10_rai import _DAGFoldTransform
from omniforge.automl.backends import MultiLayerStackingAutoML


@pytest.mark.parametrize("strategy", ["time_series", "group"])
def test_dag_preprocessing_fits_only_on_each_training_scope(
    strategy: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 72
    rng = np.random.default_rng(2718)
    frame = pd.DataFrame({
        "signal": np.where(np.arange(n) % 11 == 0, np.nan, rng.normal(size=n)),
        "category": np.tile(["a", "b", "c"], n // 3),
        "target": rng.normal(size=n),
        "control": np.arange(n) / 10 if strategy == "time_series" else np.repeat(np.arange(12), 6),
    })
    # Keep each clock's numeric chronology distinct from its input row order.
    if strategy == "time_series":
        frame = frame.sample(frac=1, random_state=4).reset_index(drop=True)
    fitted: list[set[int]] = []
    scopes: list[tuple[list[int], list[int], list[tuple[np.ndarray, np.ndarray]]]] = []
    base_fit_transform = _DAGFoldTransform.fit_transform
    base_scope = MultiLayerStackingAutoML._layer1_scope

    def track_fit(self: _DAGFoldTransform, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        assert self.stages == ("clean", "features")
        assert list(X.columns) == ["signal", "category"]
        fitted.append(set(X.index))
        return base_fit_transform(self, X, y)

    def track_scope(
        self: MultiLayerStackingAutoML, X: pd.DataFrame, y: np.ndarray, X_eval: pd.DataFrame,
        specs: dict[str, Any], classes: np.ndarray | None, inner_folds: list[tuple[np.ndarray, np.ndarray]],
    ) -> Any:
        scopes.append((X.index.tolist(), X_eval.index.tolist(), inner_folds))
        return base_scope(self, X, y, X_eval, specs, classes, inner_folds)

    monkeypatch.setattr(_DAGFoldTransform, "fit_transform", track_fit)
    monkeypatch.setattr(MultiLayerStackingAutoML, "_layer1_scope", track_scope)
    monkeypatch.setattr(MultiLayerStackingAutoML, "_layer1_specs", lambda *_: {"ridge": Ridge()})

    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        uploaded = client.post(
            "/api/workbench/s01/upload", files={"file": ("study.csv", frame.to_csv(index=False), "text/csv")},
        )
        assert uploaded.status_code == 200, uploaded.text
        # Ranking metadata remains accessible after the user excludes it from the study.
        if strategy == "time_series":
            excluded = client.post("/api/workbench/exclusions", json={"excluded_columns": ["control"]})
            assert excluded.status_code == 200, excluded.text
        settings = {"time_col": "control", "gap": 2} if strategy == "time_series" else {"group_col": "control", "gap": 0}
        lock = client.post("/api/workbench/split-lock", json={"strategy": strategy, "cv_folds": 2, **settings})
        assert lock.status_code == 200, lock.text
        response = client.post("/api/workbench/s10/run", json={"stages": ["clean", "features", "automl"], "target": "target"})
        assert response.status_code == 200, response.text
        run = response.json()["execution"]
        assert run["status"] == "success", run
        result = run["step_outputs"]["step_3_automl"]

    outer = lock.json()["split_lock"]
    outer_train = set(outer["train_indices"])
    outer_test = set(outer["test_indices"])
    assert result["reserved_test_rows"] == len(outer_test)
    assert result["score_partition"] == "validation"
    assert result["lift"] is None
    assert result["validation_baseline_score"] is not None
    assert result["selection_split_strategy"] == strategy
    assert result["selection_gap"] == settings["gap"]
    assert result["fold_preprocessing_stages"] == ["clean", "features"]
    assert len(scopes) >= 3
    assert any(inner for _, _, inner in scopes)
    assert all(indices <= outer_train and not (indices & outer_test) for indices in fitted)
    selection_train, selection_validation, _ = scopes[0]
    assert result["development_rows"] == len(selection_train)
    assert result["validation_rows"] == len(selection_validation)
    assert all(not (set(selection_validation) & indices) for indices in fitted)

    def check_split(train: list[int], validation: list[int]) -> None:
        assert set(train).isdisjoint(validation)
        if strategy == "group":
            assert set(frame.loc[train, "control"]).isdisjoint(frame.loc[validation, "control"])
        else:
            train_clock = frame.loc[train, "control"].max()
            validation_clock = frame.loc[validation, "control"].min()
            np.testing.assert_allclose(validation_clock - train_clock, 0.3, atol=1e-9)

    index = 0
    for train, validation, inner_folds in scopes:
        check_split(train, validation)
        assert fitted[index] == set(train)
        index += 1
        for inner_train, inner_validation in inner_folds:
            train_rows = [train[i] for i in inner_train]
            validation_rows = [train[i] for i in inner_validation]
            check_split(train_rows, validation_rows)
            assert fitted[index] == set(train_rows)
            index += 1
    assert fitted[index:] == [set(selection_train)]  # matched baseline preprocessing
