"""Exercise native AutoML schema and partition boundaries with independent splits."""

from __future__ import annotations

from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, TimeSeriesSplit

from omniforge.api import workbench as wb
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.automl.backends import MultiLayerStackingAutoML
from omniforge.automl.pipeline_search import AutoMLPipelineSearch
from omniforge.core.exceptions import AutoMLError
from omniforge.core.types import Principal, TaskType
from omniforge.models.classical import ClassicalMLModel
from omniforge.ui.state import load_new_dataset


@pytest.mark.parametrize("strategy", ["group", "time_series"])
def test_native_fold_preprocessing_and_independent_holdout(
    strategy: Literal["group", "time_series"], monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(41)
    groups = np.repeat(np.arange(10), 10)
    row = np.arange(100)
    development = np.arange(80)
    gap = 3 if strategy == "time_series" else 0
    external_test = np.arange(80 + gap, 100)
    if strategy == "group":
        train, validation = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(
            development, groups=groups[development],
        ))
        folds = GroupKFold(n_splits=2).split(train, groups=groups[train])
        control = groups
    else:
        train, validation = np.arange(57), np.arange(60, 80)
        folds = TimeSeriesSplit(n_splits=2, gap=gap).split(train)
        # Numeric strings have an ordering that differs from lexicographic
        # sorting, and their integer values exceed safe float precision.
        control = np.array([f"{'00' if value % 2 == 0 else ''}{10**16 + value}" for value in row])
    expected_training_rows = {frozenset(train[indices]) for indices, _ in folds}
    rare = np.zeros(len(row))
    rare[validation[-1]] = 1
    rare[external_test] = 10000
    X = pd.DataFrame({
        "row_probe": row, "feature": rng.normal(size=100), "split_control": control, "validation_only": rare,
    })
    outcome = pd.Series(X["feature"] * 2 + rng.normal(scale=0.15, size=100), name="outcome")
    X_dev = X.iloc[development].sample(frac=1, random_state=901) if strategy == "time_series" else X.iloc[development]
    X_test, y_test = X.iloc[external_test], outcome.iloc[external_test]

    imputer_calls: list[tuple[frozenset[int], tuple[str, ...]]] = []
    estimator_fits: list[tuple[ClassicalMLModel, frozenset[int]]] = []
    imputer_fit = SimpleImputer.fit
    estimator_fit = ClassicalMLModel.fit

    def record_imputer(self: SimpleImputer, frame: Any, y: Any = None) -> SimpleImputer:
        if isinstance(frame, pd.DataFrame) and "row_probe" in frame.columns:
            imputer_calls.append((frozenset(frame["row_probe"]), tuple(frame.columns)))
        return imputer_fit(self, frame, y)

    def record_estimator(self: ClassicalMLModel, frame: pd.DataFrame, y: Any = None, **kwargs: Any) -> ClassicalMLModel:
        assert "split_control" not in frame.columns
        estimator_fits.append((self, frozenset(frame["row_probe"])))
        return estimator_fit(self, frame, y, **kwargs)

    monkeypatch.setattr(SimpleImputer, "fit", record_imputer)
    monkeypatch.setattr(ClassicalMLModel, "fit", record_estimator)
    result = AutoMLPipelineSearch(
        task_type=TaskType.REGRESSION,
        split_strategy=strategy,
        group_col="split_control" if strategy == "group" else None,
        time_col="split_control" if strategy == "time_series" else None,
        gap=gap,
        cv_folds=2,
        time_budget_seconds=25,
        include_deep=False,
        enable_ensembling=False,
        tune_top_k=1,
        tune_trials=2,
    ).fit(X_dev, outcome.loc[X_dev.index], holdout=(X_test, y_test), holdout_strategy=strategy)

    evaluation = result.metadata["evaluation"]
    assert evaluation["validation_split_strategy"] == strategy
    assert evaluation["validation_gap"] == (gap if gap else None)
    assert evaluation["cv_preprocessing_scope"] == "fold_training"
    assert evaluation["input_columns"] == ["row_probe", "feature"]
    assert evaluation["test_partition_source"] == "supplied_holdout"
    assert evaluation["n_test"] == len(X_test)
    assert imputer_calls and {rows for rows, _ in imputer_calls} == expected_training_rows
    assert all("validation_only" in columns and "split_control" not in columns for _, columns in imputer_calls)
    assert estimator_fits and all(set(owned).issubset(development) for _, owned in estimator_fits)
    refit_rows = next(owned for model, owned in estimator_fits if model is result.best_model)
    assert refit_rows == frozenset(np.concatenate([train, validation]))
    assert {owned for _, owned in estimator_fits} <= (expected_training_rows | {frozenset(train), refit_rows})
    predicted = result.best_model.predict(X_test.loc[:, evaluation["input_columns"]])
    assert result.best_score == pytest.approx(root_mean_squared_error(y_test, predicted), abs=1e-6)


def test_explicit_split_controls_cannot_be_ignored() -> None:
    X = pd.DataFrame({"feature": np.arange(25)})
    y = X["feature"].to_numpy()
    with pytest.raises(AutoMLError, match="nonnegative"):
        AutoMLPipelineSearch(gap=-1)
    with pytest.raises(AutoMLError, match="compatible"):
        AutoMLPipelineSearch(split_strategy="random", gap=2).fit(X, y)
    with pytest.raises(AutoMLError, match="one value per input row"):
        AutoMLPipelineSearch(split_strategy="group").fit(X, y, groups=np.zeros((25, 1)))
    with pytest.raises(AutoMLError, match="observed group membership"):
        AutoMLPipelineSearch(split_strategy="group").fit(X, y, groups=np.tile([1, np.nan, 2, 1, 2], 5))


@pytest.mark.parametrize(("strategy", "backend"), [("group", "genetic_pipeline"), ("time_series", "flaml")])
def test_workbench_refuses_unsupported_locked_backend_before_enqueuing(strategy: str, backend: str) -> None:
    sid = uuid4().hex
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id="default-tenant")
    state = wb.get_session_state(wb._sid(sid, principal))
    rows = np.arange(70)
    frame = pd.DataFrame({"x": rows, "clock": rows, "group": rows // 7, "outcome": rows * 3 + np.sin(rows)})
    load_new_dataset(state, frame, "selection", "audit", default_targets=["outcome"])
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": sid}) as client:
        lock_options = {"group_col": "group"} if strategy == "group" else {"time_col": "clock", "gap": 2}
        locked = client.post("/api/workbench/split-lock", json={"strategy": strategy, **lock_options})
        assert locked.status_code == 200, locked.text
        response = client.post("/api/workbench/s06/automl", json={"backend": backend, "async_job": True})
        control_as_target = "group" if strategy == "group" else "clock"
        conflicting_roles = client.post("/api/workbench/s06/automl", json={"target": control_as_target})
    assert response.status_code == 400, response.text
    assert "cannot honor the active Split Lock" in response.json()["detail"]
    assert conflicting_roles.status_code == 400, conflicting_roles.text
    assert "outcome cannot also control the Split Lock" in conflicting_roles.json()["detail"]
    assert state.get("uap_active_model") is None


def test_workbench_group_stacker_keeps_its_reserved_groups_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    sid = uuid4().hex
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id="default-tenant")
    state = wb.get_session_state(wb._sid(sid, principal))
    index = np.arange(128)
    rng = np.random.default_rng(204)
    signal = rng.normal(size=len(index))
    frame = pd.DataFrame({
        "row_probe": index, "feature": signal, "organization": index // 8,
        "other_outcome": np.sin(index), "outcome": 2.0 * signal + rng.normal(scale=0.1, size=len(index)),
    })
    frame.loc[[5, 19, 82], "outcome"] = np.nan
    load_new_dataset(state, frame, "organizations", "audit", default_targets=["outcome", "other_outcome"])

    fits: list[tuple[pd.Index, pd.Index]] = []
    fit = MultiLayerStackingAutoML.fit

    def capture(self: MultiLayerStackingAutoML, X_train, y_train, X_val, y_val, task_type, **kwargs):
        assert list(X_train.columns) == ["row_probe", "feature"]
        assert list(X_val.columns) == list(X_train.columns)
        np.testing.assert_array_equal(kwargs["groups"], frame.loc[X_train.index, "organization"].to_numpy())
        train_groups = set(frame.loc[X_train.index, "organization"])
        assert train_groups.isdisjoint(frame.loc[X_val.index, "organization"])
        fits.append((X_train.index, X_val.index))
        return fit(self, X_train, y_train, X_val, y_val, task_type, **kwargs)

    monkeypatch.setattr(MultiLayerStackingAutoML, "fit", capture)
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": sid}) as client:
        lock = client.post("/api/workbench/split-lock", json={"strategy": "group", "group_col": "organization"})
        assert lock.status_code == 200, lock.text
        result = client.post("/api/workbench/s06/automl", json={
            "backend": "multi_layer_stacker", "target": "outcome", "cv_folds": 2,
        })
        assert result.status_code == 200, result.text
    response = result.json()
    evaluation = response["metadata"]["evaluation"]
    assert evaluation["split_lock_strategy"] == "group"
    assert evaluation["best_score_partition"] == "test"
    assert len(fits) == 1
    X_test, y_test = state["uap_active_X_test"], state["uap_active_y_test"]
    reserved = frame.iloc[lock.json()["split_lock"]["test_indices"]].dropna(subset=["outcome"])
    pd.testing.assert_index_equal(X_test.index, reserved.index)
    reserved_groups = set(reserved["organization"])
    assert all(reserved_groups.isdisjoint(frame.loc[rows, "organization"]) for rows in fits[0])
    assert response["best_score"] == pytest.approx(
        root_mean_squared_error(y_test, state["uap_active_model"].predict(X_test)), abs=1e-6,
    )
