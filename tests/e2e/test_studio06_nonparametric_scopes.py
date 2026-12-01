"""Non-parametric model selection observes its outer and inner fit boundaries."""

from __future__ import annotations

import io
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.model_selection import TimeSeriesSplit

import omniforge.models.nonparametric as nonparametric
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.workbench import _sid
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal
from omniforge.ui.state import get_session_state


def _study() -> pd.DataFrame:
    row = np.arange(120)
    return pd.DataFrame({
        "machine": [f"machine-{n // 12}" for n in row],
        "signal": np.where(row % 5 == 0, np.nan, row + 0.5),
        "category": [f"category-{n // 12}" for n in row],
        "target": row + 4.0 * np.sin(row / 5),
    })


def test_studio06_grouped_tuning_is_fold_local_and_holdout_cannot_change_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _study()
    fitted_scopes: list[tuple[pd.DataFrame, Any]] = []
    fit = nonparametric.NadarayaWatsonKernelModel.fit

    def record(self: Any, frame: pd.DataFrame, target: np.ndarray, **kwargs: Any) -> Any:
        fitted_scopes.append((frame.copy(), kwargs["tuning_data"]))
        return fit(self, frame, target, **kwargs)

    monkeypatch.setattr(nonparametric.NadarayaWatsonKernelModel, "fit", record)
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id=get_settings().default_tenant_id)

    def run(client: TestClient, frame: pd.DataFrame) -> tuple[dict, dict]:
        session = uuid4().hex
        headers = {"X-Session-ID": session}
        upload = client.post(
            "/api/workbench/s01/upload", headers=headers,
            files={"file": ("groups.csv", io.BytesIO(frame.to_csv(index=False).encode()), "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        lock = client.post(
            "/api/workbench/split-lock", headers=headers,
            json={"strategy": "group", "group_col": "machine", "test_size": 0.2},
        )
        assert lock.status_code == 200, lock.text
        state = get_session_state(_sid(session, principal))
        response = client.post(
            "/api/workbench/s06/nonparametric", headers=headers,
            json={"target": "target", "models": ["nadaraya_watson"], "cv_folds": 3},
        )
        assert response.status_code == 200, response.text
        return response.json(), state

    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        first, state = run(client, raw)
        lock = state["uap_split_lock"]
        development, holdout = lock["train_indices"], lock["test_indices"]
        evidence = first["evaluation"]
        assert evidence["split_strategy"] == "group"
        assert evidence["selection_partition"] == "development_cv"
        assert evidence["n_holdout"] == len(holdout)
        assert len(fitted_scopes) == first["cv_folds"] + 1
        assert set(fitted_scopes[-1][0].index) == set(development)
        all_groups = set(raw.loc[development, "machine"])
        for outer, inner in fitted_scopes[:-1]:
            outer_groups = set(raw.loc[outer.index, "machine"])
            fold_validation = pd.Index(development).difference(outer.index)
            assert outer_groups.isdisjoint(raw.loc[fold_validation, "machine"])
            assert outer_groups | set(raw.loc[fold_validation, "machine"]) == all_groups
            missing = raw.loc[outer.index, "signal"].isna()
            np.testing.assert_allclose(outer.loc[missing, "signal"], raw.loc[outer.index, "signal"].median())
            assert inner is not None
            assert set(inner.X_train.index).isdisjoint(inner.X_validation.index)
            assert set(inner.X_train.index).issubset(outer.index)
            assert set(inner.X_validation.index).issubset(outer.index)
            assert set(raw.loc[inner.X_train.index, "machine"]).isdisjoint(raw.loc[inner.X_validation.index, "machine"])
            inner_missing = raw.loc[inner.X_train.index, "signal"].isna()
            np.testing.assert_allclose(
                inner.X_train.loc[inner_missing, "signal"], raw.loc[inner.X_train.index, "signal"].median(),
            )
            assert "machine" not in outer.columns
        assert all("holdout_primary_score" in row for row in first["leaderboard"])
        altered = raw.copy()
        altered.loc[holdout, "target"] += 1_000
        altered.loc[holdout, "signal"] += 10_000
        altered.loc[holdout, "category"] = "new-holdout-category"
        second, second_state = run(client, altered)
        assert second_state["uap_split_lock"]["test_indices"] == holdout
        assert second["champion_model"] == first["champion_model"]
        keys = ("model_name", "primary_score", "secondary_score", "rank")
        assert [[r[k] for k in keys] for r in first["leaderboard"]] == [[r[k] for k in keys] for r in second["leaderboard"]]
        assert [r["holdout_primary_score"] for r in first["leaderboard"]] != [
            r["holdout_primary_score"] for r in second["leaderboard"]
        ]


def test_chronological_nested_tuners_keep_embargo_under_scrambled_input(monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study().sample(frac=1.0, random_state=17)
    X = study[["signal", "category"]]
    recorded: list[tuple[str, Any]] = []
    fit_rows: list[set[int]] = []
    real_tune = nonparametric._tuning_arrays
    fit = nonparametric.DistanceWeightedKNNModel.fit

    def track(self: Any, frame: pd.DataFrame, target: np.ndarray, **kwargs: Any) -> Any:
        fit_rows.append(set(frame.index))
        return fit(self, frame, target, **kwargs)

    def tune(model: Any, inputs: np.ndarray, target: np.ndarray, kwargs: dict[str, Any], **options: Any) -> Any:
        assert "tuning_data" in kwargs
        recorded.append((type(model).__name__, kwargs["tuning_data"]))
        return real_tune(model, inputs, target, kwargs, **options)

    monkeypatch.setattr(nonparametric, "_tuning_arrays", tune)
    monkeypatch.setattr(nonparametric.DistanceWeightedKNNModel, "fit", track)
    result = nonparametric.NonParametricAnalyticalSuite.run(
        X, study["target"], cv_folds=3, split_strategy="time_series", time_values=study.index.to_numpy(), gap=4,
        models=["gam_spline", "nadaraya_watson", "kernel_ridge_rbf", "weighted_knn"],
        n_neighbors=None, prepare_workbench_inputs=True,
    )
    expected = [set(tr.tolist()) for tr, _ in TimeSeriesSplit(n_splits=3, gap=4).split(np.arange(len(X)))]
    assert fit_rows[:-1] == expected
    assert result["evaluation"]["gap"] == 4
    assert {name for name, _ in recorded} == {
        "PenalizedSplineGAMModel", "NadarayaWatsonKernelModel", "RBFKernelRidgeModel", "DistanceWeightedKNNModel",
    }
    for _, scope in recorded:
        assert scope is not None
        assert min(scope.X_validation.index) - max(scope.X_train.index) - 1 >= 4


def test_unavailable_nested_group_split_does_not_fall_back_to_shuffled_tuning(monkeypatch: pytest.MonkeyPatch) -> None:
    study = _study()
    groups = np.repeat(["earlier", "later"], len(study) // 2)

    def unexpected(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("Grouped evaluation attempted shuffled tuning")

    monkeypatch.setattr(nonparametric, "_leak_free_val_split", unexpected)
    result = nonparametric.NonParametricAnalyticalSuite.run(
        study[["signal"]], study["target"], groups=groups, split_strategy="group",
        prepare_workbench_inputs=True, models=["weighted_knn"], n_neighbors=None,
    )
    meta = result["evaluation"]
    assert [f["n_tuning_validation"] for f in meta["folds"]] == [0, 0]
    assert meta["final_tuning_validation_rows"] == len(study) // 2
    assert result["champion_model"]
