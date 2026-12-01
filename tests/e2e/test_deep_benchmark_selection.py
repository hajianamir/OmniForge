"""Studio 06 ranks deep architectures on an independent scope within development."""

from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api import workbench
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.studios import s06_automl
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal
from omniforge.models import nonparametric
from omniforge.ui.state import get_session_state, load_new_dataset


def test_grouped_deep_selection_freezes_winner_and_feature_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    groups = np.repeat([f"site-{i}" for i in range(12)], 10)
    x = np.arange(len(groups), dtype=float)
    frame = pd.DataFrame({"site": groups, "probe": x, "reading": np.where(x % 4, x, np.nan), "y": x + 0.03125})
    sid = uuid.uuid4().hex
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id=get_settings().default_tenant_id)
    state = get_session_state(workbench._sid(sid, principal))
    load_new_dataset(state, frame, "test", "test", default_target="y")
    observed: dict[str, list[int]] = {}

    class IdentityProbe:
        name = "Known linear sensor"
        framework = "test"

        def __init__(self, **kwargs: object) -> None:
            pass

        def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
            assert list(X.columns) == ["probe", "reading"]
            observed["fit"] = list(X.index)

        def predict(self, X: pd.DataFrame) -> np.ndarray:
            observed.setdefault("evaluated", []).extend(X.index)
            assert (X.loc[frame.loc[X.index, "reading"].isna(), "reading"] == frame.loc[observed["fit"], "reading"].median()).all()
            return X["probe"].to_numpy() + 0.03125

    def disallow_random_tuning(*args: object, **kwargs: object) -> None:
        pytest.fail("A reference attempted internal shuffled tuning")

    monkeypatch.setattr(nonparametric, "_leak_free_val_split", disallow_random_tuning)
    monkeypatch.setattr(s06_automl, "MLPModel", IdentityProbe)
    client = TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": sid})
    locked = client.post("/api/workbench/split-lock", json={"strategy": "group", "group_col": "site", "target_col": "y"})
    assert locked.status_code == 200, locked.text
    holdout = locked.json()["split_lock"]["test_indices"]
    request = {"architectures": ["mlp"], "target": "y", "epochs": 5}
    first = client.post("/api/workbench/s06/deep-learning", json=request)
    assert first.status_code == 200, first.text
    selection = first.json()["selection"]
    assert selection["selected_model"] == "Known linear sensor"
    assert selection["holdout_score"] == 1.0
    fit = observed["fit"]
    validation = observed["evaluated"][:selection["n_validation"]]
    assert set(frame.loc[fit, "site"]).isdisjoint(frame.loc[validation, "site"])
    assert set(frame.loc[validation, "site"]).isdisjoint(frame.loc[holdout, "site"])
    assert set(observed["evaluated"][selection["n_validation"]:]) == set(holdout)
    state["uap_df"].loc[holdout, "y"] *= -1
    observed.clear()
    second = client.post("/api/workbench/s06/deep-learning", json=request)
    assert second.status_code == 200, second.text
    changed = second.json()
    assert [(r["model"], r["score"]) for r in first.json()["results"]] == [(r["model"], r["score"]) for r in changed["results"]]
    assert changed["selection"]["selected_model"] == selection["selected_model"]
    assert changed["selection"]["holdout_score"] < 0
