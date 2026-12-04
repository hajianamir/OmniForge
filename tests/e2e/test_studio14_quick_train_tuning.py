"""Studio 14 tuning respects the workload's holdout design and input fit scope."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.models import nonparametric


@pytest.mark.parametrize(("design", "method"), [
    ("time_series", "gam_spline"),
    ("group", "nadaraya_watson"),
    ("random", "nadaraya_watson"),
])
def test_quick_train_tuning_uses_fold_local_preprocessing_and_respects_partition_roles(
    monkeypatch: pytest.MonkeyPatch, design: str, method: str,
) -> None:
    row = np.arange(80)
    frame = pd.DataFrame({
        "clock": row // 2, "group": row // 8,
        "signal": np.where(row % 5, row.astype(float), np.nan),
        "outcome": (row + 1) ** 2,
    })
    recorded = []
    evaluate = nonparametric._tuning_arrays

    def capture(model, X, y, kwargs, **options):
        recorded.append(kwargs["tuning_data"])
        return evaluate(model, X, y, kwargs, **options)

    monkeypatch.setattr(nonparametric, "_tuning_arrays", capture)
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        prefix = "/api/workbench"
        result = client.post(prefix + "/s01/upload", files={"file": ("tuning.csv", frame.to_csv(index=False))})
        assert result.status_code == 200, result.text
        split_options = {"time_col": "clock", "gap": 2} if design == "time_series" else {"group_col": "group"} if design == "group" else {}
        result = client.post(prefix + "/split-lock", json={"strategy": design, "target_col": "outcome", **split_options})
        assert result.status_code == 200, result.text
        lock = result.json()["split_lock"]
        result = client.post(prefix + "/s14/quick-train", json={"target": "outcome", "method": method})
        assert result.status_code == 200, result.text
    payload = result.json()
    assert payload["evaluation"]["source"] == "split_lock"
    assert len(recorded) == 1 and recorded[0] is not None
    tuning = recorded[0]
    fit, valid = tuning.X_train.index, tuning.X_validation.index
    assert set(fit).isdisjoint(valid)
    assert set(fit) | set(valid) <= set(lock["train_indices"])
    if design == "time_series":
        assert frame.loc[fit, "clock"].max() < frame.loc[valid, "clock"].min()
        assert valid.min() - fit.max() - 1 >= 2
        assert "clock" not in tuning.X_train
    if design == "group":
        assert set(frame.loc[fit, "group"]).isdisjoint(frame.loc[valid, "group"])
        assert "group" not in tuning.X_train
    median = frame.loc[fit, "signal"].median()
    if design == "time_series":
        assert median != frame.loc[lock["train_indices"], "signal"].median()
    missing = frame.loc[valid, "signal"].isna()
    assert missing.any()
    assert tuning.X_validation.loc[missing, "signal"].eq(median).all()
    assert payload["tuning"] == {
        "status": "evaluated", "strategy": design, "requested_gap": split_options.get("gap", 0),
        "fit_rows": len(fit), "validation_rows": len(valid), "preprocessing_fit_scope": "inner_fit_only",
        "reason": None,
    }


def test_quick_train_one_development_group_uses_default_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    row = np.arange(60)
    frame = pd.DataFrame({"signal": row, "group": row // 30, "outcome": row ** 2})

    def no_shuffled_tuning(*_args, **_kwargs):
        pytest.fail("Infeasible grouped tuning must not fall back to shuffled rows.")

    monkeypatch.setattr(nonparametric, "_leak_free_val_split", no_shuffled_tuning)
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        prefix = "/api/workbench"
        uploaded = client.post(prefix + "/s01/upload", files={"file": ("groups.csv", frame.to_csv(index=False))})
        assert uploaded.status_code == 200, uploaded.text
        locked = client.post(prefix + "/split-lock", json={"strategy": "group", "group_col": "group"})
        assert locked.status_code == 200, locked.text
        result = client.post(prefix + "/s14/quick-train", json={"target": "outcome", "method": "gam_spline"})
        assert result.status_code == 200, result.text
    assert result.json()["tuning"]["status"] == "default_configuration"
    assert result.json()["tuning"]["strategy"] == "group"
