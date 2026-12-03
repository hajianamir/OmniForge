"""Split Lock creation, legacy consumption and chronological boundary contracts."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api import workbench
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.ui.state import (
    default_workspace_dict,
    export_workspace_project_bytes,
    lock_leakage_safe_split,
    update_active_dataset,
)

PREFIX = "/api/workbench"


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as session:
        yield session


def _upload(client: TestClient, frame: pd.DataFrame) -> None:
    response = client.post(PREFIX + "/s01/upload", files={"file": ("study.csv", frame.to_csv(index=False), "text/csv")})
    assert response.status_code == 200, response.text


def _lock(client: TestClient, **options):
    return client.post(PREFIX + "/split-lock", json={"strategy": "time_series", "target_col": "target", **options})


def test_failed_duplicate_relock_preserves_the_valid_lock(client: TestClient) -> None:
    signal = list(range(20))
    signal[16] = signal[15]
    frame = pd.DataFrame({"signal": signal, "target": [value % 2 for value in signal]})
    _upload(client, frame)

    rejected = _lock(client)
    assert rejected.status_code == 400 and "1 cross-split duplicate" in rejected.text
    assert client.get(PREFIX + "/state").json()["split_lock"] is None

    accepted = _lock(client, gap=1)
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["split_lock"]["audit_report"]["passed"]
    assert _lock(client).status_code == 400
    current = client.get(PREFIX + "/state").json()["split_lock"]
    assert current["passed"] and current["gap"] == 1
    diagnostics = client.post(PREFIX + "/s03/run", json={"mode": "custom", "selected_modules": ["baseline_benchmark"]})
    assert diagnostics.status_code == 200, diagnostics.text
    assert diagnostics.json()["report"]["split_lock_audit"]["passed"]


@pytest.mark.parametrize("saved_pass", [False, True])
def test_legacy_failed_or_stale_audit_blocks_consumption_and_restore(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, saved_pass: bool,
) -> None:
    signal = [*range(96), *range(24)]
    frame = pd.DataFrame({"signal": signal, "target": [value % 2 for value in signal]})
    state = default_workspace_dict()
    state["uap_df"] = frame
    state["uap_split_lock"] = {
        "active": True, "strategy": "time_series", "gap": 0,
        "train_indices": list(range(96)), "test_indices": list(range(96, 120)),
        "audit_report": {"passed": saved_pass, "exact_duplicate_leak_count": 0 if saved_pass else 24},
    }
    monkeypatch.setattr(workbench, "get_session_state", lambda _sid: state)
    for route, payload in [
        ("/s03/run", {"mode": "custom", "selected_modules": ["baseline_benchmark"]}),
        ("/s06/automl", {"target": "target", "backend": "omniforge_native"}),
    ]:
        response = client.post(PREFIX + route, json=payload)
        assert response.status_code == 400 and "Split Lock audit failed" in response.text
    assert not client.get(PREFIX + "/results").json()["studio_results"]

    legacy_bytes, _ = export_workspace_project_bytes(state)
    response = client.post(PREFIX + "/workspace/load", files={"file": ("legacy.omniforge", legacy_bytes)})
    assert response.status_code == 400 and "Split Lock audit failed" in response.text
    assert state["uap_df"] is frame


@pytest.mark.parametrize("kind", ["numeric", "datetime"])
@pytest.mark.parametrize("gap", [0, 3])
def test_explicit_clock_keeps_timestamp_blocks_separate(client: TestClient, kind: str, gap: int) -> None:
    keys = [0] * 6 + [1] * 4 + [2] * 8 + [3] * 2
    clock = keys if kind == "numeric" else [f"2026-01-0{key + 1}" for key in keys]
    frame = pd.DataFrame({"clock": clock, "signal": list(range(20)), "target": [i % 2 for i in range(20)]})
    _upload(client, frame)
    response = _lock(client, time_col="clock", gap=gap)
    assert response.status_code == 200, response.text
    lock = response.json()["split_lock"]
    train, test = lock["train_indices"], lock["test_indices"]
    assert max(keys[i] for i in train) < min(keys[i] for i in test)
    assert min(test) - max(train) - 1 >= gap
    assert lock["audit_report"]["passed"]



def test_dataset_update_invalidation_requires_explicit_unlock_or_relock(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = pd.DataFrame({"clock": list(range(20)), "target": [i % 2 for i in range(20)]})
    state = default_workspace_dict()
    state["uap_df"] = frame
    lock_leakage_safe_split(state, frame, strategy="time_series", time_col="clock", gap=3)
    update_active_dataset(state, frame.drop(index=14), "Cleaning", "Remove gap row", row_index_preserved=True)
    monkeypatch.setattr(workbench, "get_session_state", lambda _sid: state)
    summary = client.get(PREFIX + "/state").json()["split_lock"]
    assert summary["active"] and not summary["passed"]
    assert client.post(PREFIX + "/s03/run", json={}).status_code == 400
    assert client.delete(PREFIX + "/split-lock").status_code == 200
    assert client.get(PREFIX + "/state").json()["split_lock"] is None
