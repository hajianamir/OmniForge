"""Cleaning fits follow their rows through subsequent splits and signed restores."""

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.workbench import _sid
from omniforge.core.types import Principal
from omniforge.ui.state import export_workspace_project_bytes, get_session_state

BASE = "/api/workbench"
CLEAN = {"handle_outliers": "none", "outlier_method": "none", "drop_duplicates": False, "drop_constant_columns": False}
LOCK = {"strategy": "time_series", "time_col": "clock", "target_col": "target", "test_size": 0.2}


@pytest.fixture
def study():
    sid = uuid4().hex
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id="default-tenant")
    data = pd.DataFrame(
        {"clock": range(100), "x": [np.nan, *range(1, 80), *[10000] * 20], "target": np.arange(100) * 3.13}
    )
    with TestClient(create_app(), headers={"X-Session-ID": sid, "X-API-Key": get_api_key()}) as client:
        response = client.post(
            BASE + "/s01/upload", files={"file": ("scoped.csv", data.to_csv(index=False), "text/csv")}
        )
        assert response.status_code == 200, response.text
        yield client, get_session_state(_sid(sid, principal))


def test_global_clean_requires_raw_or_undo_and_locked_clean_accepts_compatible_relock(study):
    client, state = study
    result = client.post(BASE + "/s01/clean", json=CLEAN)
    assert result.json()["cleaning_report"]["cleaning_fit_scope"] == "full_active_frame"
    assert state["uap_df"].x.iloc[0] == 50
    response = client.post(BASE + "/split-lock", json=LOCK)
    assert response.status_code == 400 and "Restore the raw dataset" in response.text
    assert not state.get("uap_split_lock")
    assert client.post(BASE + "/s01/undo").json()["undone"]
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 200
    result = client.post(BASE + "/s01/clean", json=CLEAN)
    assert result.json()["cleaning_report"]["fit_rows"] == 80
    assert state["uap_df"].x.iloc[0] == 40
    archive, _ = export_workspace_project_bytes(state)
    assert client.post(BASE + "/workspace/load", files={"file": ("scoped.omniforge", archive)}).status_code == 200
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 200
    assert client.post(BASE + "/split-lock", json={**LOCK, "test_size": 0.25}).status_code == 400
    assert state["uap_split_lock"]["n_train"] == 80
    assert client.delete(BASE + "/split-lock").status_code == 200
    assert client.post(BASE + "/split-lock", json={**LOCK, "test_size": 0.25}).status_code == 400
    assert client.post(BASE + "/split-lock", json={**LOCK, "test_size": 0.1}).status_code == 200
    assert client.post(BASE + "/s01/reset-raw").status_code == 200
    assert pd.isna(state["uap_df"].x.iloc[0])
    assert client.post(BASE + "/split-lock", json={**LOCK, "test_size": 0.25}).status_code == 200


def test_uncertified_legacy_cleaning_restores_for_raw_recovery(study):
    client, state = study
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 200
    assert client.post(BASE + "/s01/clean", json=CLEAN).status_code == 200
    state["uap_df"].attrs.pop("omniforge.cleaning_fit_positions")
    archive, _ = export_workspace_project_bytes(state)
    assert client.post(BASE + "/workspace/load", files={"file": ("legacy.omniforge", archive)}).status_code == 200
    assert state["uap_split_lock"]["active"] and not state["uap_split_lock"]["audit_report"]["passed"]
    assert state["uap_split_lock"]["cleaning_fit_unverified"]
    assert client.post(BASE + "/s01/clean", json=CLEAN).status_code == 400
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 400
    restored, _ = export_workspace_project_bytes(state)
    assert (
        client.post(BASE + "/workspace/load", files={"file": ("still-guarded.omniforge", restored)}).status_code == 200
    )
    assert client.post(BASE + "/s01/clean", json=CLEAN).status_code == 400
    assert client.delete(BASE + "/split-lock").status_code == 200
    assert not state.get("uap_split_lock")
    assert client.post(BASE + "/s01/clean", json={**CLEAN, "preview_only": True}).status_code == 200
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 400
    assert client.post(BASE + "/s01/reset-raw").status_code == 200
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 200


def test_deterministic_cleaning_can_precede_lock_and_preview_does_not_reserve_rows(study):
    client, state = study
    preview = client.post(BASE + "/s01/clean", json={**CLEAN, "preview_only": True})
    assert preview.json()["cleaning_report"]["fitted_operations"] == ["imputation"]
    response = client.post(
        BASE + "/s01/clean",
        json={
            **CLEAN,
            "impute_numeric": "constant",
            "constant_fill_numeric": -1,
            "infer_types": False,
        },
    )
    assert response.json()["cleaning_report"]["cleaning_fit_scope"] == "row_local"
    assert state["uap_df"].x.iloc[0] == -1
    archived, _ = export_workspace_project_bytes(state)
    assert client.post(BASE + "/workspace/load", files={"file": ("row-local.omniforge", archived)}).status_code == 200
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 200


def test_restored_incompatible_partition_does_not_replace_existing_workspace(study):
    client, state = study
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 200
    assert client.post(BASE + "/s01/clean", json=CLEAN).status_code == 200
    saved = dict(state)
    saved["uap_split_lock"] = {
        **state["uap_split_lock"],
        "n_train": 75,
        "n_test": 25,
        "train_indices": list(range(75)),
        "test_indices": list(range(75, 100)),
    }
    archive, _ = export_workspace_project_bytes(saved)
    active = state["uap_df"]
    response = client.post(BASE + "/workspace/load", files={"file": ("changed.omniforge", archive)})
    assert response.status_code == 400
    assert state["uap_df"] is active and state["uap_split_lock"]["n_train"] == 80


def test_relock_keeps_jointly_transformed_holdout_rows_out_of_training(study):
    client, _ = study
    values = np.arange(100, dtype=float)
    values[85:91] = np.nan
    frame = pd.DataFrame({"clock": range(100), "x": values, "target": np.arange(100) ** 2})
    assert (
        client.post(
            BASE + "/s01/upload", files={"file": ("ordered.csv", frame.to_csv(index=False), "text/csv")}
        ).status_code
        == 200
    )
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 200
    result = client.post(BASE + "/s01/clean", json={**CLEAN, "impute_numeric": "ffill"})
    assert result.json()["cleaning_report"]["holdout_rows_transformed_jointly"]
    assert client.post(BASE + "/split-lock", json=LOCK).status_code == 200
    assert client.post(BASE + "/split-lock", json={**LOCK, "test_size": 0.1}).status_code == 400


def test_sample_inferred_conversion_and_declared_percentage_have_different_fit_scopes(study):
    client, _ = study
    for values, extra, expected, lock_status in (
        (["$2", "$5"] * 50, {}, "full_active_frame", 400),
        (["2%", "0.05"] * 50, {"percentage_units": {"rate": "fraction"}}, "row_local", 200),
    ):
        data = pd.DataFrame({"clock": range(100), "rate": values, "target": np.arange(100)})
        assert (
            client.post(
                BASE + "/s01/upload", files={"file": ("typed.csv", data.to_csv(index=False), "text/csv")}
            ).status_code
            == 200
        )
        response = client.post(BASE + "/s01/clean", json={**CLEAN, **extra})
        assert response.json()["cleaning_report"]["cleaning_fit_scope"] == expected
        assert client.post(BASE + "/split-lock", json=LOCK).status_code == lock_status
