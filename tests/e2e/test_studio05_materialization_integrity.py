"""Target-independent analysis columns and immutable Studio 05 feature provenance."""

from __future__ import annotations

import io
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.workbench import _sid
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal
from omniforge.ui.state import get_analysis_dataframe, get_session_state, save_studio_result

STUDIO = "/api/workbench"
ENGINEER = {"mode": "custom", "add_polynomials": True, "add_interactions": True, "correct_skew": False}


def _fixture() -> pd.DataFrame:
    idx = np.arange(60)
    return pd.DataFrame({
        "row_id": idx,
        "sensor": (idx % 13) + 1,
        "category": [f"part-{i}" for i in idx],
        "customer__target_enc": idx + 500,  # An uploaded user column with the legacy suffix.
        "target": (idx * 3) + (idx % 7),
    })


def _new_session() -> dict[str, str]:
    return {"X-Session-ID": uuid4().hex}


def _state(headers: dict[str, str]) -> dict:
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id=get_settings().default_tenant_id)
    return get_session_state(_sid(headers["X-Session-ID"], principal))


def _upload(client: TestClient, frame: pd.DataFrame, headers: dict[str, str]) -> None:
    result = client.post(
        f"{STUDIO}/s01/upload",
        files={"file": ("engineering.csv", io.BytesIO(frame.to_csv(index=False).encode()), "text/csv")},
        headers=headers,
    )
    assert result.status_code == 200, result.text


def _engineer(client: TestClient, headers: dict[str, str]) -> dict:
    result = client.post(f"{STUDIO}/s05/engineer", headers=headers, json=ENGINEER)
    assert result.status_code == 200, result.text
    return result.json()


def _lock(client: TestClient, headers: dict[str, str]) -> dict:
    result = client.post(
        f"{STUDIO}/split-lock", headers=headers,
        json={"strategy": "time_series", "time_col": "row_id", "test_size": 0.2, "gap": 2},
    )
    assert result.status_code == 200, result.text
    return _state(headers)["uap_split_lock"]


def test_locked_materialization_never_uses_outcomes_or_holdout_categories_for_fit() -> None:
    original = _fixture()
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        first = _new_session()
        _upload(client, original, first)
        original_lock = _lock(client, first)
        training, holdout = original_lock["train_indices"], original_lock["test_indices"]
        generated = _engineer(client, first)
        provenance = generated["feature_provenance"]
        assert provenance["fit_scope"] == "train_only"
        assert provenance["fit_rows"] == len(training)
        assert provenance["split_strategy"] == "time_series"
        assert provenance["target_encoding"] == "disabled"
        assert provenance["excluded_split_controls"] == ["row_id"]
        new_features = generated["new_features"]
        assert "category__freq" in new_features
        assert "category__target_enc" not in new_features
        assert provenance["sources"]["category__freq"] == ["category"]
        assert all("target" not in parents and "row_id" not in parents for parents in provenance["sources"].values())
        first_output = _state(first)["uap_df"]
        assert "customer__target_enc" in first_output
        assert all(f != "row_id_pow2" and not f.startswith("row_id_x_") for f in new_features)
        assert _state(first)["uap_split_lock"]["train_indices"] == training
        np.testing.assert_allclose(first_output.iloc[training]["category__freq"], 1.0 / len(training))
        np.testing.assert_array_equal(first_output.iloc[holdout]["category__freq"], 0.0)

        changed = original.copy()
        changed.loc[training[5], "target"] += 10_000
        changed.loc[holdout, "target"] -= 10_000
        changed.loc[holdout, "category"] = "out-of-training"
        changed.loc[holdout, "sensor"] += 10_000
        second = _new_session()
        _upload(client, changed, second)
        changed_lock = _lock(client, second)
        assert changed_lock["train_indices"] == training
        assert changed_lock["test_indices"] == holdout
        assert _engineer(client, second)["new_features"] == new_features
        second_output = _state(second)["uap_df"]
        pd.testing.assert_frame_equal(first_output.loc[training, new_features], second_output.loc[training, new_features])
        np.testing.assert_array_equal(second_output.iloc[holdout]["category__freq"], 0.0)


def test_later_lock_excludes_engineered_key_descendants_across_workspace_restore() -> None:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        session = _new_session()
        _upload(client, _fixture(), session)
        report = _engineer(client, session)
        assert report["feature_provenance"]["fit_scope"] == "full_frame"
        assert report["leakage_warning"]
        forbidden = {name for name, parents in report["feature_provenance"]["sources"].items() if "row_id" in parents}
        assert "row_id_pow2" in forbidden
        assert "category__target_enc" not in report["new_features"]
        _lock(client, session)
        state = _state(session)
        assert forbidden <= set(state["uap_df"].columns)
        assert forbidden.isdisjoint(get_analysis_dataframe(state).columns)
        saved = client.post(f"{STUDIO}/workspace/save", headers=session, data={"project_name": "engineered-lineage"})
        assert saved.status_code == 200, saved.text

        restored = _new_session()
        loaded = client.post(
            f"{STUDIO}/workspace/load", headers=restored,
            files={"file": ("engineered.omniforge", saved.content, "application/octet-stream")},
        )
        assert loaded.status_code == 200, loaded.text
        restored_state = _state(restored)
        assert forbidden <= set(restored_state["uap_df"].columns)
        assert forbidden.isdisjoint(get_analysis_dataframe(restored_state).columns)
        assert "sensor_pow2" in get_analysis_dataframe(restored_state)
        diagnostic = client.post(
            f"{STUDIO}/s03/run", headers=restored,
            json={"mode": "custom", "selected_modules": ["baseline_benchmark"]},
        )
        assert diagnostic.status_code == 200, diagnostic.text
        reference_inputs = diagnostic.json()["report"]["baseline_feature_cols"]["target"]
        assert reference_inputs
        assert (forbidden | {"row_id"}).isdisjoint(reference_inputs)


def test_legacy_report_quarantines_only_recorded_generated_outcome_encoding() -> None:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        session = _new_session()
        _upload(client, _fixture(), session)
        state = _state(session)
        # This is the shape produced by older saved Studio 05 jobs.
        active = state["uap_df"]
        active["category__target_enc"] = active["target"] / 11.0
        save_studio_result(state, "s05_engineer", {"new_features": ["category__target_enc", "customer__target_enc"]})
        assert "category__target_enc" not in get_analysis_dataframe(state)
        assert "customer__target_enc" in get_analysis_dataframe(state)
        preview = client.post(f"{STUDIO}/s05/engineer", headers=session, json={**ENGINEER, "commit": False})
        assert preview.status_code == 200, preview.text
        assert "feature_provenance" in state["uap_studio_results"]["s05_engineer"]
        assert "category__target_enc" not in get_analysis_dataframe(state)
        _lock(client, session)
        assert "s05_engineer" not in state["uap_studio_results"]
        assert "category__target_enc" in state["uap_df"]
        assert "category__target_enc" not in get_analysis_dataframe(state)
        assert "customer__target_enc" in get_analysis_dataframe(state)
