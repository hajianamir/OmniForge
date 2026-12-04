"""Phase 2 regression oracles for study revisions, roles, and preparation requests."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api import workbench as wb
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.studios import s02_mining
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal
from omniforge.data.cleaning import CleaningConfig
from omniforge.forecasting.engine import ForecastingEngine, ForecastingReport
from omniforge.reporting.generator import ReportGenerator
from omniforge.ui.state import get_analysis_dataframe, get_session_state, set_engineered_feature_sources

PREFIX = "/api/workbench"
LOCAL_CLEAN = {"infer_types": False, "drop_duplicates": False, "handle_outliers": "none", "outlier_method": "none",
               "impute_numeric": "none", "impute_categorical": "none"}


@pytest.fixture
def study() -> Iterator[tuple[TestClient, dict[str, Any]]]:
    sid = uuid4().hex
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id=get_settings().default_tenant_id)
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": sid}) as client:
        yield client, get_session_state(wb._sid(sid, principal))


def _upload(client: TestClient, start: int = 0) -> None:
    t = np.arange(32)
    frame = pd.DataFrame({"Clock": t, "Risk Score": start + 10 + t, "Risk-Score": 100 + t**2,
                          "Other Field": (t * 7) % 29, "Original Outcome": 2 * t + 1})
    result = client.post(PREFIX + "/s01/upload", files={"file": ("scope.csv", frame.to_csv(index=False), "text/csv")})
    assert result.status_code == 200, result.text


def _post(client: TestClient, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = client.post(PREFIX + path, json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def _roundtrip(client: TestClient) -> None:
    save = client.post(PREFIX + "/workspace/save", data={"project_name": "study-scope-audit"})
    assert save.status_code == 200, save.text
    restore = client.post(PREFIX + "/workspace/load", files={
        "file": ("scope.omniforge", save.content, "application/octet-stream"),
    })
    assert restore.status_code == 200, restore.text


@pytest.mark.parametrize("route,key", [("/s02/mining", "s02_mining"), ("/s02/advanced_mining", "s02_advanced_mining"),
                                      ("/s08/forecast", "s08_forecast")])
def test_replaced_study_cannot_receive_old_analysis(
    study, monkeypatch: pytest.MonkeyPatch, route: str, key: str,
) -> None:
    client, state = study
    _upload(client)
    began, resume = Event(), Event()
    values: list[float] = []

    def work(frame: pd.DataFrame) -> None:
        values.append(float(frame["Risk Score"].iloc[0]))
        began.set()
        if not resume.wait(10):
            raise TimeoutError("The controlled analysis did not resume")

    def mine(_self, frame, **_kwargs):
        work(frame)
        return {"old_value": values[-1]}

    def beam(frame, *_args, **_kwargs):
        work(frame)
        return {"subgroups": []}

    def forecast(_self, frame, **_kwargs):
        work(frame)
        forecast_frame = pd.DataFrame({"forecast": [values[-1]]})
        forecast_frame.attrs.update(execution={"executed_architecture": "probe", "backend": "test"}, native_interval={})
        return ForecastingReport("probe", 3, forecast_frame, [], {}, comparison_forecast=forecast_frame,
                                 metadata={"history": [values[-1]], "deep_comparison": {}, "time_axis": {}})

    if route == "/s02/mining":
        monkeypatch.setattr(wb.AssociationRuleMiner, "mine", mine)
        payload = {"mode": "custom", "tasks": ["association_rules"]}
    elif route == "/s02/advanced_mining":
        monkeypatch.setattr(s02_mining, "subgroup_beam_search_report", beam)
        payload = {}
    else:
        monkeypatch.setattr(ForecastingEngine, "forecast", forecast)
        payload = {"target_col": "Risk Score", "order": "row_order", "horizon": 3}
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.post, PREFIX + route, json=payload)
        try:
            assert began.wait(10)
            _upload(client, start=1000)
        finally:
            resume.set()
        stale = pending.result(timeout=20)
    assert values == [10]
    assert stale.status_code == 409, stale.text
    assert key not in state["uap_studio_results"]
    assert state["uap_mining_result"] is None and state["uap_forecast_report"] is None
    assert _post(client, route, payload)
    assert values == [10, 1010]
    assert key in state["uap_studio_results"]


def test_report_rejects_relock_even_when_frame_and_projection_match(study, monkeypatch: pytest.MonkeyPatch) -> None:
    client, state = study
    _upload(client)
    build = ReportGenerator.build_report
    active = state["uap_df"]

    def relock(self, **kwargs):
        result = build(self, **kwargs)
        _post(client, "/split-lock", {"strategy": "time_series", "time_col": "Clock"})
        assert state["uap_df"] is active
        return result

    monkeypatch.setattr(ReportGenerator, "build_report", relock)
    response = client.post(PREFIX + "/s12/compile", json={"selected_sections": ["executive_summary"], "include_charts": False})
    assert response.status_code == 409, response.text
    assert state["uap_report_payload"] is None and "s12_report" not in state["uap_studio_results"]


@pytest.mark.parametrize("preview", [True, False])
def test_negative_outlier_multiplier_is_rejected_before_cleaning(study, preview: bool) -> None:
    client, state = study
    _upload(client)
    active = state["uap_df"]
    response = client.post(PREFIX + "/s01/clean", json={**LOCAL_CLEAN, "handle_outliers": "remove",
                           "outlier_method": "zscore", "outlier_threshold": -3.5, "preview_only": preview})
    assert response.status_code == 422, response.text
    assert state["uap_df"] is active and len(active) == 32
    assert "s01_clean" not in state["uap_studio_results"]
    assert not state["uap_deleted_records_log"]


@pytest.mark.parametrize("threshold", [-1.0, float("inf"), float("nan")])
def test_cleaner_sdk_multiplier_is_positive_and_finite(threshold: float) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="outlier_threshold"):
        CleaningConfig(outlier_threshold=threshold)


def test_lineage_and_roles_survive_name_collision_signed_restore_and_undo(study) -> None:
    client, state = study
    _upload(client)
    active = state["uap_df"]
    engineered = active.assign(**{"First Derived": active["Risk Score"] ** 2, "Second Derived": active["Risk Score"] ** 3})
    # A legacy signed project may contain immediate-parent edges only.
    set_engineered_feature_sources(engineered, active, {"First Derived": ("Risk Score",), "Second Derived": ("First Derived",)})
    state["uap_df"] = engineered
    _post(client, "/targets", {"targets": ["Risk Score"]})
    _post(client, "/exclusions", {"excluded_columns": ["Risk-Score"]})
    assert "Second Derived" not in get_analysis_dataframe(state).columns
    clean = _post(client, "/s01/clean", {**LOCAL_CLEAN, "standardize_column_names": True})
    assert clean["state"]["targets"] == ["risk_score"]
    assert clean["state"]["excluded_columns"] == ["risk_score_2"]
    _roundtrip(client)
    assert "second_derived" not in get_analysis_dataframe(state).columns
    # Undo rewinds column names, not a user's intervening target/exclusion choices.
    _post(client, "/targets", {"targets": ["risk_score_2"]})
    _post(client, "/exclusions", {"excluded_columns": ["other_field"]})
    undone = _post(client, "/s01/undo", {})["state"]
    assert undone["targets"] == ["Risk-Score"]
    assert undone["excluded_columns"] == ["Other Field"]
    assert "Second Derived" in get_analysis_dataframe(state).columns


def test_mining_rejects_restored_scope_even_when_inputs_look_identical(study, monkeypatch: pytest.MonkeyPatch) -> None:
    client, state = study
    _upload(client)
    active = state["uap_df"]
    columns = get_analysis_dataframe(state).columns.tolist()

    def mine(_self, frame, **_kwargs):
        assert "Other Field" in frame
        _post(client, "/exclusions", {"excluded_columns": ["Other Field"]})
        _post(client, "/exclusions", {"excluded_columns": []})
        assert state["uap_df"] is active
        assert get_analysis_dataframe(state).columns.tolist() == columns
        return {"rules": []}

    monkeypatch.setattr(wb.AssociationRuleMiner, "mine", mine)
    response = client.post(PREFIX + "/s02/mining", json={"mode": "custom", "tasks": ["association_rules"]})
    assert response.status_code == 409, response.text
    assert "s02_mining" not in state["uap_studio_results"]
    assert not any(e["stage"] == "Data Mining" for e in state["uap_lineage"])


@pytest.mark.parametrize("endpoint", ["compile", "export/json"])
def test_report_checks_source_reports_without_a_study_change(study, monkeypatch: pytest.MonkeyPatch, endpoint: str) -> None:
    client, state = study
    _upload(client)
    original = ReportGenerator.build_report

    def change_input(self, **kwargs):
        result = original(self, **kwargs)
        state["uap_mining_result"] = {"changed_during_compilation": True}
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ReportGenerator, "build_report", change_input)
        if endpoint == "compile":
            response = client.post(PREFIX + "/s12/compile", json={"include_charts": False})
        else:
            response = client.get(PREFIX + "/s12/export/json")
    assert response.status_code == 409, response.text
    assert state["uap_report_payload"] is None and "s12_report" not in state["uap_studio_results"]
    assert not any(entry["stage"] == "Reporting" for entry in state["uap_lineage"])

    report = _post(client, "/s12/compile", {"title": "Current study", "include_charts": False})
    exported = client.get(PREFIX + "/s12/export/json")
    assert exported.status_code == 200, exported.text
    assert report["title"] == exported.json()["title"] == "Current study"
    assert report["study_scope"] == exported.json()["study_scope"]


def test_export_does_not_send_bytes_after_study_is_replaced(study, monkeypatch: pytest.MonkeyPatch) -> None:
    client, state = study
    _upload(client)
    _post(client, "/s12/compile", {"title": "Old study", "include_charts": False})
    previous = ReportGenerator.export

    def export_then_replace(self, *args, **kwargs):
        result = previous(self, *args, **kwargs)
        _upload(client, start=1000)
        return result

    monkeypatch.setattr(ReportGenerator, "export", export_then_replace)
    response = client.get(PREFIX + "/s12/export/json")
    assert response.status_code == 409, response.text
    assert "Old study" not in response.text
    assert not state["uap_report_payload"]


def test_signed_undo_recovers_roles_of_dropped_columns(study) -> None:
    from omniforge.ui.state import update_active_dataset

    client, state = study
    _upload(client)
    _post(client, "/targets", {"targets": ["Risk Score", "Original Outcome"]})
    _post(client, "/exclusions", {"excluded_columns": ["Risk-Score"]})
    before = state["uap_df"].copy()
    update_active_dataset(
        state, before.drop(columns=["Risk Score", "Risk-Score"]), "Test", "Drop two scoped columns",
        row_index_preserved=True,
    )
    assert state["uap_targets"] == ["Original Outcome"]
    assert not state["uap_excluded_columns"]
    _roundtrip(client)
    undo = _post(client, "/s01/undo", {})["state"]
    assert undo["targets"] == ["Risk Score", "Original Outcome"]
    assert undo["excluded_columns"] == ["Risk-Score"]
    pd.testing.assert_frame_equal(state["uap_df"], before)


def test_rename_under_lock_preserves_fixed_columns_roles_and_rows(study) -> None:
    client, state = study
    _upload(client)
    _post(client, "/targets", {"targets": ["Risk Score", "Original Outcome"]})
    lock = _post(client, "/split-lock", {"strategy": "time_series", "time_col": "Clock"})["split_lock"]
    clean = _post(client, "/s01/clean", {**LOCAL_CLEAN, "standardize_column_names": True})
    assert clean["state"]["targets"] == ["Risk Score", "original_outcome"]
    assert list(state["uap_df"].columns) == ["Clock", "Risk Score", "risk_score", "other_field", "original_outcome"]
    assert state["uap_split_lock"]["test_indices"] == lock["test_indices"]
    assert state["uap_split_lock"]["audit_report"]["passed"]


@pytest.mark.parametrize("threshold", ["NaN", "Infinity", 0.0])
def test_api_rejects_nonfinite_or_zero_multiplier(study, threshold: str | float) -> None:
    client, state = study
    _upload(client)
    before = state["uap_df"]
    response = client.post(PREFIX + "/s01/clean", json={**LOCAL_CLEAN, "outlier_threshold": threshold})
    assert response.status_code == 422, response.text
    assert state["uap_df"] is before


def test_positive_outlier_multiplier_preserves_valid_preview_and_commit(study) -> None:
    client, state = study
    _upload(client)
    before = state["uap_df"]
    request = {**LOCAL_CLEAN, "handle_outliers": "remove", "outlier_method": "zscore", "outlier_threshold": 10.0}
    preview = _post(client, "/s01/clean", {**request, "preview_only": True})
    assert preview["rows_removed"] == 0 and state["uap_df"] is before
    committed = _post(client, "/s01/clean", request)
    assert committed["rows_removed"] == 0
    pd.testing.assert_frame_equal(state["uap_df"], before)


def test_report_diff_tracks_colliding_renames_as_the_same_columns_after_restore(study) -> None:
    client, state = study
    _upload(client)
    _post(client, "/exclusions", {"excluded_columns": ["Risk-Score"]})
    _post(client, "/s01/clean", {**LOCAL_CLEAN, "standardize_column_names": True})
    _roundtrip(client)
    assert state["uap_excluded_columns"] == ["risk_score_2"]
    _post(client, "/s12/compile", {"selected_sections": ["data_exclusions"], "include_charts": False})
    response = client.get(PREFIX + "/s12/export/json")
    assert response.status_code == 200, response.text
    diff = response.json()["raw_vs_processed"]
    assert diff["raw_columns"] == diff["processed_columns"] == 4
    assert diff["added_columns"] == diff["removed_columns"] == []
    assert diff["renamed_columns"] == {
        "Clock": "clock", "Risk Score": "risk_score", "Other Field": "other_field", "Original Outcome": "original_outcome",
    }
