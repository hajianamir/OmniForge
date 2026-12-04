"""Adversarial Workbench verification of materialized fit and nested boundaries."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.workbench import _sid
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal
from omniforge.ui.state import feature_fit_scopes, get_analysis_dataframe, get_session_state, update_active_dataset

PREFIX = "/api/workbench"
ENGINEER = {"mode": "custom", "correct_skew": False, "add_interactions": False, "add_polynomials": True}
LOCK = {"strategy": "time_series", "time_col": "clock", "target_col": "target"}
CLEAN = {"impute_numeric": "none", "impute_categorical": "none", "handle_outliers": "none",
         "outlier_method": "none", "drop_duplicates": False, "infer_types": False}


@pytest.fixture
def study() -> Iterator[tuple[TestClient, dict]]:
    sid = uuid4().hex
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id=get_settings().default_tenant_id)
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": sid}) as client:
        yield client, get_session_state(_sid(sid, principal))


def _upload(client: TestClient, tail_level: str = "unknown", *, missing: bool = False) -> None:
    t = np.arange(60)
    signal = t.astype(float) + 100
    if missing:
        signal[4] = np.nan
    df = pd.DataFrame({"clock": t, "Signal A": signal, "Part Group": [f"part-{j}" for j in range(48)] + [tail_level]*12,
                       "target": t**2.1})
    r = client.post(PREFIX + "/s01/upload", files={"file": ("study.csv", df.to_csv(index=False), "text/csv")})
    assert r.status_code == 200, r.text


def _post(client: TestClient, route: str, payload: dict) -> dict:
    r = client.post(PREFIX + route, json=payload)
    assert r.status_code == 200, r.text
    return r.json()


def _roundtrip(client: TestClient) -> None:
    saved = client.post(PREFIX + "/workspace/save", data={"project_name": "fit ledger"})
    assert saved.status_code == 200, saved.text
    r = client.post(PREFIX + "/workspace/load", files={"file": ("test.omniforge", saved.content, "application/octet-stream")})
    assert r.status_code == 200, r.text


def test_exploratory_frequency_is_quarantined_not_fed_to_ridge(study, monkeypatch: pytest.MonkeyPatch) -> None:
    c, state = study
    full_frequencies = []
    captured: list[pd.DataFrame] = []
    actual = Ridge.fit

    def capture(self, X, y, *args, **kwargs):
        if isinstance(X, pd.DataFrame):
            captured.append(X.copy())
        return actual(self, X, y, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", capture)
    for tail in ("unknown", "part-0"):
        _upload(c, tail)
        _post(c, "/s05/engineer", ENGINEER)
        full_frequencies.append(state["uap_df"].iloc[0]["Part Group__freq"])
        _post(c, "/split-lock", LOCK)
        _roundtrip(c)
        _post(c, "/s14/quick-train", {"method": "ridge", "target": "target"})
    assert full_frequencies == pytest.approx([1/60, 13/60])
    assert len(captured) == 2
    assert "Part Group__freq" not in captured[0]
    assert "Signal A_pow2" in captured[0]
    pd.testing.assert_frame_equal(*captured)


def test_refitting_can_requalify_feature_but_not_certify_inner_validation(study) -> None:
    c, state = study
    _upload(c)
    _post(c, "/s05/engineer", ENGINEER)
    _post(c, "/split-lock", LOCK)
    refreshed = _post(c, "/s05/engineer", ENGINEER)
    assert "Part Group__freq" in refreshed["updated_features"]
    _roundtrip(c)
    assert "Part Group__freq" in get_analysis_dataframe(state)
    assert state["uap_df"].iloc[0]["Part Group__freq"] == pytest.approx(1/48)
    _post(c, "/s14/quick-train", {"method": "ridge", "target": "target"})
    tuned = _post(c, "/s14/quick-train", {"method": "nadaraya_watson", "target": "target"})
    assert tuned["tuning"]["status"] == "default_configuration"
    for route, body in (
        ("/s06/automl", {"target": "target", "time_budget_seconds": 10}),
        ("/s06/nonparametric", {"target": "target"}),
        ("/s06/deep-learning", {"target": "target", "architectures": ["mlp"]}),
        ("/s10/run", {"stages": ["clean", "automl"], "target": "target"}),
    ):
        r = c.post(PREFIX + route, json=body)
        assert r.status_code == 400 and "feature fit" in r.text, (route, r.text)
    # A smaller training cohort cannot reuse the larger cohort's fit.
    _post(c, "/split-lock", {**LOCK, "test_size": .25})
    assert "Part Group__freq" not in get_analysis_dataframe(state)


def test_fitted_fill_is_not_row_local_and_rename_cannot_remove_provenance(study) -> None:
    c, state = study
    _upload(c, missing=True)
    engineered = _post(c, "/s05/engineer", ENGINEER)
    assert "Signal A_pow2" in engineered["feature_provenance"]["fit_dependent_features"]
    _post(c, "/s01/clean", {**CLEAN, "standardize_column_names": True})
    _roundtrip(c)
    renamed = set(state["uap_df"].columns) - {"target", "clock", "signal_a", "part_group"}
    assert "signal_a_pow2" in renamed
    result = _post(c, "/split-lock", LOCK)
    assert "signal_a_pow2" in result["split_lock"]["feature_fit_exclusions"]
    assert "signal_a_pow2" not in get_analysis_dataframe(state)
    _post(c, "/s12/compile", {"selected_sections": ["executive_summary"], "include_charts": False})


def test_legacy_engineered_columns_with_no_row_ledger_are_not_certified(study) -> None:
    c, state = study
    _upload(c)
    _post(c, "/s05/engineer", ENGINEER)
    state["uap_df"].attrs.pop("omniforge.feature_fit_positions")
    _roundtrip(c)
    lock = _post(c, "/split-lock", LOCK)["split_lock"]
    assert {"Part Group__freq", "Signal A_pow2"}.issubset(lock["feature_fit_exclusions"])
    assert "Signal A" in get_analysis_dataframe(state)


def test_gap_rows_do_not_fit_features_and_row_removal_realigns_provenance(study) -> None:
    c, state = study
    _upload(c)
    _post(c, "/split-lock", {**LOCK, "gap": 3})
    _post(c, "/s05/engineer", ENGINEER)
    active = state["uap_df"]
    train = state["uap_split_lock"]["train_indices"]
    assert len(train) == 45
    assert feature_fit_scopes(active)["Part Group__freq"] == train
    assert active.iloc[0]["Part Group__freq"] == pytest.approx(1/45)
    # Removing an unfitted holdout row must retain certification. Preserve a
    # raw feature with a derivative-like name.
    reduced = active.drop(index=active.index[50]).assign(raw_pow2=7)
    update_active_dataset(state, reduced, "Anomaly", "remove an unfitted row", row_index_preserved=True)
    _roundtrip(c)
    active = state["uap_df"]
    current_train = state["uap_split_lock"]["train_indices"]
    assert active.iloc[current_train]["clock"].tolist() == train
    assert feature_fit_scopes(active)["Part Group__freq"] == current_train
    assert "raw_pow2" not in feature_fit_scopes(active)
    assert {"raw_pow2", "Part Group__freq"}.issubset(get_analysis_dataframe(state).columns)


def test_refresh_records_refit_even_if_frequency_values_do_not_change(study) -> None:
    c, state = study
    t = np.arange(60)
    df = pd.DataFrame({"clock": t, "category": [f"level-{j%15}" for j in t], "target": t**2.1})
    r = c.post(PREFIX + "/s01/upload", files={"file": ("repeat.csv", df.to_csv(index=False), "text/csv")})
    assert r.status_code == 200, r.text
    _post(c, "/s05/engineer", ENGINEER)
    previous = state["uap_df"]["category__freq"].copy()
    _post(c, "/split-lock", {**LOCK, "gap": 3})
    result = _post(c, "/s05/engineer", ENGINEER)
    assert "category__freq" in result["updated_features"]
    pd.testing.assert_series_equal(previous, state["uap_df"]["category__freq"])
    assert feature_fit_scopes(state["uap_df"])["category__freq"] == list(range(45))


def test_unlocked_forecast_and_baseline_refuse_the_same_materialized_fit(study) -> None:
    c, _ = study
    _upload(c)
    _post(c, "/s05/engineer", ENGINEER)
    diag = _post(c, "/s03/run", {"mode": "custom", "selected_modules": ["baseline_benchmark"]})["report"]
    assert not diag["baseline_benchmarks"]
    assert any("active feature fit" in message for message in diag["recommendations"])
    r = c.post(PREFIX + "/s08/forecast", json={"target_col": "Part Group__freq", "order": "row_order", "horizon": 3})
    assert r.status_code == 400 and "active feature fit" in r.text


def test_variance_cannot_change_uncapped_ratio_orientation_but_capped_sources_are_fitted(study) -> None:
    c, state = study
    t = np.arange(60)
    ratio_frames = []
    for tail_scale in (1, 10_000):
        frame = pd.DataFrame({"clock": t, "a": 1.5 + t, "b": 2.5 + 2*t, "target": 3*t**2 + 1})
        frame.loc[48:, "a"] *= tail_scale
        r = c.post(PREFIX + "/s01/upload", files={"file": ("variance.csv", frame.to_csv(index=False), "text/csv")})
        assert r.status_code == 200, r.text
        engineered = _post(c, "/s05/engineer", {**ENGINEER, "add_interactions": True})
        assert "a_div_b" in engineered["new_features"]
        assert "a_div_b" not in engineered["feature_provenance"]["fit_dependent_features"]
        ratio_frames.append(state["uap_df"].iloc[:48]["a_div_b"].copy())
    pd.testing.assert_series_equal(*ratio_frames)

    frame = pd.DataFrame({"target": t**2.1, **{f"x{j}": t * j for j in range(1, 8)}})
    r = c.post(PREFIX + "/s01/upload", files={"file": ("ranked.csv", frame.to_csv(index=False), "text/csv")})
    assert r.status_code == 200, r.text
    _post(c, "/targets", {"targets": ["target"]})
    engineered = _post(c, "/s05/engineer", ENGINEER)
    assert engineered["feature_provenance"]["fit_dependent_features"] == engineered["new_features"]
    assert set(engineered["new_features"]) == {f"x{j}_pow2" for j in range(3, 8)}


def test_signed_renamed_study_keeps_fit_quarantine_and_exact_chart_cohorts(study, monkeypatch: pytest.MonkeyPatch) -> None:
    """An exported/restored study must keep the same Phase 1, 2 and 3 boundaries."""
    client, state = study
    _upload(client)
    _post(client, "/s05/engineer", ENGINEER)  # deliberately fit before the holdout exists
    _post(client, "/split-lock", {**LOCK, "gap": 3})
    _post(client, "/s01/clean", {**CLEAN, "standardize_column_names": True})
    _roundtrip(client)
    assert state["uap_split_lock"]["train_indices"] == list(range(45))
    assert state["uap_split_lock"]["test_indices"] == list(range(48, 60))
    assert "part_group_freq" in state["uap_df"].columns
    assert "part_group_freq" not in get_analysis_dataframe(state).columns

    captured: list[pd.DataFrame] = []
    original_fit = Ridge.fit

    def capture(self, X, y, *args, **kwargs):
        if isinstance(X, pd.DataFrame):
            captured.append(X.copy())
        return original_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", capture)
    _post(client, "/s14/quick-train", {"method": "ridge", "target": "target"})
    assert len(captured) == 1
    assert len(captured[0]) == 45
    assert "signal_a_pow2" in captured[0] and "part_group_freq" not in captured[0]

    chart = _post(client, "/charts/generate", {"chart_id": "empirical_ecdf_ks", "feature_x": "signal_a", "studio_id": "all"})
    data = chart["data"]
    first, second = data["series"]
    assert first["name"] == "Train Split" and second["name"] == "Test Split"
    assert (first["n"], first["x"][0], first["x"][-1]) == (45, 100, 144)
    assert (second["n"], second["x"][0], second["x"][-1]) == (12, 148, 159)
    assert data["ks_stat"] == 1.0

    preview = _post(client, "/s12/compile", {
        "selected_sections": ["executive_summary"], "include_charts": False,
    })
    exported = client.get(PREFIX + "/s12/export/json")
    assert exported.status_code == 200, exported.text
    assert exported.json()["study_scope"] == preview["study_scope"]
    assert "part_group_freq" not in exported.json()["tables"]["Active_Dataset_Sample"][0]


def test_deleting_a_fitted_row_does_not_certify_surviving_feature_values(study) -> None:
    client, state = study
    time = np.arange(60)
    frame = pd.DataFrame({"clock": time, "Part Group": ["part-0" if n == 5 else f"part-{n}" for n in time],
                          "target": time**2.1, "signal": time + 100})
    uploaded = client.post(PREFIX + "/s01/upload", files={"file": ("removed-fit.csv", frame.to_csv(index=False), "text/csv")})
    assert uploaded.status_code == 200, uploaded.text
    _post(client, "/split-lock", {**LOCK, "gap": 3})
    _post(client, "/s05/engineer", ENGINEER)
    active = state["uap_df"]
    assert active.iloc[0]["Part Group__freq"] == pytest.approx(2/45)
    update_active_dataset(state, active.drop(index=active.index[5]), "Anomaly", "remove a fitted row", row_index_preserved=True)
    _roundtrip(client)
    assert state["uap_df"].iloc[0]["Part Group__freq"] == pytest.approx(2/45)
    assert feature_fit_scopes(state["uap_df"])["Part Group__freq"] is None
    assert "Part Group__freq" not in get_analysis_dataframe(state)
    _post(client, "/s05/engineer", ENGINEER)
    assert state["uap_df"].iloc[0]["Part Group__freq"] == pytest.approx(1/44)
    assert "Part Group__freq" in get_analysis_dataframe(state)


def test_deleting_a_fitted_row_does_not_certify_inherited_cleaning(study) -> None:
    client, state = study
    _upload(client, missing=True)
    _post(client, "/split-lock", {**LOCK, "gap": 3})
    cleaned = _post(client, "/s01/clean", {**CLEAN, "impute_numeric": "mean"})
    assert cleaned["cleaning_report"]["numeric_imputation_by_column"].get("Signal A") == {"mean": 1}, cleaned["cleaning_report"]["numeric_imputation_by_column"]
    active = state["uap_df"]
    expected = (sum(range(100, 145)) - 104) / 44
    assert active.iloc[4]["Signal A"] == pytest.approx(expected)
    update_active_dataset(state, active.drop(index=active.index[5]), "Anomaly", "remove a fitted row", row_index_preserved=True)
    _roundtrip(client)
    assert state["uap_df"].iloc[4]["Signal A"] == pytest.approx(expected)
    response = client.post(PREFIX + "/split-lock", json={**LOCK, "gap": 3})
    assert response.status_code == 400 and "active cleaning fit" in response.text
