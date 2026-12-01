"""Studio 12 previews and downloadable reports must use the same study columns."""

from __future__ import annotations

from io import BytesIO
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from omniforge.api import workbench as wb
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.core.types import Principal
from omniforge.reporting import ReportChartBuilder, ReportGenerator
from omniforge.ui.state import load_new_dataset, set_audit_only_columns


@pytest.fixture()
def scoped_report_study() -> tuple[TestClient, dict, pd.DataFrame]:
    session_id = uuid4().hex
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id="default-tenant")
    state = wb.get_session_state(wb._sid(session_id, principal))
    x = np.arange(30, dtype=float)
    data = pd.DataFrame({"retained_x": x, "retained_y": -x, "excluded_input": 2 * x})
    load_new_dataset(state, data, "report-scope-fixture", "test", default_targets=["retained_y"])
    state["uap_df"] = state["uap_df"].assign(generated_audit_flag=(x % 3 == 0).astype(int))
    set_audit_only_columns(state["uap_df"], ["generated_audit_flag"])
    client = TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": session_id})
    response = client.post("/api/workbench/exclusions", json={"excluded_columns": ["excluded_input"]})
    assert response.status_code == 200, response.text
    return client, state, data[["retained_x", "retained_y"]]


def test_scoped_report_preview_charts_and_exports(scoped_report_study) -> None:
    client, state, study = scoped_report_study
    workspace_quality = state["uap_quality"]
    response = client.post(
        "/api/workbench/s12/compile",
        json={"selected_sections": ["eda_hypothesis", "quality_diagnostics"], "max_table_rows": 10},
    )
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["study_scope"] == {
        "study_rows": 30,
        "study_columns": 2,
        "omitted_columns": 2,
        "derived_table_and_chart_rows": 30,
    }
    assert state["uap_quality"] is workspace_quality
    assert "excluded_input" in state["uap_raw_df"]
    assert "generated_audit_flag" in state["uap_df"]
    assert [section["id"] for section in preview["sections"]][-1] == "dataset_appendix"

    preview_tables = preview["table_previews"]
    correlation = preview_tables["Top_Feature_Correlations"]["preview"]
    assert [(row["Feature_A"], row["Feature_B"], row["Pearson_r"]) for row in correlation] == [
        ("retained_x", "retained_y", -1.0),
    ]
    assert preview_tables["Active_Dataset_Sample"]["columns"] == list(study.columns)
    assert preview_tables["Active_Dataset_Sample"]["rows"] == 10
    expected_chart = ReportChartBuilder._chart_correlation_heatmap(study)
    assert expected_chart is not None
    assert any(
        row["image_data_url"] == f"data:image/png;base64,{expected_chart.png_base64}"
        for row in preview["chart_previews"]
    )

    exported = client.get("/api/workbench/s12/export/json")
    assert exported.status_code == 200, exported.text
    document = exported.json()
    assert document["study_scope"] == preview["study_scope"]
    assert document["tables"]["Top_Feature_Correlations"] == correlation
    assert [row["Column"] for row in document["tables"]["Dataset_Summary_Statistics"]] == list(study.columns)
    assert [section["section_id"] for section in document["sections"]][-1] == "dataset_appendix"
    assert all(forbidden not in exported.text for forbidden in ("excluded_input", "generated_audit_flag"))

    html = client.get("/api/workbench/s12/export/html")
    assert html.status_code == 200, html.text
    assert "Dataset Summary Appendix" in html.text
    assert all(forbidden not in html.text for forbidden in ("excluded_input", "generated_audit_flag"))
    xlsx = client.get("/api/workbench/s12/export/xlsx")
    assert xlsx.status_code == 200, xlsx.text
    with BytesIO(xlsx.content) as excel:
        workbook = load_workbook(excel, read_only=True)
        cells = {value for sheet in workbook for row in sheet.iter_rows(values_only=True) for value in row}
        assert "retained_x" in cells and "retained_y" in cells
        assert cells.isdisjoint({"excluded_input", "generated_audit_flag"})
        workbook.close()


@pytest.mark.parametrize(("appendix", "tables"), [(False, True), (True, False), (True, True)])
def test_appendix_and_explicit_empty_section_selection(scoped_report_study, appendix: bool, tables: bool) -> None:
    client, _, _ = scoped_report_study
    response = client.post(
        "/api/workbench/s12/compile",
        json={
            "selected_sections": [],
            "include_dataset_appendix": appendix,
            "include_tables": tables,
            "include_charts": False,
        },
    )
    assert response.status_code == 200, response.text
    report = response.json()
    if appendix and tables:
        assert [item["id"] for item in report["sections"]] == ["dataset_appendix"]
        assert set(report["table_names"]) == {"Active_Dataset_Sample", "Dataset_Summary_Statistics"}
    else:
        assert report["sections"] == []
        assert report["table_names"] == []
    assert report["n_charts"] == 0


def test_legacy_unscoped_report_requires_recompilation(scoped_report_study) -> None:
    client, state, _ = scoped_report_study
    state["uap_report_payload"] = {
        "title": "Legacy snapshot",
        "tables": {"Active_Dataset_Sample": [{"excluded_input": 123}]},
    }
    response = client.get("/api/workbench/s12/export/json")
    assert response.status_code == 409
    assert "current study scope" in response.json()["detail"]
    assert "excluded_input" not in response.text


def test_raw_source_renamed_by_cleaning_is_excluded_from_derived_report() -> None:
    session_id = uuid4().hex
    client = TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": session_id})
    x = np.arange(30, dtype=float)
    data = pd.DataFrame({"Retained Input": x, "Hidden Field": np.where(x < 15, np.nan, x), "Outcome": -x})
    uploaded = client.post(
        "/api/workbench/s01/upload",
        files={"file": ("raw-headers.csv", data.to_csv(index=False), "text/csv")},
    )
    assert uploaded.status_code == 200, uploaded.text
    excluded = client.post("/api/workbench/exclusions", json={"excluded_columns": ["Hidden Field"]})
    assert excluded.status_code == 200, excluded.text
    cleaned = client.post(
        "/api/workbench/s01/clean",
        json={"mode": "custom", "standardize_column_names": True, "drop_duplicates": False, "handle_outliers": "none"},
    )
    assert cleaned.status_code == 200, cleaned.text
    assert cleaned.json()["cleaning_report"]["renamed_columns"]["Hidden Field"] == "hidden_field"

    response = client.post(
        "/api/workbench/s12/compile",
        json={"selected_sections": ["quality_diagnostics", "data_exclusions"], "include_dataset_appendix": False},
    )
    assert response.status_code == 200, response.text
    expected = ReportChartBuilder._chart_missingness_and_dtypes(pd.DataFrame({"retained_input": x, "outcome": -x}))
    assert expected is not None
    assert any(
        preview["image_data_url"] == f"data:image/png;base64,{expected.png_base64}"
        for preview in response.json()["chart_previews"]
    )
    exported = client.get("/api/workbench/s12/export/json").json()
    diff = exported["raw_vs_processed"]
    assert diff["raw_columns"] == diff["processed_columns"] == 2
    assert diff["raw_missing_cells"] == 0
    assert "Hidden Field" not in diff["removed_columns"]


def test_report_does_not_publish_after_study_scope_changes(scoped_report_study, monkeypatch: pytest.MonkeyPatch) -> None:
    client, state, _ = scoped_report_study
    build_report = ReportGenerator.build_report

    def change_scope(generator: ReportGenerator, **kwargs):
        report = build_report(generator, **kwargs)
        wb.set_excluded_columns(state, ["excluded_input", "retained_x"])
        return report

    monkeypatch.setattr(ReportGenerator, "build_report", change_scope)
    response = client.post(
        "/api/workbench/s12/compile",
        json={"selected_sections": ["eda_hypothesis"], "include_charts": False},
    )
    assert response.status_code == 409, response.text
    assert state["uap_report_payload"] is None
    assert "s12_report" not in state["uap_studio_results"]
