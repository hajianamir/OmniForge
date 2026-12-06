"""A second upload in the same tenant/session must invalidate prior studio evidence."""

from __future__ import annotations

import io
import statistics
from uuid import uuid4

import pandas as pd
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from omniforge.api import workbench as wb
from omniforge.api.auth import jwt_manager
from omniforge.api.main import create_app
from omniforge.core.types import Principal
from omniforge.ui.state import get_session_state


def _upload(client: TestClient, root: str, name: str, frame: pd.DataFrame) -> None:
    response = client.post(
        f"{root}/s01/upload",
        files={"file": (f"{name}.csv", frame.to_csv(index=False), "text/csv")},
    )
    assert response.status_code == 200, response.text


def _compile_report(client: TestClient, root: str) -> dict[str, object]:
    response = client.post(
        f"{root}/s12/compile",
        json={"selected_sections": [], "include_dataset_appendix": True, "include_tables": True, "include_charts": False},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_replacing_dataset_invalidates_eda_and_report_before_new_exports() -> None:
    """Previously computed EDA/report results cannot survive a new dataset in the same session."""
    owner = Principal(subject="dataset-replacement-owner", roles=["admin"], tenant_id="dataset-replacement-tenant")
    session_id = f"dataset-replacement-{uuid4().hex}"
    client = TestClient(
        create_app(),
        headers={
            "Authorization": f"Bearer {jwt_manager.create_token(owner)}",
            "X-Session-ID": session_id,
        },
    )
    root = "/api/workbench"

    first = pd.DataFrame(
        {
            "measure": [float(value) for value in range(1, 31)],
            "outcome": [value % 2 for value in range(30)],
            "private_payload": [f"first-secret-{value}" for value in range(30)],
        }
    )
    second = pd.DataFrame(
        {
            "measure": [100.0 + 3 * value for value in range(24)],
            "outcome": [(value // 2) % 2 for value in range(24)],
            "private_payload": [f"second-secret-{value}" for value in range(24)],
        }
    )

    _upload(client, root, "first_dataset", first)
    assert client.post(f"{root}/targets", json={"targets": ["outcome"]}).status_code == 200
    assert client.post(f"{root}/exclusions", json={"excluded_columns": ["private_payload"]}).status_code == 200
    first_eda_response = client.post(f"{root}/s04/eda")
    assert first_eda_response.status_code == 200, first_eda_response.text
    assert first_eda_response.json()["distributions"][0]["mean"] == round(statistics.fmean(first["measure"]), 4)
    first_preview = _compile_report(client, root)
    assert first_preview["study_scope"]["study_rows"] == len(first)
    first_summary = first_preview["table_previews"]["Dataset_Summary_Statistics"]["preview"]
    first_measure = next(row for row in first_summary if row["Column"] == "measure")
    assert first_measure["Mean"] == round(statistics.fmean(first["measure"]), 4)

    # Replace, rather than clear, the active data under the same identity/session key.
    _upload(client, root, "second_dataset", second)
    state = get_session_state(wb._sid(session_id, owner))
    assert state["uap_eda_report"] is None
    assert state["uap_report_payload"] is None
    assert "s04_eda" not in state.get("uap_studio_results", {})
    assert "s12_report" not in state.get("uap_studio_results", {})

    assert client.post(f"{root}/targets", json={"targets": ["outcome"]}).status_code == 200
    assert client.post(f"{root}/exclusions", json={"excluded_columns": ["private_payload"]}).status_code == 200
    second_eda_response = client.post(f"{root}/s04/eda")
    assert second_eda_response.status_code == 200, second_eda_response.text
    second_eda = second_eda_response.json()
    assert second_eda["n_rows_available"] == len(second)
    assert second_eda["n_rows_analyzed"] == len(second)
    assert second_eda["distributions"][0]["mean"] == round(statistics.fmean(second["measure"]), 4)

    second_preview = _compile_report(client, root)
    assert second_preview["study_scope"]["study_rows"] == len(second)
    assert second_preview["study_scope"]["study_columns"] == 2
    second_summary = second_preview["table_previews"]["Dataset_Summary_Statistics"]["preview"]
    second_measure = next(row for row in second_summary if row["Column"] == "measure")
    assert second_measure["Mean"] == round(statistics.fmean(second["measure"]), 4)
    assert "first-secret-" not in str(second_preview)
    assert "second-secret-" not in str(second_preview)

    json_export = client.get(f"{root}/s12/export/json")
    assert json_export.status_code == 200, json_export.text
    document = json_export.json()
    assert document["study_scope"] == second_preview["study_scope"]
    assert document["tables"]["Dataset_Summary_Statistics"] == second_summary
    assert document["tables"]["Active_Dataset_Sample"][0]["measure"] == second["measure"].iloc[0]
    assert "first-secret-" not in json_export.text
    assert "second-secret-" not in json_export.text

    xlsx_export = client.get(f"{root}/s12/export/xlsx")
    assert xlsx_export.status_code == 200, xlsx_export.text
    workbook = load_workbook(io.BytesIO(xlsx_export.content), read_only=True, data_only=True)
    stats_rows = list(workbook["Dataset_Summary_Statistics"].iter_rows(values_only=True))
    stats_columns = list(stats_rows[0])
    exported_measure = next(row for row in stats_rows[1:] if row[stats_columns.index("Column")] == "measure")
    assert float(exported_measure[stats_columns.index("Mean")]) == round(statistics.fmean(second["measure"]), 4)
    sample_rows = list(workbook["Active_Dataset_Sample"].iter_rows(values_only=True))
    assert float(sample_rows[1][0]) == second["measure"].iloc[0]
    assert all("first-secret-" not in str(row) and "second-secret-" not in str(row) for row in sample_rows)
    workbook.close()
