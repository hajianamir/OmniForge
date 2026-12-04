"""Check genuine BIFF8 and OOXML workbook handling across SDK and Workbench."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.data.connectors import list_excel_sheets, read_excel_sheet
from omniforge.data.ingestion import DataIngestionEngine


@pytest.fixture(params=("xls", "xlsx"))
def workbook_path(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    if request.param == "xls":
        path = Path(__file__).resolve().parents[1] / "fixtures" / "legacy_readings.xls"
        assert path.read_bytes().startswith(bytes.fromhex("d0cf11e0a1b11ae1"))
        return path
    workbook = Workbook()
    workbook.remove(workbook.active)
    for label, reading in [("North", ("N-01", 7.25, datetime(2025, 1, 2))), ("South", ("S-02", 12.5, datetime(2025, 2, 3)))]:
        sheet = workbook.create_sheet(label)
        sheet.append(["Asset", "Reading", "Observed on"])
        sheet.append(reading)
    path = tmp_path / "readings.xlsx"
    workbook.save(path)
    return path


def test_workbook_sheet_discovery_and_values_in_sdk_and_connectors(workbook_path: Path) -> None:
    engine = DataIngestionEngine(optimize_dtypes=False)
    raw = workbook_path.read_bytes()
    assert engine.list_excel_sheets(workbook_path) == list_excel_sheets(raw) == ["North", "South"]
    expected = [["S-02", 12.5, pd.Timestamp("2025-02-03")]]
    single = engine.ingest(workbook_path, sheet_name="South").data
    assert single.values.tolist() == expected
    assert read_excel_sheet(raw, "South").values.tolist() == expected
    combined = engine.ingest_excel_sheets(io.BytesIO(raw), combine_mode="concat").data
    assert combined[["Asset", "Reading", "_source_sheet"]].values.tolist() == [["N-01", 7.25, "North"], ["S-02", 12.5, "South"]]


def test_workbench_inspects_and_uploads_the_selected_workbook_sheet(workbook_path: Path) -> None:
    raw = workbook_path.read_bytes()
    headers = {"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}
    files = {"file": (workbook_path.name, raw, "application/octet-stream")}
    with TestClient(create_app(), headers=headers) as client:
        inspected = client.post("/api/workbench/s01/excel-sheets", files=files)
        assert inspected.status_code == 200, inspected.text
        assert inspected.json()["sheets"] == ["North", "South"]
        uploaded = client.post("/api/workbench/s01/upload", files=files, data={"sheet_name": "South"})
        assert uploaded.status_code == 200, uploaded.text
        assert uploaded.json()["state"]["n_rows"] == 1
        grid = client.get("/api/workbench/s01/grid")
        assert grid.status_code == 200, grid.text
        assert "S-02" in grid.text and "N-01" not in grid.text
