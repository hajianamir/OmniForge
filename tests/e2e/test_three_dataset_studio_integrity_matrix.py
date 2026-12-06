"""Three distinct end-to-end datasets exercise split, analysis, report, and export contracts.

This is an audit matrix rather than a synthetic performance benchmark: each case has an
independent Python-statistics oracle and a method-specific partition invariant.
"""

from __future__ import annotations

import io
import statistics
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from omniforge.api import workbench as wb
from omniforge.api.auth import jwt_manager
from omniforge.api.main import create_app
from omniforge.core.types import Principal
from omniforge.ui.state import get_session_state

_N = 60


def _dataset(case: str) -> pd.DataFrame:
    position = np.arange(_N, dtype=int)
    outcome = (position % 2).astype(int)
    if case == "stratified":
        frame = pd.DataFrame(
            {
                "row_id": [f"strat-{i:03d}" for i in position],
                "measure": 2.5 + position / 7 + (position % 4) ** 2,
                "outcome": outcome,
            }
        )
    elif case == "grouped":
        frame = pd.DataFrame(
            {
                "row_id": [f"group-{i:03d}" for i in position],
                "group": np.repeat([f"site-{i:02d}" for i in range(12)], 5),
                "measure": (position % 5) ** 2 + (position // 5) * 1.75,
                "outcome": outcome,
            }
        )
        frame.loc[7, "measure"] = np.nan
    elif case == "chronological":
        frame = pd.DataFrame(
            {
                "row_id": [f"time-{i:03d}" for i in position],
                "observed_at": pd.date_range("2025-01-01", periods=_N, freq="D").astype(str),
                "measure": 11 + position / 10 + np.sin(position / 4),
                "outcome": 4 + position * 0.125,
            }
        )
    else:  # pragma: no cover - all cases are declared in the parameter table
        raise AssertionError(f"Unknown audit dataset {case!r}")
    frame["private_note"] = [f"private-{case}-{i}" for i in position]
    return frame


_CASES = [
    pytest.param("stratified", "stratified", {}, 422, id="balanced-stratified-data"),
    pytest.param("grouped", "group", {"group_col": "group"}, 400, id="clustered-group-data"),
    pytest.param(
        "chronological", "time_series", {"time_col": "observed_at", "gap": 2}, 400,
        id="chronological-data-with-embargo",
    ),
]


@pytest.mark.parametrize(("case", "strategy", "split_options", "invalid_status"), _CASES)
def test_three_dataset_split_analysis_report_and_export_integrity(
    case: str,
    strategy: str,
    split_options: dict[str, object],
    invalid_status: int,
) -> None:
    """Run a different dataset/design each time and compare outputs to independent oracles."""
    frame = _dataset(case)
    session_id = f"three-dataset-audit-{case}-{uuid4().hex}"
    owner = Principal(subject=f"audit-owner-{case}", roles=["admin"], tenant_id=f"audit-tenant-{case}")
    headers = {
        "Authorization": f"Bearer {jwt_manager.create_token(owner)}",
        "X-Session-ID": session_id,
    }
    client = TestClient(create_app(), headers=headers)
    root = "/api/workbench"

    # Error/unavailable contract: an analysis with no source data fails clearly, not as an empty
    # success or a fabricated zero-valued report.
    unavailable = client.post(f"{root}/s04/eda")
    assert unavailable.status_code == 400, unavailable.text
    assert "No active dataset" in unavailable.text

    uploaded = client.post(
        f"{root}/s01/upload",
        files={"file": (f"{case}.csv", frame.to_csv(index=False), "text/csv")},
    )
    assert uploaded.status_code == 200, uploaded.text
    target = client.post(f"{root}/targets", json={"targets": ["outcome"]})
    assert target.status_code == 200, target.text
    excluded = client.post(
        f"{root}/exclusions",
        json={"excluded_columns": ["private_note"]},
    )
    assert excluded.status_code == 200, excluded.text

    # The invalid control must fail without leaving behind a partial lock.
    if strategy == "stratified":
        bad_request = {"strategy": strategy, "test_size": 0.9, "target_col": "outcome"}
    elif strategy == "group":
        bad_request = {"strategy": strategy, "group_col": "missing_group", "target_col": "outcome"}
    else:
        bad_request = {"strategy": strategy, "time_col": "missing_clock", "target_col": "outcome"}
    rejected = client.post(f"{root}/split-lock", json=bad_request)
    assert rejected.status_code == invalid_status, rejected.text
    state = get_session_state(wb._sid(session_id, owner))
    assert state.get("uap_split_lock") is None

    request = {"strategy": strategy, "test_size": 0.25, "cv_folds": 3, "target_col": "outcome", **split_options}
    locked = client.post(f"{root}/split-lock", json=request)
    assert locked.status_code == 200, locked.text
    lock = locked.json()["split_lock"]
    assert lock["strategy"] == strategy
    assert lock["audit_report"]["passed"] is True
    train_positions = set(lock["train_indices"])
    test_positions = set(lock["test_indices"])
    assert train_positions.isdisjoint(test_positions)
    assert train_positions | test_positions <= set(range(len(frame)))

    if strategy == "group":
        train_groups = set(frame.iloc[sorted(train_positions)]["group"])
        test_groups = set(frame.iloc[sorted(test_positions)]["group"])
        assert train_groups.isdisjoint(test_groups)
        assert train_positions | test_positions == set(range(len(frame)))
    elif strategy == "time_series":
        omitted = set(range(len(frame))) - train_positions - test_positions
        assert len(omitted) == 2  # exact two-row embargo configured above
        train_last = frame.iloc[sorted(train_positions)]["observed_at"].max()
        omitted_first = frame.iloc[sorted(omitted)]["observed_at"].min()
        test_first = frame.iloc[sorted(test_positions)]["observed_at"].min()
        assert train_last < omitted_first < test_first
    else:
        assert train_positions | test_positions == set(range(len(frame)))
        train_rate = float(frame.iloc[sorted(train_positions)]["outcome"].mean())
        test_rate = float(frame.iloc[sorted(test_positions)]["outcome"].mean())
        assert abs(train_rate - test_rate) <= 1 / len(test_positions)

    # Studio 04: independent standard-library oracles for mean and population SD, plus explicit
    # source/sample accounting. Missing values in the group fixture are excluded only from stats.
    eda_response = client.post(f"{root}/s04/eda")
    assert eda_response.status_code == 200, eda_response.text
    eda = eda_response.json()
    # Pin the API fields consumed by the Studio 04 frontend (EDAResponse / StudiosPart1).
    assert {"n_rows_available", "n_rows_analyzed", "row_cap", "sampled", "distributions"} <= set(eda)
    assert eda["n_rows_available"] == len(frame)
    assert eda["n_rows_analyzed"] == len(frame)
    assert eda["sampled"] is False
    assert eda["row_cap"] == 25_000
    measure_rows = {item["column"]: item for item in eda["distributions"]}
    assert {"column", "mean", "std", "min", "max", "bins"} <= set(measure_rows["measure"])
    assert sum(int(bin_row["count"]) for bin_row in measure_rows["measure"]["bins"]) == frame["measure"].notna().sum()
    finite_measure = [float(value) for value in frame["measure"].dropna().tolist()]
    assert measure_rows["measure"]["mean"] == round(statistics.fmean(finite_measure), 4)
    assert measure_rows["measure"]["std"] == round(statistics.pstdev(finite_measure), 4)

    # Studio 12: report preview and JSON/XLSX exports must agree on the same excluded-column
    # projection and the same descriptive statistics, not silently return a cached prior dataset.
    compiled = client.post(
        f"{root}/s12/compile",
        json={"selected_sections": [], "include_dataset_appendix": True, "include_tables": True, "include_charts": False},
    )
    assert compiled.status_code == 200, compiled.text
    preview = compiled.json()
    assert preview["study_scope"]["study_rows"] == len(frame)
    assert preview["study_scope"]["study_columns"] == len(frame.columns) - 1
    preview_table = preview["table_previews"]["Dataset_Summary_Statistics"]["preview"]
    sample_preview = preview["table_previews"]["Active_Dataset_Sample"]["preview"]
    assert all("private_note" not in row for row in sample_preview)
    assert all(not any(str(value).startswith("private-") for value in row.values()) for row in sample_preview)
    measure_summary = next(row for row in preview_table if row["Column"] == "measure")
    assert measure_summary["Mean"] == round(statistics.fmean(finite_measure), 4)
    expected_sample_sd = statistics.stdev(finite_measure)
    assert measure_summary["Std"] == round(expected_sample_sd, 4)

    json_export = client.get(f"{root}/s12/export/json")
    assert json_export.status_code == 200, json_export.text
    report_document = json_export.json()
    assert report_document["study_scope"] == preview["study_scope"]
    assert report_document["tables"]["Dataset_Summary_Statistics"] == preview_table
    assert all("private_note" not in row for row in report_document["tables"]["Active_Dataset_Sample"])
    assert all(
        not any(str(value).startswith("private-") for value in row.values())
        for row in report_document["tables"]["Active_Dataset_Sample"]
    )

    xlsx_export = client.get(f"{root}/s12/export/xlsx")
    assert xlsx_export.status_code == 200, xlsx_export.text
    workbook = load_workbook(io.BytesIO(xlsx_export.content), read_only=True, data_only=True)
    worksheet = workbook["Dataset_Summary_Statistics"]
    rows = list(worksheet.iter_rows(values_only=True))
    columns = list(rows[0])
    exported_measure = next(row for row in rows[1:] if row[columns.index("Column")] == "measure")
    assert float(exported_measure[columns.index("Mean")]) == pytest.approx(statistics.fmean(finite_measure), abs=5e-5)
    assert float(exported_measure[columns.index("Std")]) == pytest.approx(expected_sample_sd, abs=5e-5)
    assert all("private_note" not in str(row) for row in rows)
    sample_sheet_rows = list(workbook["Active_Dataset_Sample"].iter_rows(values_only=True))
    sample_headers = list(sample_sheet_rows[0])
    assert "private_note" not in sample_headers
    assert all(not any(str(value).startswith("private-") for value in row) for row in sample_sheet_rows[1:])
    workbook.close()

    # Reusing the visible session ID under another tenant cannot read the source or its cached
    # analysis/report artifacts, even after the owner's full cross-studio workflow completed.
    other_tenant = Principal(subject=f"other-audit-user-{case}", roles=["admin"], tenant_id=f"other-tenant-{case}")
    isolated_headers = {
        "Authorization": f"Bearer {jwt_manager.create_token(other_tenant)}",
        "X-Session-ID": session_id,
    }
    isolated = TestClient(create_app(), headers=isolated_headers)
    isolated_state = isolated.get(f"{root}/state")
    assert isolated_state.status_code == 200, isolated_state.text
    assert isolated_state.json()["has_dataset"] is False
    no_data = isolated.post(f"{root}/s04/eda")
    assert no_data.status_code == 400, no_data.text
    assert "No active dataset" in no_data.text
    no_report = isolated.get(f"{root}/s12/export/json")
    assert no_report.status_code == 400, no_report.text
    assert "private-" not in no_report.text
