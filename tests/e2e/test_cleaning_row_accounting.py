"""Cleaning deletion evidence must stay correct without quadratic index scans."""

from __future__ import annotations

import builtins
from uuid import uuid4

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api import workbench
from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("drop_duplicates", [False, True])
def test_cleaning_row_audit_and_linear_membership_work(
    monkeypatch: pytest.MonkeyPatch, preview: bool, drop_duplicates: bool,
) -> None:
    frame = pd.DataFrame({"value": [*range(256), *range(256)]})
    headers = {"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}
    with TestClient(create_app(), headers=headers) as client:
        uploaded = client.post(
            "/api/workbench/s01/upload",
            files={"file": ("duplicates.csv", frame.to_csv(index=False), "text/csv")},
        )
        assert uploaded.status_code == 200, uploaded.text
        index_items_scanned = 0

        def counted_set(values: object = ()) -> set:
            nonlocal index_items_scanned
            if isinstance(values, pd.Index):
                index_items_scanned += len(values)
            return builtins.set(values)

        # Count actual index traversal in the handler, avoiding wall-clock assertions
        # that depend on runner load. Rebuilding the set per row exceeds this bound.
        monkeypatch.setattr(workbench, "set", counted_set, raising=False)
        response = client.post("/api/workbench/s01/clean", json={
            "mode": "custom", "infer_types": False, "drop_duplicates": drop_duplicates,
            "handle_outliers": "none", "drop_constant_columns": False, "preview_only": preview,
        })
        assert response.status_code == 200, response.text
        result = response.json()
        removed = 256 if drop_duplicates else 0
        assert result["rows_removed"] == removed
        assert result["cleaning_report"]["rows_after"] == len(frame) - removed
        assert index_items_scanned <= 2 * len(frame)
        audit = client.get("/api/workbench/s01/deleted-audit").json()
        assert audit["total_deleted"] == (0 if preview else removed)
        assert result["state"]["n_rows"] == len(frame) - (0 if preview else removed)
        if drop_duplicates:
            assert result["cleaning_report"]["exact_duplicates_removed"] == removed
            assert result["cleaning_report"]["deleted_records"][0]["row_index"] == "256"
        if drop_duplicates and not preview:
            assert audit["log"][0]["rows_removed"] == removed
            assert client.post("/api/workbench/s01/undo").json()["undone"]
            assert client.get("/api/workbench/state").json()["n_rows"] == len(frame)
