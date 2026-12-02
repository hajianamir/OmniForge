"""Wide datasets retain column types and retrospective drift retains cohort counts."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app


def test_typed_eda_caps_and_retrospective_cohort_accounting() -> None:
    rows = np.arange(42)
    frame = pd.DataFrame({f"x{j}": rows + j for j in range(13)})
    frame["site"] = np.where(rows % 2, "A", "B")
    frame["response"] = rows.astype(float)
    frame.loc[1, "response"] = np.nan
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        root = "/api/workbench"
        upload = client.post(f"{root}/s01/upload", files={"file": ("study.csv", frame.to_csv(index=False), "text/csv")})
        assert upload.status_code == 200, upload.text
        assert client.post(f"{root}/targets", json={"targets": ["response"]}).status_code == 200
        eda = client.post(f"{root}/s04/eda")
        assert eda.status_code == 200, eda.text
        summary = eda.json()
        assert [r["column"] for r in summary["categorical_distributions"]] == ["site"]
        assert len(summary["correlation_matrix"]["columns"]) == 12
        drift = client.post(f"{root}/s11/drift", json={"split_ratio": 0.5})
        assert drift.status_code == 200, drift.text
        report = drift.json()["drift_report"]
        cohorts = report["cohorts"]
        assert (cohorts["reference_rows"], cohorts["current_rows"], cohorts["excluded_nonfinite_rows"]) == (20, 21, 1)
        assert cohorts["outcomes"] == ["response"]
        assert len(cohorts["predictors"]) == 13
        assert {f["column"] for f in report["features"] if f["study_role"] == "outcome"} == {"response"}


def test_renamed_cleaning_columns_reconcile_forensic_and_active_scopes() -> None:
    frame = pd.DataFrame({"Signal Unit": [1, 2, 3, 4, 100, np.nan], "excluded": range(6), "target": range(6)})
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        root = "/api/workbench"
        uploaded = client.post(f"{root}/s01/upload", files={"file": ("clean.csv", frame.to_csv(index=False), "text/csv")})
        assert uploaded.status_code == 200, uploaded.text
        assert client.post(f"{root}/exclusions", json={"excluded_columns": ["excluded"]}).status_code == 200
        cleaned = client.post(f"{root}/s01/clean", json={
            "mode": "custom", "outlier_method": "iqr", "handle_outliers": "nan", "standardize_column_names": True,
        })
        assert cleaned.status_code == 200, cleaned.text
        assert cleaned.json()["cleaning_report"]["outlier_policy"]["parameters"] == {"multiplier": 1.5}
        audited = client.post(f"{root}/s01/advanced_audit")
        assert audited.status_code == 200, audited.text
        payload = audited.json()
        assert payload["audit_scope"]["distortion_raw_sources"]["signal_unit"] == "Signal Unit"
        assert "excluded" in payload["audit_scope"]["mahalanobis_columns"]
        diff = payload["cleaning_distortion"]["per_column"]
        assert "excluded" not in diff
        result = diff["signal_unit"]
        assert (result["raw_finite_rows"], result["cleaned_finite_rows"]) == (5, 6)
        assert np.isclose(result["ks_stat"], 4 / 6 - 2 / 5)
        assert np.isclose(result["median_shift"], -0.5)
