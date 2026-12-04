"""Opt-in rare-category grouping follows Studio 01's training scope."""

import pickle
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.workbench import _sid
from omniforge.core.types import Principal
from omniforge.data.cleaning import CleaningConfig, DataCleaner
from omniforge.ui.state import get_session_state


def test_sdk_groups_rare_and_unseen_but_preserves_missing_and_literal_bucket() -> None:
    train_levels = ["common"] * 90 + ["__OTHER__"] * 7 + ["rare"] * 3 + [None]
    train = pd.DataFrame({
        "kind": pd.Categorical(train_levels, categories=["common", "__OTHER__", "__OTHER__2", "rare"]),
        "protected": train_levels,
    })
    incoming = pd.DataFrame({"kind": pd.Categorical(["common", "rare", "new", "__OTHER__", None]),
                             "protected": ["other"] * 5})
    cleaner = DataCleaner(CleaningConfig(
        rare_category_threshold=0.07, infer_types=False, clean_strings=False, standardize_missing_tokens=False,
        drop_exact_duplicates=False, categorical_imputation="none", outlier_method="none",
        exclude_columns=["protected"],
    )).fit(train)
    transformed, report = cleaner.transform(incoming)
    assert transformed.kind.iloc[:4].tolist() == ["common", "__OTHER__3", "__OTHER__3", "__OTHER__"]
    assert pd.isna(transformed.kind.iloc[4])
    assert transformed.protected.tolist() == incoming.protected.tolist()
    converted = report.rare_category_grouping["kind"]
    assert converted.bucket == "__OTHER__3"
    assert converted.training_observed_rows == 100 and converted.training_rare_levels == 1
    assert converted.grouped_rows == 2 and converted.unseen_rows == 1


def test_sdk_default_and_serialized_legacy_state_preserve_output() -> None:
    frame = pd.DataFrame({"kind": ["usual", "usual", "unique", None]})
    config = CleaningConfig(outlier_method="none", drop_exact_duplicates=False, categorical_imputation="none")
    cleaner = DataCleaner(config).fit(frame)
    expected, report = cleaner.transform(frame)
    assert expected.kind.iloc[:3].tolist() == frame.kind.iloc[:3].tolist()
    assert not report.rare_category_grouping

    # Old artifacts have no fitted bucket mappings, including artifacts that saved the inert threshold.
    del cleaner._state.rare_category_rules
    cleaner.config.rare_category_threshold = 0.5
    archived = pickle.loads(pickle.dumps(cleaner))
    actual, result = archived.transform(frame)
    pd.testing.assert_frame_equal(expected, actual)
    assert not result.rare_category_grouping


def test_studio01_grouping_uses_locked_training_only_and_discloses_counts() -> None:
    count = 100
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=count, freq="D"),
        "kind": ["common"] * 70 + ["rare"] * 8 + ["reserved"] * 2 + ["rare"] * 17 + ["new"] * 3,
        "target": np.arange(count, dtype=float),
    })
    base = "/api/workbench"
    sid = uuid4().hex
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": sid}) as client:
        upload = client.post(f"{base}/s01/upload", files={"file": ("categories.csv", frame.to_csv(index=False), "text/csv")})
        assert upload.status_code == 200, upload.text
        lock = client.post(f"{base}/split-lock", json={
            "strategy": "time_series", "time_col": "timestamp", "target_col": "target", "test_size": 0.2, "gap": 2,
        })
        assert lock.status_code == 200, lock.text
        options = {"mode": "custom", "outlier_method": "none", "drop_duplicates": False}
        default = client.post(f"{base}/s01/clean", json={**options, "preview_only": True})
        assert default.status_code == 200, default.text
        assert not default.json()["cleaning_report"]["rare_category_grouping"]
        options["rare_category_threshold"] = 0.2
        preview = client.post(f"{base}/s01/clean", json={**options, "preview_only": True})
        assert preview.status_code == 200, preview.text
        committed = client.post(f"{base}/s01/clean", json=options)
        assert committed.status_code == 200, committed.text
        report = committed.json()["cleaning_report"]
        assert report == preview.json()["cleaning_report"]
        assert report["cleaning_fit_scope"] == "locked_training_rows"
        assert report["rare_category_grouping"]["kind"] == {
            "threshold": 0.2, "bucket": "__OTHER__", "training_observed_rows": 78,
            "training_rare_levels": 1, "grouped_rows": 28, "unseen_rows": 3,
        }
        principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id="default-tenant")
        output = get_session_state(_sid(sid, principal))["uap_df"]
        assert output.kind.iloc[78:80].tolist() == ["reserved", "reserved"]
        assert output.kind.iloc[80:].eq("__OTHER__").all()
