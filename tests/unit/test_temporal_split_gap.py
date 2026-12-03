"""Contracts for exact temporal gaps across split, CV and saved Split Locks."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.core.exceptions import DataValidationError
from omniforge.data.splitting import LeakageSafeSplitter, SplitConfig
from omniforge.ui.state import get_active_split_frames, lock_leakage_safe_split, update_active_dataset


def test_numeric_temporal_split_preserves_both_requested_gaps() -> None:
    chronological = np.arange(28)
    frame = pd.DataFrame({"time": chronological / 100.0, "target": chronological}).sample(frac=1, random_state=18)
    splitter = LeakageSafeSplitter(SplitConfig(strategy="time_series", time_col="time", val_size=0.25, gap=3))

    split = splitter.split(frame)

    assert split.val_df is not None
    assert split.train_df["target"].tolist() == list(range(11))
    assert split.val_df["target"].tolist() == list(range(14, 19))
    assert split.test_df["target"].tolist() == list(range(22, 28))
    assert split.audit_report is not None and split.audit_report.passed
    gap_check = next(check for check in split.audit_report.checks if check["check"] == "Temporal Gap")
    assert gap_check["requested_gap"] == 3
    assert gap_check["observed_gaps"] == [3, 3]


@pytest.mark.parametrize("gap, val_size", [(9, 0.0), (4, 0.30)])
def test_temporal_split_rejects_infeasible_gap_or_validation(gap: int, val_size: float) -> None:
    with pytest.raises(DataValidationError, match="requested temporal gap"):
        LeakageSafeSplitter(SplitConfig(strategy="time_series", gap=gap, val_size=val_size)).split(
            pd.DataFrame({"x": np.arange(10)}),
        )


def test_temporal_cv_retains_exact_gap_and_maps_chronological_positions() -> None:
    frame = (
        pd.DataFrame({"time": pd.date_range("2026-01-01", periods=20), "rank": np.arange(20)})
        .sample(frac=1, random_state=9)
        .reset_index(drop=True)
    )
    splitter = LeakageSafeSplitter(SplitConfig(strategy="time_series", time_col="time", gap=6, cv_folds=2))
    cv, groups = splitter.build_cv_splitter(frame, frame["rank"], is_classification=False)

    folds = list(cv.split(frame, frame["rank"], groups))
    assert len(folds) == 2
    for train, evaluation in folds:
        ranks = frame["rank"]
        assert ranks.iloc[evaluation].min() - ranks.iloc[train].max() - 1 == 6

    impossible = LeakageSafeSplitter(SplitConfig(strategy="time_series", time_col="time", gap=7, cv_folds=2))
    with pytest.raises(DataValidationError, match="requested temporal gap"):
        impossible.build_cv_splitter(frame, frame["rank"], is_classification=False)


def test_legacy_temporal_lock_is_revalidated_when_read() -> None:
    frame = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=10), "x": np.arange(10)})
    state = {"uap_split_lock": {
        "active": True, "strategy": "time_series", "time_col": "time", "gap": 3,
        "train_indices": list(range(6)), "test_indices": [8, 9],
    }}
    with pytest.raises(DataValidationError, match="temporal gap"):
        get_active_split_frames(state, frame)


def test_temporal_lock_realign_invalidates_when_gap_rows_are_removed() -> None:
    frame = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=20), "x": np.arange(20)})
    state = {"uap_df": frame}
    lock_leakage_safe_split(state, frame, strategy="time_series", time_col="time", gap=3)

    update_active_dataset(state, frame.drop(index=14), "Cleaning", "Remove one gap row", row_index_preserved=True)

    assert state["uap_split_lock"]["audit_report"]["passed"] is False


def test_workbench_refuses_infeasible_temporal_lock_without_replacing_previous() -> None:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        csv = "clock,x\n" + "".join(f"{i / 10},{i}\n" for i in range(12))
        uploaded = client.post("/api/workbench/s01/upload", files={"file": ("time.csv", csv, "text/csv")})
        assert uploaded.status_code == 200, uploaded.text
        req = {"strategy": "time_series", "time_col": "clock"}
        accepted = client.post("/api/workbench/split-lock", json={**req, "gap": 2})
        assert accepted.status_code == 200, accepted.text
        assert accepted.json()["split_lock"]["n_train"] == 8
        rejected = client.post("/api/workbench/split-lock", json={**req, "gap": 20})
        assert rejected.status_code == 400, rejected.text
        rejected_short = client.post("/api/workbench/split-lock", json={**req, "gap": 6})
        assert rejected_short.status_code == 400, rejected_short.text
        state = client.get("/api/workbench/state")
        assert state.status_code == 200, state.text
        assert state.json()["split_lock"]["gap"] == 2


def test_scoped_projection_keeps_clock_out_of_features_and_preserves_the_lock() -> None:
    frame = pd.DataFrame({"clock": list(reversed(range(20))), "value": range(20)})
    state = {"uap_df": frame}
    lock = lock_leakage_safe_split(state, frame, strategy="time_series", time_col="clock", gap=3)
    train, test, _ = get_active_split_frames(state, frame[["value"]])
    assert test is not None
    assert train.columns.tolist() == test.columns.tolist() == ["value"]
    assert train.index.tolist() == lock["train_indices"]
    assert test.index.tolist() == lock["test_indices"]



def test_temporal_cv_never_splits_equal_numeric_clocks() -> None:
    frame = pd.DataFrame({"clock": np.repeat(np.arange(12), 5), "row": np.arange(60)})
    splitter = LeakageSafeSplitter(SplitConfig(strategy="time_series", time_col="clock", gap=3, cv_folds=3))
    cv, groups = splitter.build_cv_splitter(frame, frame["row"], is_classification=False)
    folds = list(cv.split(frame, frame["row"], groups))
    assert len(folds) == 3
    for train, test in folds:
        assert frame["clock"].iloc[train].max() < frame["clock"].iloc[test].min()
        assert test.min() - train.max() - 1 >= 3
        assert len(test) % 5 == len(train) % 5 == 0
