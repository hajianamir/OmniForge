"""Split recombination preserves row order with bounded membership work."""

from __future__ import annotations

import builtins
from collections.abc import Iterable
from typing import Any

import pandas as pd
import pytest

from omniforge.ui import state


@pytest.mark.parametrize("index", [
    pd.Index([90, 30, 60, 20, 50]),
    pd.Index(["z", "c", "d", "a", "f"]),
    pd.date_range("2025-01-01", periods=5, tz="UTC"),
])
def test_recombination_restores_order_and_keeps_extra_rows(index: pd.Index) -> None:
    frame = pd.DataFrame({"x": range(5)}, index=index)
    # Simulate a removed observation, shuffled partitions, and a row outside
    # the supplied canonical index. The latter must be appended unchanged.
    train, test = frame.iloc[[4, 0]], frame.iloc[[2, 3]]
    original = frame.index[:4]
    combined = state.recombine_split_frames(train, test, original)
    pd.testing.assert_frame_equal(combined, frame.iloc[[0, 2, 3, 4]])
    pd.testing.assert_frame_equal(train, frame.iloc[[4, 0]])
    pd.testing.assert_frame_equal(test, frame.iloc[[2, 3]])


def test_recombination_empty_partitions() -> None:
    frame = pd.DataFrame({"x": pd.Series(dtype=float)})
    pd.testing.assert_frame_equal(state.recombine_split_frames(frame, frame, frame.index), frame)


def test_recombination_membership_construction_is_linear(monkeypatch: pytest.MonkeyPatch) -> None:
    traversed = 0

    def counted_set(values: Iterable[Any] = ()) -> set[Any]:
        nonlocal traversed
        materialized = list(values)
        traversed += len(materialized)
        return builtins.set(materialized)

    monkeypatch.setattr(state, "set", counted_set, raising=False)
    frame = pd.DataFrame({"x": range(512)})
    combined = state.recombine_split_frames(frame.iloc[::2], frame.iloc[1::2], frame.index)
    pd.testing.assert_frame_equal(combined, frame)
    assert traversed <= 2 * len(frame)
