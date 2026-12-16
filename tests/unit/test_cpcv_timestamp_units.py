from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omniforge.core.exceptions import EvaluationError
from omniforge.data.cpcv import iter_cpcv_splits


def splits(frame, ends):
    return list(iter_cpcv_splits(frame, n_splits=4, n_test_groups=1,
                                purge_gap=0, post_buffer=0, eval_times=ends, include_empty=True))


@pytest.mark.parametrize("start_unit,end_unit", [("us", "ns"), ("ns", "us"), ("ns", "ns")])
def test_timestamp_units_match_independent_interval_oracle(start_unit, end_unit):
    clock = pd.date_range("2025-01-01", periods=20)
    frame = pd.DataFrame({"x": np.arange(20)}, index=clock.as_unit(start_unit))
    ends = (clock + pd.Timedelta(days=2)).as_unit(end_unit)
    for train, test in splits(frame, ends):
        expected = [i for i in range(20) if i not in test and
                    not (clock[i] <= clock[test[-1]] + pd.Timedelta(days=2)
                         and clock[i] + pd.Timedelta(days=2) >= clock[test[0]])]
        assert train.tolist() == expected


def test_nanosecond_resolution_is_preserved():
    clock = pd.date_range("2025-01-01", periods=20, freq="ns")
    frame = pd.DataFrame({"x": range(20)}, index=clock)
    for train, test in splits(frame, clock):
        assert train.tolist() == [i for i in range(20) if i not in test]


@pytest.mark.parametrize("invalid", ["nat", "missing_start", "reversed"])
def test_invalid_datetime_intervals_are_rejected(invalid):
    clock = pd.date_range("2025-01-01", periods=20)
    frame = pd.DataFrame({"x": range(20)}, index=clock)
    ends = pd.Series(clock)
    if invalid == "nat":
        ends.iloc[0] = pd.NaT
    elif invalid == "missing_start":
        frame = frame.reset_index(drop=True)
    else:
        ends = ends - pd.Timedelta(days=1)
    with pytest.raises(EvaluationError):
        splits(frame, ends)
