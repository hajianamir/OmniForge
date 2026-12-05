"""Independent prefix oracle for the sequential experiment ledger."""

from __future__ import annotations

from contextlib import closing
from itertools import takewhile
from pathlib import Path
from sqlite3 import IntegrityError, connect
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from omniforge.core.exceptions import DataValidationError
from omniforge.experiments import ExperimentDesign, ExperimentLedger, SequentialMonitoringPlan
from omniforge.experiments.ledger import ExperimentStorageError

_DESIGN = ExperimentDesign("prefix-check", (("control", 1), ("variant", 1)))
_KEY = bytes(range(32))


@settings(max_examples=45, derandomize=True, deadline=None)
@given(st.lists(st.one_of(st.none(), st.integers(min_value=0, max_value=1)), max_size=9), st.integers(1, 9))
def test_assignment_prefix_matches_independent_queue_oracle(outcomes: list[int | None], limit: int) -> None:
    plan = SequentialMonitoringPlan("control", "confidence_sequence", limit, 0.05)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "ledger.db"
        ledger = ExperimentLedger(path, _DESIGN, key=_KEY, monitoring=plan)
        refs: list[str] = []
        for i in range(100):
            if len(refs) == len(outcomes):
                break
            ref = f"unit-{i}"
            if ledger.assign(ref).arm == "control":
                refs.append(ref)
            else:
                ledger.record_outcome(ref, 1)
        assert len(refs) == len(outcomes)
        for ref, value in reversed(list(zip(refs, outcomes, strict=True))):
            if value is not None:
                ledger.record_outcome(ref, value)
        reopened = ExperimentLedger(path, _DESIGN, key=_KEY, create=False)
        prefix = reopened.monitoring_prefix()
        assert prefix is not None
        expected = tuple(takewhile(lambda value: value is not None, outcomes[:limit]))
        assert prefix.outcomes == expected
        if len(expected) == limit:
            expected_state = "trial_limit_reached"
        elif len(expected) < len(outcomes):
            expected_state = "blocked_by_missing_outcome"
        else:
            expected_state = "accepting"
        assert prefix.state == expected_state
        assert prefix.plan == plan


def test_plan_storage_is_immutable_and_malformed_data_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "ledger.db"
    plan = SequentialMonitoringPlan("control", "sprt", 20, 0.05, 0.2, 0.3, 0.4)
    ledger = ExperimentLedger(path, _DESIGN, key=_KEY, monitoring=plan)
    with closing(connect(path)) as db, db:
        with pytest.raises(IntegrityError, match="immutable"):
            db.execute("UPDATE experiment_monitoring SET plan = '{}' WHERE experiment_id = ?", (_DESIGN.experiment_id,))
        with pytest.raises(IntegrityError, match="immutable"):
            db.execute("DELETE FROM experiment_monitoring WHERE experiment_id = ?", (_DESIGN.experiment_id,))
        db.execute("DROP TRIGGER experiment_monitoring_no_update")
        db.execute("UPDATE experiment_monitoring SET plan = '{}' WHERE experiment_id = ?", (_DESIGN.experiment_id,))
    with pytest.raises(ExperimentStorageError, match="monitoring plan"):
        ledger.monitoring_prefix()


def test_sdk_rejects_unregistered_monitoring_arm_without_creating_a_database(tmp_path: Path) -> None:
    path = tmp_path / "ledger.db"
    plan = SequentialMonitoringPlan("unallocated", "confidence_sequence", 20, 0.05)
    with pytest.raises(DataValidationError, match="arm in a new design"):
        ExperimentLedger(path, _DESIGN, key=_KEY, monitoring=plan)
    assert not path.exists()
