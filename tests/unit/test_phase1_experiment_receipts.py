"""Independent receipts-to-counts oracle and SQLite report publication tests."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from uuid import UUID

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from omniforge.experiments import (
    ArmSummary,
    ExperimentDesign,
    ExperimentLedger,
    ExperimentSummarySnapshot,
    SequentialMonitoringPlan,
    SequentialMonitoringPrefix,
    assign_arm,
)
from omniforge.experiments import ledger as ledger_module
from omniforge.experiments.cuped import CupedPlan, CupedRegistration, HistoricalPair
from omniforge.experiments.ledger import ExperimentStorageError

KEY = b"summary-receipt-fixture-not-a-production-key"
DESIGN = ExperimentDesign("receipt-study", (("first", 2), ("second", 1)))
START = datetime(2020, 1, 1, tzinfo=UTC)
STAMP = START.isoformat(timespec="microseconds")


def _unit(index: int) -> str:
    return str(UUID(int=index, version=4))


def _registration() -> CupedRegistration:
    return CupedRegistration("prior measure", START, 4, 0.95,
                             tuple(HistoricalPair(_unit(i), float(i), int(i > 2)) for i in range(1, 5)))


@given(st.lists(st.tuples(st.integers(1, 8), st.one_of(st.none(), st.integers(0, 1))), min_size=1, max_size=24))
@settings(max_examples=36, deadline=None, derandomize=True)
def test_ledger_counts_match_unit_receipt_oracle(schedule: list[tuple[int, int | None]]) -> None:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "ledger.db"
        ledger = ExperimentLedger(path, DESIGN, key=KEY)
        other = ExperimentLedger(path, replace(DESIGN, experiment_id="different-study"), key=KEY)
        reader = ExperimentLedger(path, DESIGN, key=KEY, create=False)
        assert reader.summary_snapshot() == ExperimentSummarySnapshot((ArmSummary("first", 0, 0, 0), ArmSummary("second", 0, 0, 0)), None)
        assigned: dict[int, str] = {}
        observed: dict[int, int] = {}
        for index, value in schedule:
            unit = _unit(index)
            event = ledger.assign(unit, assigned_at=START)
            assert assigned.setdefault(index, event.arm) == event.arm
            other.assign(unit, assigned_at=START)
            other.record_outcome(unit, 1, observed_at=START)
            if value is not None:
                saved = observed.setdefault(index, value)
                assert ledger.record_outcome(unit, saved, observed_at=START).value == saved
            expected = tuple(ArmSummary(arm, sum(a == arm for a in assigned.values()),
                                        sum(assigned[i] == arm for i in observed),
                                        sum(y for i, y in observed.items() if assigned[i] == arm))
                             for arm, _ in DESIGN.allocations)
            assert reader.summary_snapshot() == ExperimentSummarySnapshot(expected, None)
            assert reader.summary() == expected


@pytest.mark.parametrize("fault", ["arm", "orphan", "other-experiment", "time", "malformed-time", "invalid-date", "invalid-hour", "invalid-assigned-at", "sequence", "undeclared-arm", "value", "kind", "assignment-value"])
def test_invalid_receipt_is_not_aggregated(tmp_path: Path, fault: str) -> None:
    path = tmp_path / "ledger.db"
    ledger = ExperimentLedger(path, DESIGN, key=KEY)
    other = ExperimentLedger(path, replace(DESIGN, experiment_id="different-study"), key=KEY)
    assignment = ledger.assign(_unit(40), assigned_at=START)
    outside = other.assign(_unit(41), assigned_at=START)
    ledger.record_outcome(_unit(40), 1, observed_at=START)
    alternate = next(arm for arm, _ in DESIGN.allocations if arm != assignment.arm)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER experiment_events_no_update")
        db.execute("PRAGMA ignore_check_constraints = ON")
        sql, params = {
            "arm": ("arm=?", (alternate,)),
            "orphan": ("unit_token=?", ("absent",)),
            "other-experiment": ("unit_token=?,arm=?", (outside.unit_token, outside.arm)),
            "time": ("event_time=?", ((START - timedelta(microseconds=1)).isoformat(timespec="microseconds"),)),
            "malformed-time": ("event_time=?", ("unparseable",)),
            "invalid-date": ("event_time=?", ("2024-02-30T00:00:00.000000+00:00",)),
            "invalid-hour": ("event_time=?", ("2024-01-01T24:00:00.000000+00:00",)),
            "invalid-assigned-at": ("event_time=?", ("0000-01-01T00:00:00.000000+00:00",)),
            "sequence": ("sequence=0", ()),
            "undeclared-arm": ("arm='not-registered'", ()),
            "value": ("value=2", ()),
            "kind": ("kind='unknown'", ()),
            "assignment-value": ("value=1", ()),
        }[fault]
        kind = "assignment" if fault in {"assignment-value", "invalid-assigned-at"} else "outcome"
        if fault == "undeclared-arm":
            # Both receipts agree on the arm but it is not registered.
            db.execute("UPDATE experiment_events SET arm='not-registered' WHERE experiment_id=?", (DESIGN.experiment_id,))
        else:
            db.execute(f"UPDATE experiment_events SET {sql} WHERE experiment_id=? AND kind=?",
                       (*params, DESIGN.experiment_id, kind))
    with pytest.raises(ExperimentStorageError, match="receipts are inconsistent"):
        ledger.summary()
    with pytest.raises(ExperimentStorageError, match="receipts are inconsistent"):
        ledger.srm()
    assert sum(arm.assigned for arm in other.summary()) == 1


@pytest.mark.parametrize("when", [datetime.min.replace(tzinfo=UTC), datetime.max.replace(tzinfo=UTC),
                                  datetime(2024, 2, 29, 23, 59, 59, 999999, tzinfo=UTC)])
def test_canonical_utc_calendar_boundaries_remain_valid(tmp_path: Path, when: datetime) -> None:
    ledger = ExperimentLedger(tmp_path / "ledger.db", DESIGN, key=KEY)
    receipt = ledger.assign(_unit(40), assigned_at=when)
    ledger.record_outcome(_unit(40), 1, observed_at=when)
    assert ArmSummary(receipt.arm, 1, 1, 1) in ledger.summary_snapshot().arms


def test_summary_fails_if_validly_linked_receipts_exceed_cuped_horizon(tmp_path: Path) -> None:
    path = tmp_path / "ledger.db"
    ledger = ExperimentLedger(path, DESIGN, key=KEY, cuped=_registration())
    assert ledger.summary_snapshot().cuped_target == 4
    for i in range(50, 54):
        unit = _unit(i)
        ledger.capture_covariate(unit, 2.0)
        ledger.assign(unit)
        ledger.record_outcome(unit, i % 2)
    complete = ledger.summary_snapshot()
    assert sum(arm.assigned for arm in complete.arms) == complete.cuped_target == 4
    assert sum(arm.observed for arm in complete.arms) == 4
    assert sum(arm.successes for arm in complete.arms) == 2
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER experiment_cuped_assignment_requires_covariate")
        db.execute("INSERT INTO experiment_events(experiment_id,unit_token,arm,kind,event_time) VALUES (?,'fifth','first','assignment',?)",
                   (DESIGN.experiment_id, STAMP))
    with pytest.raises(ExperimentStorageError, match="exceeds the registered CUPED horizon"):
        ledger.summary_snapshot()


def test_summary_plan_and_counts_share_wal_snapshot_while_writer_commits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "ledger.db"
    writer = ExperimentLedger(path, DESIGN, key=KEY, cuped=_registration())
    reader = ExperimentLedger(path, DESIGN, key=KEY, create=False)
    unit = _unit(40)
    writer.capture_covariate(unit, 2.0)
    assignment = writer.assign(unit)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    original = ledger_module._cuped_plan
    ready, release = Event(), Event()

    def pause_after_plan(db: sqlite3.Connection, design: ExperimentDesign) -> tuple[CupedPlan, datetime] | None:
        plan = original(db, design)
        if not ready.is_set():
            ready.set()
            assert release.wait(timeout=10)
        return plan

    monkeypatch.setattr(ledger_module, "_cuped_plan", pause_after_plan)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(reader.summary_snapshot)
        try:
            assert ready.wait(timeout=10)
            writer.record_outcome(unit, 1)
        finally:
            release.set()
        past = future.result(timeout=10)
    now = reader.summary_snapshot()
    assert past.cuped_target == now.cuped_target == 4
    index = tuple(arm for arm, _ in DESIGN.allocations).index(assignment.arm)
    assert past.arms[index] == ArmSummary(assignment.arm, 1, 0, 0)
    assert now.arms[index] == ArmSummary(assignment.arm, 1, 1, 1)


@pytest.mark.parametrize("fault", ["wrong-arm", "earlier-time", "earlier-sequence", "malformed-time", "null-outcome", "nonbinary"])
def test_monitoring_rejects_invalid_receipts_in_the_consumed_prefix(tmp_path: Path, fault: str) -> None:
    path = tmp_path / "ledger.db"
    plan = SequentialMonitoringPlan("first", "confidence_sequence", 2, 0.05)
    ledger = ExperimentLedger(path, DESIGN, key=KEY, monitoring=plan)
    unit = next(_unit(i) for i in range(40, 100) if assign_arm(DESIGN, KEY, _unit(i)) == "first")
    ledger.assign(unit, assigned_at=START)
    ledger.record_outcome(unit, 1, observed_at=START)
    assert ledger.monitoring_prefix() == SequentialMonitoringPrefix(plan, (1,), "accepting")
    updates = {"wrong-arm": "arm='second'", "earlier-time": "event_time='2019-12-31T23:59:59.999999+00:00'",
               "earlier-sequence": "sequence=0", "malformed-time": "event_time='unparseable'",
               "null-outcome": "value=NULL", "nonbinary": "value=2"}
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER experiment_events_no_update")
        db.execute("PRAGMA ignore_check_constraints=ON")
        db.execute(f"UPDATE experiment_events SET {updates[fault]} WHERE kind='outcome'")
    with pytest.raises(ExperimentStorageError, match="provenance"):
        ledger.monitoring_prefix()


@pytest.mark.parametrize("scope", ["behind-gap", "past-cap", "other-arm"])
def test_monitoring_validates_only_the_bounded_stream(tmp_path: Path, scope: str) -> None:
    path = tmp_path / "ledger.db"
    plan = SequentialMonitoringPlan("first", "confidence_sequence", 1 if scope == "past-cap" else 3, 0.05)
    ledger = ExperimentLedger(path, DESIGN, key=KEY, monitoring=plan)
    refs = [_unit(i) for i in range(40, 100)]
    first, second = [u for u in refs if assign_arm(DESIGN, KEY, u) == "first"][:2]
    other = next(u for u in refs if assign_arm(DESIGN, KEY, u) == "second")
    for unit in (first, second, other):
        ledger.assign(unit, assigned_at=START)
    if scope != "behind-gap":
        ledger.record_outcome(first, 0, observed_at=START)
    bad = ledger.record_outcome(other if scope == "other-arm" else second, 1, observed_at=START)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DROP TRIGGER experiment_events_no_update")
        db.execute("UPDATE experiment_events SET event_time='invalid' WHERE sequence=?", (bad.sequence,))
    expected = {"behind-gap": ((), "blocked_by_missing_outcome"), "past-cap": ((0,), "trial_limit_reached"),
                "other-arm": ((0,), "blocked_by_missing_outcome")}
    prefix = ledger.monitoring_prefix()
    assert prefix is not None and (prefix.outcomes, prefix.state) == expected[scope]
    if scope == "behind-gap":
        ledger.record_outcome(first, 0, observed_at=START)
        with pytest.raises(ExperimentStorageError, match="provenance"):
            ledger.monitoring_prefix()


@pytest.mark.parametrize("complete", [False, True])
@pytest.mark.parametrize("fault", ["predated-outcome", "invalid-outcome-clock", "noncanonical-covariate-clock"])
def test_cuped_receipt_validation_before_publication(tmp_path: Path, complete: bool, fault: str) -> None:
    path = tmp_path / "ledger.db"
    ledger = ExperimentLedger(path, DESIGN, key=KEY, cuped=_registration())
    for i in range(50, 54 if complete else 51):
        unit = _unit(i)
        ledger.capture_covariate(unit, 2.0)
        ledger.assign(unit)
        ledger.record_outcome(unit, i % 2)
    assert (before := ledger.cuped_snapshot()) is not None
    assert bool(before.rows) is complete
    with closing(sqlite3.connect(path)) as db, db:
        if fault == "noncanonical-covariate-clock":
            db.execute("DROP TRIGGER experiment_cuped_covariate_no_update")
            db.execute("UPDATE experiment_cuped_covariates SET captured_at=replace(captured_at,'T',' ')")
        else:
            db.execute("DROP TRIGGER experiment_events_no_update")
            time = STAMP if fault == "predated-outcome" else "unparseable"
            db.execute("UPDATE experiment_events SET event_time=? WHERE kind='outcome'", (time,))
    if fault == "noncanonical-covariate-clock" and not complete:
        assert ledger.cuped_snapshot() == before  # covariate rows are not analyzed or released early
    else:
        with pytest.raises(ExperimentStorageError, match="provenance|receipts"):
            ledger.cuped_snapshot()
