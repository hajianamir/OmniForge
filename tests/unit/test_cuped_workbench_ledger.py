"""Independent CUPED references and append-only ledger invariants."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from sqlite3 import IntegrityError, connect
from threading import Barrier
from uuid import UUID

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.stats import ttest_ind

from omniforge.core.exceptions import DataValidationError
from omniforge.experiments import ExperimentDesign, ExperimentLedger
from omniforge.experiments.cuped import CupedObservation, CupedRegistration, HistoricalPair, compute_cuped
from omniforge.experiments.ledger import ExperimentConflictError, ExperimentStorageError

KEY = b"ledger-unit-fixture-not-a-production-key"
DESIGN = ExperimentDesign("fixed-cuped", (("first", 1), ("second", 1)))
CUTOFF = datetime(2020, 1, 1, tzinfo=UTC)
CAPTURED = CUTOFF + timedelta(days=1)
ASSIGNED = CUTOFF + timedelta(days=2)


def ref(i: int) -> str:
    return str(UUID(int=i, version=4))


def registration(target: int = 4) -> CupedRegistration:
    return CupedRegistration("prior metric", CUTOFF, target, 0.95,
                             tuple(HistoricalPair(ref(i), float(i - 4), int(i > 4)) for i in range(1, 8)))


@given(seed=st.integers(min_value=0, max_value=2**32 - 1), sign=st.sampled_from([-1, 1]),
       scale=st.sampled_from([0.00001, 0.1, 1, 1000]), confidence=st.sampled_from([0.61, 0.9, 0.95, 0.999]))
@example(seed=61, sign=1, scale=1.0, confidence=0.9)
@settings(max_examples=60, deadline=None, derandomize=True)
def test_frozen_fit_and_interval_against_independent_ols_and_scipy(seed: int, sign: int, scale: float, confidence: float) -> None:
    rng = np.random.default_rng(seed)
    hx = rng.normal(size=37)
    hy = (hx + rng.normal(size=37) > 0).astype(int)
    x = rng.normal(size=31)
    y = (x + rng.normal(size=31) > 0).astype(int)
    # OLS is solved independently by SVD; compare a second affine-unit encoding
    # and reverse the contrast without changing the observed cohort.
    slope = np.linalg.lstsq(np.column_stack((np.ones(len(hx)), hx)), hy, rcond=None)[0][1]
    reference = y - slope * (x - hx.mean())
    oracle = ttest_ind(reference[:11], reference[11:], equal_var=False)
    arms = ("first", "second")
    historical = tuple(HistoricalPair(ref(i), float(sign * scale * a + 2), int(b))
                       for i, (a, b) in enumerate(zip(hx, hy, strict=True), 1))
    setup = replace(registration(31), confidence=confidence, rows=historical)
    plan, tokens = setup.freeze(DESIGN, KEY)
    assert plan.coefficient * sign * scale == pytest.approx(slope, rel=2e-10)
    assert plan.center == pytest.approx(float((sign * scale * hx + 2).mean()))
    assert replace(setup, rows=setup.rows[::-1]).freeze(DESIGN, KEY) == (plan, tokens)
    observations = tuple(CupedObservation(ref(i + 100), arms[i >= 11], int(b), float(sign * scale * a + 2), CAPTURED, ASSIGNED)
                         for i, (a, b) in enumerate(zip(x, y, strict=True)))
    result = compute_cuped(plan, frozenset(tokens), observations, arms)
    swapped = compute_cuped(plan, frozenset(tokens), observations[::-1], arms[::-1])
    interval = oracle.confidence_interval(confidence_level=confidence)
    assert result.adjusted_difference == pytest.approx(reference[:11].mean() - reference[11:].mean(), abs=2e-11)
    assert result.raw_difference == pytest.approx(y[:11].mean() - y[11:].mean())
    assert result.standard_error == pytest.approx(np.sqrt(reference[:11].var(ddof=1)/11 + reference[11:].var(ddof=1)/20), rel=2e-10)
    assert result.degrees_of_freedom == pytest.approx(oracle.df, rel=2e-10)
    assert result.p_value == pytest.approx(oracle.pvalue, rel=2e-10, abs=2e-11)
    assert result.confidence_interval == pytest.approx(interval, abs=2e-11)
    assert swapped.adjusted_difference == pytest.approx(-result.adjusted_difference, abs=1e-14)
    assert swapped.p_value == pytest.approx(result.p_value)
    assert swapped.confidence_interval == pytest.approx(tuple(-b for b in result.confidence_interval[::-1]))


@pytest.mark.parametrize("fault", ["history", "equal-time", "pre-history", "duplicate", "missing", "unknown-arm", "invalid-outcome"])
def test_computation_itself_refuses_invalid_population(fault: str) -> None:
    plan, tokens = registration().freeze(DESIGN, KEY)
    rows = tuple(CupedObservation(ref(100+i), "first" if i < 2 else "second", i % 2, i / 5, CAPTURED, ASSIGNED) for i in range(4))
    match fault:
        case "history":
            rows = (replace(rows[0], token=tokens[0]), *rows[1:])
        case "equal-time":
            rows = (replace(rows[0], captured_at=ASSIGNED), *rows[1:])
        case "pre-history":
            rows = (replace(rows[0], captured_at=CUTOFF - timedelta(days=1), assigned_at=CUTOFF), *rows[1:])
        case "duplicate":
            rows = (replace(rows[0], token=rows[1].token), *rows[1:])
        case "missing":
            rows = rows[:-1]
        case "unknown-arm":
            rows = (replace(rows[0], arm="third"), *rows[1:])
        case "invalid-outcome":
            rows = (replace(rows[0], value=2), *rows[1:])
    with pytest.raises(DataValidationError):
        compute_cuped(plan, frozenset(tokens), rows, ("first", "second"))


@pytest.mark.parametrize("fault", ["incomplete-horizon", "wrong-reference-count", "third-arm", "boolean-outcome"])
def test_cuped_requires_each_population_condition_independently(fault: str) -> None:
    plan, tokens = registration(6).freeze(DESIGN, KEY)
    # Both arm means remain estimable after any one invalid row is omitted.
    # Otherwise a downstream sample-size error can mask a missing guard.
    rows = tuple(CupedObservation(ref(100+i), "first" if i < 3 else "second", i % 2, i / 5, CAPTURED, ASSIGNED) for i in range(6))
    match fault:
        case "incomplete-horizon":
            rows = rows[:-1]
        case "wrong-reference-count":
            tokens = tokens[:-1]
        case "third-arm":
            rows = (*rows[:-1], replace(rows[-1], arm="unregistered"))
        case "boolean-outcome":
            rows = (*rows[:-1], replace(rows[-1], value=True))
    with pytest.raises(DataValidationError, match="the complete registered cohort"):
        compute_cuped(plan, frozenset(tokens), rows, ("first", "second"))


def test_cuped_registration_rejects_boolean_outcome_instead_of_coercing_it() -> None:
    setup = registration()
    with pytest.raises(DataValidationError, match="binary integers"):
        replace(setup, rows=(replace(setup.rows[0], outcome=True), *setup.rows[1:])).freeze(DESIGN, KEY)


def test_parallel_last_slot_and_completion_snapshot(tmp_path: Path) -> None:
    ledger = ExperimentLedger(tmp_path / "enrollment.db", DESIGN, key=KEY, cuped=registration())
    contenders = [ref(i) for i in range(100, 112)]
    for unit in contenders:
        ledger.capture_covariate(unit, 1.5)
    barrier = Barrier(len(contenders))

    def attempt(unit: str) -> str | None:
        barrier.wait(timeout=20)
        try:
            ledger.assign(unit)
        except ExperimentConflictError as exc:
            assert "closed" in exc.message
            return None
        return unit

    with ThreadPoolExecutor(max_workers=len(contenders)) as executor:
        accepted = [unit for unit in executor.map(attempt, contenders) if unit]
    assert len(accepted) == 4
    snap = ledger.cuped_snapshot()
    assert snap and (snap.assigned, snap.observed, snap.rows, snap.reference_tokens) == (4, 0, (), frozenset())
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert len(list(executor.map(lambda unit: ledger.record_outcome(unit, 0), accepted))) == 4
    complete = ledger.cuped_snapshot()
    assert complete and (complete.assigned, complete.observed, len(complete.rows)) == (4, 4, 4)
    assert all(row.captured_at < row.assigned_at for row in complete.rows)


def test_parallel_capture_vs_assignment_server_clock_and_aliases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from omniforge.experiments import ledger as module

    class Frozen(datetime):
        time = CAPTURED

        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return cls.time

    monkeypatch.setattr(module, "datetime", Frozen)
    ledger = ExperimentLedger(tmp_path / "clock.db", DESIGN, key=KEY, cuped=registration())
    unit = "abcdefab-1234-4123-a123-fedcbafedcba"
    with ThreadPoolExecutor(max_workers=2) as executor:
        capture = executor.submit(ledger.capture_covariate, unit.upper(), 1.0)
        assignment = executor.submit(ledger.assign, unit)
        assert capture.result() == CAPTURED
        with pytest.raises(ExperimentConflictError, match="must precede"):
            assignment.result()
    assert not ledger.events()
    with pytest.raises(ExperimentConflictError, match="set by the server"):
        ledger.assign(unit, assigned_at=ASSIGNED)
    Frozen.time = CAPTURED - timedelta(seconds=1)
    with pytest.raises(ExperimentConflictError, match="precedes registration"):
        ledger.capture_covariate(ref(100), 1)
    with pytest.raises(ExperimentConflictError, match="must precede"):
        ledger.assign(unit)
    Frozen.time = ASSIGNED
    assert ledger.assign(unit) == ledger.assign(unit.upper())
    assert ledger.capture_covariate(unit, 1.0) == CAPTURED
    assert ledger.record_outcome(unit.upper(), 1) == ledger.record_outcome(unit, 1)


def test_sqlite_append_only_and_corruption_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "immutable.db"
    ledger = ExperimentLedger(path, DESIGN, key=KEY, cuped=registration())
    for i in range(50, 54):
        ledger.capture_covariate(ref(i), 1)
        ledger.assign(ref(i))
        ledger.record_outcome(ref(i), i % 2)
    with closing(connect(path)) as db, db:
        for statement in ["UPDATE experiment_cuped SET target = 5", "DELETE FROM experiment_cuped",
                          "UPDATE experiment_cuped_history SET unit_token = 'tamper'", "DELETE FROM experiment_cuped_history",
                          "UPDATE experiment_cuped_covariates SET value = 2", "DELETE FROM experiment_cuped_covariates"]:
            with pytest.raises(IntegrityError, match="immutable"):
                db.execute(statement)
        with pytest.raises(IntegrityError, match="requires a prior covariate"):
            db.execute("INSERT INTO experiment_events(experiment_id, unit_token, arm, kind, event_time) VALUES (?, 'unlogged', 'first', 'assignment', '2099')", (DESIGN.experiment_id,))
        db.execute("DROP TRIGGER experiment_cuped_covariate_no_update")
        db.execute("UPDATE experiment_cuped_covariates SET captured_at = 'not-a-timestamp'")
    with pytest.raises(ExperimentStorageError, match="provenance"):
        ledger.cuped_snapshot()


def test_prelogged_covariates_and_history_are_bounded(tmp_path: Path) -> None:
    path = tmp_path / "bound.db"
    full_history = tuple(HistoricalPair(ref(i), i % 100, i % 2) for i in range(2000))
    setup = replace(registration(), rows=full_history)
    ledger = ExperimentLedger(path, DESIGN, key=KEY, cuped=setup)
    assert ledger.cuped_target() == 4
    with pytest.raises(DataValidationError, match="2,000"):
        replace(setup, rows=(*full_history, HistoricalPair(ref(2000), 4, 0))).freeze(DESIGN, KEY)
    with pytest.raises(ExperimentConflictError, match="Historical reference"):
        ledger.capture_covariate(ref(1999), 1)
    for i in range(2000, 2100):
        ledger.capture_covariate(ref(i), 1)
    with pytest.raises(ExperimentConflictError, match="pre-logged"):
        ledger.capture_covariate(ref(2100), 1)
    assert ledger.assign(ref(2099)).kind == "assignment"


def test_competing_cuped_registration_does_not_mix_cohorts(tmp_path: Path) -> None:
    path = tmp_path / "race.db"
    barrier = Barrier(2)
    original = registration()
    alternate = replace(original, target_assignments=6, rows=tuple(replace(r, unit_id=ref(i+100)) for i, r in enumerate(original.rows)))

    def register(plan: CupedRegistration) -> CupedRegistration | None:
        barrier.wait(timeout=10)
        try:
            ExperimentLedger(path, DESIGN, key=KEY, cuped=plan)
        except ExperimentConflictError:
            return None
        return plan

    with ThreadPoolExecutor(max_workers=2) as executor:
        winners = [r for r in executor.map(register, [original, alternate]) if r]
    assert len(winners) == 1
    plan, tokens = winners[0].freeze(DESIGN, KEY)
    with closing(connect(path)) as db:
        assert db.execute("SELECT target FROM experiment_cuped").fetchall() == [(plan.target_assignments,)]
        assert {r[0] for r in db.execute("SELECT unit_token FROM experiment_cuped_history")} == set(tokens)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
