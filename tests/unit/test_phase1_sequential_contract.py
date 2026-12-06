"""Check registered streams against independent order and likelihood oracles."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation.sequential import bernoulli_sprt
from omniforge.experiments import ExperimentDesign, ExperimentLedger, assign_arm
from omniforge.experiments.ledger import ExperimentConflictError
from omniforge.experiments.monitoring import MAX_MONITORING_TRIALS, SequentialMonitoringPlan

KEY = b"sequential-unit-fixture-not-a-production-key"
START = datetime(2020, 1, 1, tzinfo=UTC)
DESIGN = ExperimentDesign("ordered-stream", (("baseline", 1), ("variant", 1)))


@given(data=st.data(), cap=st.integers(1, 8))
@settings(max_examples=36, deadline=None, derandomize=True)
def test_committed_prefix_matches_assignment_order_oracle(data: st.DataObject, cap: int) -> None:
    values = data.draw(st.lists(st.integers(0, 1), min_size=9, max_size=9), label="binary outcomes")
    arrival_order = data.draw(st.permutations(tuple(range(9))), label="outcome arrival order")
    _check_prefix_contract(cap, values, tuple(arrival_order))


def test_later_receipts_and_wall_time_cannot_reorder_or_extend_the_stream() -> None:
    _check_prefix_contract(3, [0, 1, 0, 1, 1, 0, 0, 1, 1], (2, 1, 3, 0, 8, 7, 6, 5, 4))


def _check_prefix_contract(cap: int, values: list[int], arrival_order: tuple[int, ...]) -> None:
    plan = SequentialMonitoringPlan("variant", "confidence_sequence", cap, 0.05)
    routed: dict[str, list[str]] = {"baseline": [], "variant": []}
    for i in range(256):
        unit = f"stream-unit-{i}"
        routed[assign_arm(DESIGN, KEY, unit)].append(unit)
    baseline, monitored = routed["baseline"], routed["variant"]
    assert min(len(baseline), len(monitored)) >= len(values)
    with TemporaryDirectory(prefix="omniforge-sequential-test-") as temporary:
        path = Path(temporary) / "stream.sqlite3"
        writer = ExperimentLedger(path, DESIGN, key=KEY, monitoring=plan)
        reader = ExperimentLedger(path, DESIGN, key=KEY, create=False)
        other = ExperimentLedger(path, replace(DESIGN, experiment_id="unmonitored"), key=KEY)
        assert other.monitoring_prefix() is None
        initial = reader.monitoring_prefix()
        assert initial is not None and (initial.plan, initial.outcomes, initial.state) == (plan, (), "accepting")

        assigned: list[int] = []
        observed: dict[int, int] = {}

        def verify() -> None:
            assert (actual := reader.monitoring_prefix()) is not None
            eligible = assigned[:cap]
            missing_at = next((index for index, unit in enumerate(eligible) if unit not in observed), len(eligible))
            expected = tuple(observed[id_] for id_ in eligible[:missing_at])
            state = ("blocked_by_missing_outcome" if missing_at < len(eligible)
                     else "trial_limit_reached" if len(eligible) == cap else "accepting")
            assert (actual.plan, actual.outcomes, actual.state) == (plan, expected, state)

        for i, (unselected, selected) in enumerate(zip(baseline[:len(values)], monitored[:len(values)], strict=True)):
            # Reverse wall-clock order to distinguish it from ledger sequence.
            time = START - timedelta(seconds=i)
            writer.assign(unselected, assigned_at=time)
            writer.record_outcome(unselected, 1, observed_at=START)
            other.assign(selected, assigned_at=time)
            other.record_outcome(selected, 1 - values[i], observed_at=START)
            verify()
            writer.assign(selected, assigned_at=time)
            assigned.append(i)
            verify()
            if i == 0 and cap > 1:
                writer.record_outcome(selected, values[i], observed_at=START)
                observed[i] = values[i]
                verify()
                # Before the next assignment this short, complete prefix is accepting.
        for step, i in enumerate(arrival_order):
            if i in observed:
                continue
            writer.record_outcome(monitored[i], values[i], observed_at=START + timedelta(seconds=step + 1))
            observed[i] = values[i]
            verify()
        with pytest.raises(ExperimentConflictError, match="different monitoring plan"):
            ExperimentLedger(path, DESIGN, key=KEY, monitoring=replace(plan, alpha=0.1))
        verify()


@pytest.mark.parametrize("limit", [1, MAX_MONITORING_TRIALS])
@pytest.mark.parametrize("error", [0.001, 0.5])
def test_monitoring_registration_includes_declared_boundaries(limit: int, error: float) -> None:
    for p, q in [(0.000001, 0.999999), (0.999999, 0.000001)]:
        plan = SequentialMonitoringPlan("variant", "sprt", limit, error, error, p, q)
        assert (plan.max_trials, plan.alpha, plan.beta, plan.null_probability, plan.alternative_probability) == (limit, error, error, p, q)


@pytest.mark.parametrize("payload", [{"max_trials": 0}, {"max_trials": 100_001}, {"max_trials": True},
                                     {"alpha": True}, {"beta": 0.0009}, {"null_probability": 0.0},
                                     {"alternative_probability": 1.0}, {"alternative_probability": 0.25}])
def test_monitoring_registration_rejects_out_of_contract_parameters(payload: dict[str, object]) -> None:
    plan = SequentialMonitoringPlan("variant", "sprt", 5, 0.05, 0.2, 0.25, 0.75)
    with pytest.raises(DataValidationError):
        replace(plan, **payload)


@pytest.mark.parametrize(("p", "q", "direction"), [(0.25, 0.5, "reject_null"), (0.5, 0.25, "reject_alternative")])
def test_sprt_absorbs_exact_boundary_equality_without_reading_any_suffix(p: float, q: float, direction: str) -> None:
    def stream() -> Iterator[int]:
        yield 1
        pytest.fail("SPRT consumed past the first exact boundary")

    result = bernoulli_sprt(stream(), null_probability=p, alternative_probability=q, alpha=0.5, beta=0.5)
    assert (result.status, result.trials, result.successes) == (direction, 1, 1)
    assert result.log_likelihood_ratio == (result.upper_boundary if direction == "reject_null" else result.lower_boundary)


@given(outcomes=st.lists(st.integers(0, 1), max_size=70), increasing=st.booleans())
@example(outcomes=[0, 0, 0, 1, 1, 1, 1, 1], increasing=True)
@example(outcomes=[0, 0, 0, 1, 1, 1, 1, 1], increasing=False)
@settings(max_examples=100, derandomize=True, deadline=None)
def test_first_crossing_matches_exact_ordered_likelihood_product(outcomes: list[int], increasing: bool) -> None:
    null, alternative = (Fraction(1, 4), Fraction(3, 4)) if increasing else (Fraction(3, 4), Fraction(1, 4))
    likelihood = Fraction(1)
    observed = []
    verdict = "continue"
    for value in outcomes:
        observed.append(value)
        likelihood *= alternative / null if value else (1 - alternative) / (1 - null)
        if likelihood >= 20 or likelihood <= Fraction(1, 5):
            verdict = "reject_null" if likelihood >= 20 else "reject_alternative"
            break
    actual = bernoulli_sprt(iter(outcomes), null_probability=float(null), alternative_probability=float(alternative))
    assert (actual.status, actual.trials, actual.successes) == (verdict, len(observed), sum(observed))
    assert actual.log_likelihood_ratio == pytest.approx(math.log(likelihood), abs=1e-13)
