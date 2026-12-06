"""Independent tests for sequential, Bayesian and assignment/ledger contracts."""

from __future__ import annotations

import math
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import beta as beta_distribution
from scipy.stats import chisquare

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation.bayesian_experiment import bayesian_ab_test
from omniforge.evaluation.sequential import bernoulli_confidence_sequence, bernoulli_sprt
from omniforge.experiments import ExperimentDesign, ExperimentLedger, assign_arm, fit_cuped, sample_ratio_mismatch


@given(n=st.integers(1, 180), data=st.data())
@settings(max_examples=90, derandomize=True)
def test_confidence_sequence_inverts_two_sided_log_evidence(n: int, data: st.DataObject) -> None:
    s = data.draw(st.integers(0, n))
    result = bernoulli_confidence_sequence(s, n, alpha=0.08)
    assert 0 <= result.lower <= s / n <= result.upper <= 1
    # Independent direct gamma expression for the integrated likelihood.
    log_mix = math.lgamma(s + 0.5) + math.lgamma(n - s + 0.5) - math.lgamma(n + 1) - math.log(math.pi)
    for bound in (result.lower, result.upper):
        if 0 < bound < 1:
            log_null = s * math.log(bound) + (n - s) * math.log1p(-bound)
            assert log_mix - log_null == pytest.approx(-math.log(0.08), abs=3e-10)
    if s == 0:
        assert result.lower == 0
    if s == n:
        assert result.upper == 1


@pytest.mark.parametrize("probability", [0.1, 0.38, 0.5, 0.9])
def test_confidence_sequence_ever_exclusion_bound_by_exact_path_propagation(probability: float) -> None:
    alpha = 0.05
    states = {0: 1.0}
    excluded = 0.0
    for n in range(1, 62):
        updated: dict[int, float] = {}
        for successes, mass in states.items():
            for s, weight in [(successes, 1 - probability), (successes + 1, probability)]:
                updated[s] = updated.get(s, 0) + weight * mass
        states = {}
        for s, mass in updated.items():
            interval = bernoulli_confidence_sequence(s, n, alpha=alpha)
            if interval.lower <= probability <= interval.upper:
                states[s] = mass
            else:
                excluded += mass
    assert 0 < excluded <= alpha
    assert sum(states.values()) + excluded == pytest.approx(1)


def test_sprt_stops_at_first_crossing_and_does_not_read_a_later_event() -> None:
    def stream():
        yield 1
        yield 1
        yield 1
        raise AssertionError("stream consumed after the first stopping boundary")

    result = bernoulli_sprt(stream(), null_probability=0.2, alternative_probability=0.8, alpha=0.03)
    assert result.status == "reject_null" and result.trials == 3
    assert result.log_likelihood_ratio == pytest.approx(math.log(64))
    other = bernoulli_sprt([False, False, False], null_probability=0.25, alternative_probability=0.75)
    assert other.status == "reject_alternative" and other.trials == 2
    assert bernoulli_sprt([1, 0], null_probability=0.25, alternative_probability=0.75).status == "continue"
    with pytest.raises(DataValidationError, match="binary"):
        bernoulli_sprt([1.0], null_probability=0.25, alternative_probability=0.75)


@pytest.mark.parametrize("true_p", [Fraction(1, 4), Fraction(3, 4)])
def test_sprt_stopping_errors_by_exact_rational_path_enumeration(true_p: Fraction) -> None:
    # No sampling or normal approximation in the independent stopping oracle.
    states = {0: Fraction(1)}
    histories: dict[int, tuple[int, ...]] = {0: ()}
    reject_null = reject_alternative = Fraction(0)
    for n in range(1, 42):
        future: dict[int, Fraction] = {}
        paths: dict[int, tuple[int, ...]] = {}
        for s, mass in states.items():
            for observation, weight in [(0, 1 - true_p), (1, true_p)]:
                next_s = s + observation
                future[next_s] = future.get(next_s, Fraction(0)) + mass * weight
                paths[next_s] = (*histories[s], observation)
        states = {}
        histories = {}
        for s, mass in future.items():
            ratio = Fraction(3) ** (2 * s - n)
            observed = bernoulli_sprt(paths[s], null_probability=0.25, alternative_probability=0.75)
            assert observed.trials == n and observed.successes == s
            if ratio >= 20:
                assert observed.status == "reject_null"
                reject_null += mass
            elif ratio <= Fraction(1, 5):
                assert observed.status == "reject_alternative"
                reject_alternative += mass
            else:
                assert observed.status == "continue"
                states[s] = mass
                histories[s] = paths[s]
    assert reject_null + reject_alternative + sum(states.values()) == 1
    if true_p == Fraction(1, 4):
        assert 0 < reject_null <= Fraction(1, 20)
    else:
        assert 0 < reject_alternative <= Fraction(1, 5)


@pytest.mark.parametrize("margin", [0, 0.1, 0.37, 1])
def test_bayesian_two_uniform_arms_have_closed_form_probability_and_regret(margin: float) -> None:
    result = bayesian_ab_test(0, 0, 0, 0, practical_margin=margin)
    assert result.probability_first_wins == pytest.approx((1 - margin)**2 / 2, abs=1e-9)
    assert result.probability_second_wins == pytest.approx(result.probability_first_wins, abs=1e-9)
    assert result.probability_within_margin == pytest.approx(1 - (1 - margin)**2, abs=1e-9)
    assert result.expected_regret_choose_first == pytest.approx(1 / 6)
    assert result.expected_regret_choose_second == pytest.approx(1 / 6)
    assert result.first.credible_interval == pytest.approx((0.025, 0.975))


def test_bayesian_asymmetric_oracles_compensate_for_realized_counts_and_detect_clear_wins() -> None:
    # Uniform first, Beta(3,2) second: conditioning on the second arm's draw
    # yields P(B>A)=E[B] and E[(B-A)+]=E[B²]/2.
    result = bayesian_ab_test(0, 0, 2, 3)
    assert result.probability_second_wins == pytest.approx(3 / 5)
    assert result.expected_regret_choose_first == pytest.approx(3 * 4 / (5 * 6) / 2)
    assert result.expected_regret_choose_second == pytest.approx(result.expected_regret_choose_first - 0.1)
    assert result.second.credible_interval == pytest.approx(beta_distribution.ppf([0.025, 0.975], 3, 2))
    winner = bayesian_ab_test(1, 10_000, 9_999, 10_000, practical_margin=0.8)
    assert winner.probability_second_wins == pytest.approx(1.0)
    assert winner.expected_regret_choose_second < 1e-12
    with pytest.raises(DataValidationError, match="counts require"):
        bayesian_ab_test(2, 1, 0, 0)
    with pytest.raises(DataValidationError, match="Beta shapes"):
        bayesian_ab_test(0, 0, 0, 0, second_prior=(0.2, 1))


KEY = bytes(range(32))
START = datetime(2026, 1, 1, tzinfo=UTC)
DESIGN = ExperimentDesign("exp-a", (("control", 3), ("treatment", 5), ("exploratory", 2)))


def test_keyed_allocation_and_srm_match_independent_reference() -> None:
    counts = Counter(assign_arm(DESIGN, KEY, f"subject-{i}") for i in range(8000))
    observed = sample_ratio_mismatch(DESIGN, counts)
    oracle = chisquare([counts[arm] for arm, _ in DESIGN.allocations], [2400, 4000, 1600])
    assert observed.assigned == 8000 and observed.degrees_of_freedom == 2
    assert (observed.statistic, observed.p_value) == pytest.approx((oracle.statistic, oracle.pvalue))
    assert observed.p_value > 0.001
    skew = sample_ratio_mismatch(DESIGN, {"control": 500, "treatment": 200, "exploratory": 100})
    assert skew.p_value < 1e-20
    with pytest.raises(DataValidationError, match="expected count"):
        sample_ratio_mismatch(DESIGN, dict.fromkeys(counts, 2))


def test_ledger_is_atomic_sticky_isolated_and_does_not_confuse_missing_outcomes(tmp_path: Path) -> None:
    path = tmp_path / "experiments.db"
    ledger = ExperimentLedger(path, DESIGN, key=KEY)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assignments = list(pool.map(lambda _: ledger.assign("private-unit-123", assigned_at=START), range(16)))
    event = assignments[0]
    assert all(e == event for e in assignments) and event.arm == assign_arm(DESIGN, KEY, "private-unit-123")
    reopen = ExperimentLedger(path, DESIGN, key=KEY)
    assert reopen.assign("private-unit-123", assigned_at=START + timedelta(days=1)) == event
    assert b"private-unit-123" not in path.read_bytes() and KEY not in path.read_bytes()
    with pytest.raises(DataValidationError, match="different allocation or assignment key"):
        ExperimentLedger(path, DESIGN, key=b"x" * 32)
    with pytest.raises(DataValidationError, match="different allocation or assignment key"):
        ExperimentLedger(path, ExperimentDesign(DESIGN.experiment_id, DESIGN.allocations[::-1]), key=KEY)
    separate = ExperimentLedger(path, ExperimentDesign("exp-b", DESIGN.allocations), key=KEY)
    assert not separate.events()
    assert separate.assign("private-unit-123", assigned_at=START).unit_token != event.unit_token
    with pytest.raises(DataValidationError, match="cannot precede"):
        reopen.record_outcome("private-unit-123", 1, observed_at=START - timedelta(seconds=1))
    with pytest.raises(DataValidationError, match="existing assignment"):
        reopen.record_outcome("never-assigned", 1, observed_at=START)
    observed = reopen.record_outcome("private-unit-123", True, observed_at=START + timedelta(seconds=1))
    assert reopen.record_outcome("private-unit-123", 1, observed_at=observed.event_time) == observed
    with pytest.raises(DataValidationError, match="cannot be changed"):
        reopen.record_outcome("private-unit-123", 0, observed_at=observed.event_time)
    reopen.assign("waiting", assigned_at=START)
    summary = reopen.summary()
    assert sum(r.assigned for r in summary) == 2
    assert sum(r.observed for r in summary) == sum(r.successes for r in summary) == 1
    assert reopen.events(limit=1) == (event,)
    assert len(reopen.events(after=event.sequence)) == 2
    for i in range(200):
        reopen.assign(f"assigned-not-observed-{i}", assigned_at=START)
    assert reopen.srm().assigned == 202
    assert sum(r.observed for r in reopen.summary()) == 1
    with closing(sqlite3.connect(path)) as db, pytest.raises(sqlite3.IntegrityError, match="append-only"):
        db.execute("UPDATE experiment_events SET value = 0 WHERE kind = 'outcome'")


def test_cuped_uses_only_disjoint_preassignment_evidence_and_removes_known_nuisance() -> None:
    history = pd.Series([0., -1., 2., 4.], index=[f"h{i}" for i in range(4)])
    result = fit_cuped(3.5 * history + 50, history, ended_at=START - timedelta(days=8))
    assert result.coefficient == pytest.approx(3.5)
    x = pd.Series([2., -6., 3., 8.], index=[f"e{i}" for i in range(4)])
    treatment_effect = pd.Series([0., 1., 0., 1.], index=x.index)
    y = 3.5 * x + 11 + treatment_effect
    measured = pd.Series(START - timedelta(days=2), index=x.index)
    assigned = pd.Series(START, index=x.index)
    adjusted = result.adjust(y, x, measured_at=measured, assigned_at=assigned)
    np.testing.assert_allclose(adjusted, 11 + 3.5 * history.mean() + treatment_effect)
    with pytest.raises(DataValidationError, match="precede assignment"):
        result.adjust(y, x, measured_at=assigned, assigned_at=assigned)
    with pytest.raises(DataValidationError, match="disjoint"):
        result.adjust(y.set_axis(history.index), x.set_axis(history.index), measured_at=measured.set_axis(history.index),
                      assigned_at=assigned.set_axis(history.index))


def test_cuped_aa_reduces_variance_without_inventing_a_treatment_effect() -> None:
    rng = np.random.default_rng(718201)
    n = 160
    baseline = pd.Series(rng.normal(size=n), index=[f"history-{i}" for i in range(n)])
    fitted = fit_cuped(3 * baseline + rng.normal(size=n), baseline, ended_at=START - timedelta(days=4))
    ids = [f"experiment-{i}" for i in range(n)]
    observed = pd.Series(START - timedelta(days=1), index=ids)
    assigned = pd.Series(START, index=ids)
    naive, adjusted = [], []
    for _ in range(240):
        x = pd.Series(rng.normal(size=n), index=ids)
        y = 3 * x + rng.normal(size=n)
        z = fitted.adjust(y, x, measured_at=observed, assigned_at=assigned)
        indexes = rng.permutation(n)
        lhs, rhs = indexes[:n // 2], indexes[n // 2:]
        naive.append(y.iloc[lhs].mean() - y.iloc[rhs].mean())
        adjusted.append(z.iloc[lhs].mean() - z.iloc[rhs].mean())
    adjusted_se = np.std(adjusted, ddof=1) / math.sqrt(len(adjusted))
    assert abs(np.mean(adjusted)) < 4 * adjusted_se
    assert np.var(adjusted, ddof=1) < 0.25 * np.var(naive, ddof=1)
