"""Independent exhaustive partition and Bayesian evidence oracles for Phase 2/A11."""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.special import logsumexp

from omniforge.core.exceptions import DataValidationError
from omniforge.mlops import BayesianOnlineChangepoint, pelt_mean
from omniforge.mlops.changepoints import MAX_BOCPD_OBSERVATIONS, MAX_PELT_OBSERVATIONS


def _partitions(n: int, minimum: int) -> list[tuple[int, ...]]:
    return [
        cuts
        for count in range(n // minimum)
        for cuts in itertools.combinations(range(minimum, n), count)
        if all(b - a >= minimum for a, b in itertools.pairwise((0, *cuts, n)))
    ]


def _objective(y: list[int], penalty: int, cuts: tuple[int, ...]) -> Fraction:
    total = Fraction(penalty * len(cuts))
    for a, b in itertools.pairwise((0, *cuts, len(y))):
        segment = y[a:b]
        mean = Fraction(sum(segment), len(segment))
        total += sum((v - mean) ** 2 for v in segment)
    return total


@given(st.lists(st.integers(-7, 7), min_size=1, max_size=10), st.integers(1, 25), st.integers(1, 6))
@settings(max_examples=250, derandomize=True, deadline=None)
def test_pelt_agrees_with_all_legal_partitions(y: list[int], penalty: int, minimum: int) -> None:
    minimum = min(minimum, len(y))
    result = pelt_mean(y, penalty=penalty, min_segment_size=minimum)
    possible = {cuts: _objective(y, penalty, cuts) for cuts in _partitions(len(y), minimum)}
    exact = min(possible.values())
    assert possible[result.changepoints] == exact
    assert result.objective == pytest.approx(float(exact), abs=1e-13)
    assert [(s.start, s.stop) for s in result.segments] == list(itertools.pairwise((0, *result.changepoints, len(y))))
    for segment in result.segments:
        v = np.array(y[segment.start : segment.stop], dtype=float)
        assert segment.mean == pytest.approx(float(np.mean(v)))
        assert segment.residual_sum_squares == pytest.approx(float(np.sum((v - np.mean(v)) ** 2)))


def test_pelt_delays_pruning_until_replacement_can_reach_minimum_length() -> None:
    y = [5, -2, -5, 8, 4, 5, -9]
    # A prefix dominates the unsplit start before the final endpoint, but
    # cannot itself be followed by a segment of three at the final endpoint.
    winner = pelt_mean(y, penalty=19, min_segment_size=3)
    assert winner.changepoints == ()
    exact = min(_objective(y, 19, cuts) for cuts in _partitions(len(y), 3))
    assert _objective(y, 19, winner.changepoints) == exact == Fraction(1644, 7)
    assert winner.objective == pytest.approx(float(exact))


def test_pelt_prunes_without_changing_the_solution_or_input() -> None:
    v = np.repeat(np.tile([0.0, 9.0], 150), 15)
    shifted = (v + 2**48) * 4
    before = shifted.copy()
    base = pelt_mean(v, penalty=50, min_segment_size=7)
    scaled = pelt_mean(shifted, penalty=800, min_segment_size=7)
    assert base.changepoints == scaled.changepoints == tuple(range(15, len(v), 15))
    assert scaled.objective == 16 * base.objective
    assert scaled.evaluated_segments < len(v) * 110
    np.testing.assert_array_equal(shifted, before)


def test_pelt_retains_legal_ties_and_local_precision() -> None:
    assert pelt_mean([0, 2], penalty=2, min_segment_size=1).changepoints == ()
    # A global translation by the first observation loses the final shift.
    result = pelt_mean([1e25, 1e25, 0, 0, 1, 1], penalty=0.1)
    assert result.changepoints == (2, 4)
    assert result.objective == pytest.approx(0.2)


def _log_segment_marginal(segment: tuple[float, ...], mean: float, kappa: float, alpha: float, beta: float) -> float:
    """Closed-form integrated joint density, not one-step prediction."""
    n = len(segment)
    if not n:
        return 0.0
    avg = math.fsum(segment) / n
    posterior_beta = (
        beta + (math.fsum((v - avg) ** 2 for v in segment) + kappa * n * (avg - mean) ** 2 / (kappa + n)) / 2
    )
    return (
        math.lgamma(alpha + n / 2)
        - math.lgamma(alpha)
        + alpha * math.log(beta)
        - (alpha + n / 2) * math.log(posterior_beta)
        + (math.log(kappa / (kappa + n)) - n * math.log(2 * math.pi)) / 2
    )


def _enumerate_boundaries(
    y: tuple[float, ...], h: float, prior: tuple[float, float, float, float]
) -> tuple[np.ndarray, float]:
    groups: list[list[float]] = [[] for _ in range(len(y) + 1)]
    for mask in itertools.product((False, True), repeat=len(y)):
        stops = (0, *(i for i, boundary in enumerate(mask, 1) if boundary))
        joint = sum(mask) * math.log(h) + (len(y) - sum(mask)) * math.log1p(-h)
        joint += sum(_log_segment_marginal(y[a:b], *prior) for a, b in itertools.pairwise((*stops, len(y))))
        groups[len(y) - stops[-1]].append(joint)
    log_joint = np.array([logsumexp(group) for group in groups])
    log_evidence = float(logsumexp(log_joint))
    return np.exp(log_joint - log_evidence), log_evidence


@given(
    st.lists(st.integers(-8, 8), min_size=1, max_size=8),
    st.sampled_from([0.01, 0.15, 0.5, 0.92]),
    st.sampled_from([(0.0, 1.0, 2.0, 1.0), (2.1, 0.04, 0.5, 11.0), (-3.0, 7.0, 5.5, 0.08)]),
)
@settings(max_examples=75, derandomize=True, deadline=None)
def test_bocpd_matches_every_boundary_history(y: list[int], h: float, prior: tuple[float, float, float, float]) -> None:
    filter_ = BayesianOnlineChangepoint(
        hazard=h, prior_mean=prior[0], prior_kappa=prior[1], prior_alpha=prior[2], prior_beta=prior[3]
    )
    previous_evidence = 0.0
    for t, x in enumerate(y, 1):
        expected, evidence = _enumerate_boundaries(tuple(y[:t]), h, prior)
        state = filter_.update(x)
        assert state.observations == t
        np.testing.assert_allclose(state.posterior, expected, rtol=5e-12, atol=1e-14)
        assert state.posterior[state.map_run_length] == pytest.approx(float(max(expected)))
        assert state.log_predictive_density == pytest.approx(evidence - previous_evidence, abs=1e-11)
        assert state.recent_boundary_probability(min(t, 2)) == pytest.approx(float(sum(expected[:3])))
        previous_evidence = evidence


def _renewal_oracle(y: tuple[float, ...], h: float, prior: tuple[float, float, float, float]) -> np.ndarray:
    """Forward evidence over prefix partitions, integrating segment parameters jointly."""
    prefix = [0.0]
    for end in range(1, len(y) + 1):
        # Given no terminal boundary yet, enumerate the last prior boundary k.
        # The prefix likelihood includes all segmentations before k.
        open_runs = [
            prefix[k]
            + (math.log(h) if k else 0.0)
            + (end - k - 1) * math.log1p(-h)
            + _log_segment_marginal(y[k:end], *prior)
            for k in range(end)
        ]
        prefix.append(float(logsumexp(open_runs)))
    return np.array([h, *(np.exp(np.asarray(open_runs[::-1]) - prefix[-1]) * (1 - h))])


def test_bocpd_boundary_signal_is_online_and_scale_covariant() -> None:
    series = [x for _ in range(12) for x in (0.0, 0.08, -0.09)] + [10.0, 10.1, 9.9]
    first = BayesianOnlineChangepoint(hazard=0.02)
    second = BayesianOnlineChangepoint(hazard=0.02, prior_mean=20, prior_beta=25)
    for value in series[:36]:
        s1, s2 = first.update(value), second.update(20 + value * 5)
        assert s2.posterior == pytest.approx(s1.posterior, abs=2e-13)
    assert s1.recent_boundary_probability(1) < 0.1
    shock = first.update(series[36])
    expected = _renewal_oracle(tuple(series[:37]), 0.02, (0.0, 1.0, 2.0, 1.0))
    np.testing.assert_allclose(shock.posterior, expected, rtol=2e-12, atol=1e-15)
    assert shock.recent_boundary_probability(1) > 0.95
    assert shock.map_run_length == 1
    assert shock.posterior[0] == pytest.approx(s1.posterior[0]) == pytest.approx(0.02)
    for value in series[37:]:
        first.update(value)
    assert shock.observations == 37 and len(shock.posterior) == 38


@pytest.mark.parametrize(
    "y,penalty,minimum",
    [
        ([], 2, 1),
        ([[0, 1]], 1, 1),
        ([1, float("nan")], 1, 1),
        ([1, 2], 0, 1),
        ([1, 2], True, 1),
        ([1, 2], 1, True),
        ([1, 2], 1, 3),
    ],
)
def test_pelt_rejects_ambiguous_inputs(y: list[int], penalty: float, minimum: int) -> None:
    with pytest.raises(DataValidationError):
        pelt_mean(y, penalty=penalty, min_segment_size=minimum)


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("hazard", 0),
        ("hazard", 1),
        ("hazard", True),
        ("prior_mean", float("inf")),
        ("prior_alpha", 0),
        ("prior_beta", -1),
        ("prior_kappa", 0),
        ("max_observations", MAX_BOCPD_OBSERVATIONS + 1),
    ],
)
def test_bocpd_rejects_invalid_priors(parameter: str, value: object) -> None:
    with pytest.raises(DataValidationError):
        BayesianOnlineChangepoint(**({"hazard": 0.1} | {parameter: value}))  # type: ignore[arg-type]


def test_caps_and_invalid_updates_fail_without_mutating_online_state() -> None:
    with pytest.raises(DataValidationError, match="observations"):
        pelt_mean(np.zeros(MAX_PELT_OBSERVATIONS + 1), penalty=1)
    detector = BayesianOnlineChangepoint(hazard=0.2, max_observations=1)
    initial = detector.snapshot()
    for invalid in (True, math.nan, 10**400, 1e308, 2**53 + 1):
        with pytest.raises(DataValidationError):
            detector.update(invalid)
        assert detector.snapshot() == initial
    final = detector.update(1)
    with pytest.raises(DataValidationError, match="limit"):
        detector.update(2)
    with pytest.raises(DataValidationError, match="age"):
        final.recent_boundary_probability(2)
    assert detector.snapshot() == final


def test_bocpd_preserves_small_shifts_at_large_representable_offsets() -> None:
    baseline = BayesianOnlineChangepoint(hazard=0.05)
    translated = BayesianOnlineChangepoint(hazard=0.05, prior_mean=2**52)
    for x in [0, 1, 0, 1, -1] * 5 + [4, 5, 4]:
        assert translated.update(2**52 + x) == baseline.update(x)
