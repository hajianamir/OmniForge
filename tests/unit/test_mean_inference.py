"""Numerical oracles for effect size and fixed-horizon mean inference."""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.stats import binom, ttest_1samp, ttest_ind

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation import cliffs_delta, hedges_g, non_inferiority_test, tost_equivalence
from omniforge.evaluation.mean_inference import Design, Direction

_ORDINAL_SAMPLES = st.lists(st.integers(-8, 8), min_size=1, max_size=40)
_REALISTIC_SAMPLES = st.lists(st.integers(-100, 100), min_size=2, max_size=30).filter(
    lambda values: len(set(values)) >= 2,
)


@given(x=_ORDINAL_SAMPLES, y=_ORDINAL_SAMPLES)
@settings(max_examples=150, derandomize=True)
def test_cliffs_delta_matches_pair_enumeration_including_ties(x: list[int], y: list[int]) -> None:
    expected = sum((a > b) - (a < b) for a in x for b in y) / (len(x) * len(y))
    assert cliffs_delta(x, y) == expected
    assert cliffs_delta(y, x) == -expected
    assert cliffs_delta(x[::-1], y[::-1]) == expected
    assert cliffs_delta([2 * a + 17 for a in x], [2 * b + 17 for b in y]) == expected


def test_cliffs_delta_preserves_large_integer_order_and_does_not_require_variance() -> None:
    assert cliffs_delta(np.array([2**63 + 1], dtype=np.uint64), [float(2**63)]) == 1.0
    assert cliffs_delta(np.array([-(2**63)], dtype=np.int64), np.array([0], dtype=np.uint64)) == -1.0
    assert cliffs_delta([3, 3], [3, 3, 3]) == 0.0


@given(x=_REALISTIC_SAMPLES, y=_REALISTIC_SAMPLES)
@settings(max_examples=120, derandomize=True)
def test_hedges_g_matches_independent_pooled_sd_and_gamma_oracle(x: list[int], y: list[int]) -> None:
    df = len(x) + len(y) - 2
    ss = (len(x) - 1) * statistics.variance(x) + (len(y) - 1) * statistics.variance(y)
    j = math.gamma(df / 2) / (math.sqrt(df / 2) * math.gamma((df - 1) / 2))
    expected = j * (statistics.mean(x) - statistics.mean(y)) / math.sqrt(ss / df)
    actual = hedges_g(x, y)
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-13)
    assert hedges_g(y, x) == pytest.approx(-actual, abs=1e-13)
    assert hedges_g([3 * a + 10 for a in x], [3 * b + 10 for b in y]) == pytest.approx(actual, abs=1e-13)


def test_hedges_g_small_sample_correction_and_individual_constant_group() -> None:
    assert hedges_g([2, 4], [0, 2]) == pytest.approx(math.sqrt(2 / math.pi))
    assert hedges_g([3, 3], [0, 2]) == pytest.approx(2 / math.sqrt(math.pi))
    if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
        # Where the platform provides extended precision, retain the low bits.
        base = 2**60
        assert hedges_g([base + 3, base + 5], [base, base + 2]) == pytest.approx(3 / math.sqrt(2 * math.pi))


@given(x=_REALISTIC_SAMPLES, y=_REALISTIC_SAMPLES, lower=st.integers(-60, 20), width=st.integers(1, 120))
@example(x=[-3, 1, 4, 7], y=[-2, 0, 5], lower=-4, width=11)
@settings(max_examples=100, derandomize=True)
def test_welch_tost_against_scipy_shifted_tests_and_interval(
    x: list[int], y: list[int], lower: int, width: int,
) -> None:
    upper = lower + width
    result = tost_equivalence(x, y, lower_margin=lower, upper_margin=upper, design="independent", alpha=0.025)
    reference = ttest_ind(x, y, equal_var=False)
    expected_lower = ttest_ind(np.asarray(x) - lower, y, equal_var=False, alternative="greater").pvalue
    expected_upper = ttest_ind(np.asarray(x) - upper, y, equal_var=False, alternative="less").pvalue
    assert result.contrast.degrees_of_freedom == pytest.approx(reference.df)
    assert (result.alpha, result.lower_margin, result.upper_margin) == (0.025, lower, upper)
    assert (result.contrast.first_size, result.contrast.second_size) == (len(x), len(y))
    assert result.p_lower == pytest.approx(expected_lower)
    assert result.p_upper == pytest.approx(expected_upper)
    assert result.p_value == pytest.approx(max(expected_lower, expected_upper))
    assert result.confidence_interval == pytest.approx(tuple(reference.confidence_interval(confidence_level=0.95)))
    low, high = result.confidence_interval
    assert result.equivalent == (lower < low and high < upper)


@given(differences=_REALISTIC_SAMPLES, direction=st.sampled_from(["higher", "lower"]), loss=st.integers(0, 100))
@settings(max_examples=100, derandomize=True)
def test_paired_non_inferiority_against_shifted_scipy_test(
    differences: list[int], direction: Direction, loss: int,
) -> None:
    # Large but varying subject offsets should cancel only under paired analysis.
    offsets = np.arange(len(differences)) * 10_000_000
    x = offsets + differences
    y = offsets
    result = non_inferiority_test(x, y, tolerated_loss=loss, direction=direction, design="paired")
    boundary = -loss if direction == "higher" else loss
    alternative = "greater" if direction == "higher" else "less"
    ref = ttest_1samp(differences, popmean=boundary, alternative=alternative)
    ci = ref.confidence_interval(confidence_level=0.95)
    expected_bound = ci.low if direction == "higher" else ci.high
    assert result.contrast.difference == pytest.approx(statistics.mean(differences))
    assert result.contrast.degrees_of_freedom == ref.df
    assert result.null_boundary == boundary
    assert (result.alpha, result.direction, result.tolerated_loss) == (0.05, direction, loss)
    assert result.p_value == pytest.approx(ref.pvalue)
    assert result.confidence_bound == pytest.approx(expected_bound)
    assert result.non_inferior == (ref.pvalue < 0.05)


@pytest.mark.parametrize("design", ["paired", "independent"])
def test_no_difference_is_not_necessarily_equivalence(design: Design) -> None:
    x = [-5, 2, 9, -5, 2, 9]
    y = [9, -5, 2, 9, -5, 2]
    narrow = tost_equivalence(x, y, lower_margin=-0.2, upper_margin=0.2, design=design)
    wide = tost_equivalence(x, y, lower_margin=-20, upper_margin=20, design=design)
    assert not narrow.equivalent and wide.equivalent
    assert narrow.contrast.difference == 0
    assert asdict(wide)["contrast"]["design"] == design


def test_paired_tost_and_independent_non_inferiority_respect_margin_orientation() -> None:
    x, y = [12, 14, 18, 24, 29], [11, 12, 17, 22, 28]
    diffs = np.asarray(x) - y
    paired = tost_equivalence(x, y, lower_margin=0, upper_margin=3, design="paired")
    expected = ttest_1samp(diffs, 0)
    assert paired.equivalent
    assert paired.confidence_interval == pytest.approx(tuple(expected.confidence_interval(confidence_level=0.9)))
    benefit = non_inferiority_test(x, y, tolerated_loss=15, direction="higher", design="independent")
    cost = non_inferiority_test(y, x, tolerated_loss=15, direction="lower", design="independent")
    assert benefit.p_value == pytest.approx(cost.p_value)
    assert benefit.confidence_bound == pytest.approx(-cost.confidence_bound)
    assert benefit.non_inferior and cost.non_inferior


@pytest.mark.parametrize("bad", [[], [[1, 2]], [math.nan, 1], [math.inf, 1], ["1", "2"], [1j, 2j], [True, False]])
def test_rejects_invalid_samples(bad: list) -> None:
    with pytest.raises(DataValidationError, match="finite real numeric vector"):
        cliffs_delta(bad, [1, 2])
    with pytest.raises(DataValidationError, match="finite real numeric vector"):
        hedges_g([1, 2], bad)


def test_rejects_masked_ragged_constant_or_unmatched_data_and_invalid_hypotheses() -> None:
    with pytest.raises(DataValidationError, match="finite real numeric vector"):
        cliffs_delta(np.ma.array([1, 9], mask=[False, True]), [1, 2])
    with pytest.raises(DataValidationError, match="finite real numeric vector"):
        cliffs_delta([[1], [2, 3]], [1, 2])
    with pytest.raises(DataValidationError, match="degenerate"):
        hedges_g([0.1] * 11, [0.3] * 31)
    with pytest.raises(DataValidationError, match="same number"):
        tost_equivalence([1, 2, 3], [2, 3], lower_margin=-1, upper_margin=1, design="paired")
    with pytest.raises(DataValidationError, match="degenerate"):
        tost_equivalence([1, 2], [0, 1], lower_margin=-1, upper_margin=1, design="paired")
    with pytest.raises(DataValidationError, match="margins"):
        tost_equivalence([1, 2], [2, 3], lower_margin=1, upper_margin=1, design="independent")
    with pytest.raises(DataValidationError, match="Alpha"):
        non_inferiority_test([1, 2], [2, 3], tolerated_loss=1, direction="higher", design="paired", alpha=0.5)
    with pytest.raises(DataValidationError, match="loss"):
        non_inferiority_test([1, 2], [2, 3], tolerated_loss=-1, direction="lower", design="independent")


@pytest.mark.parametrize("scale", [1e-285, 1e285])
def test_variance_path_does_not_square_extreme_measurement_scale(scale: float) -> None:
    x, y = np.array([1., 2., 4., 5.]), np.array([0., 1., 2., 3.])
    assert hedges_g(x * scale, y * scale) == pytest.approx(hedges_g(x, y))
    base = tost_equivalence(x, y, lower_margin=-10, upper_margin=10, design="independent")
    scaled = tost_equivalence(x * scale, y * scale, lower_margin=-10 * scale, upper_margin=10 * scale,
                              design="independent")
    assert scaled.p_value == pytest.approx(base.p_value)
    assert np.asarray(scaled.confidence_interval) / scale == pytest.approx(base.confidence_interval)


def test_studentized_gap_stays_finite_when_unscaled_subtraction_would_overflow() -> None:
    x, y = [6e307, 8e307], [0., 0.]
    # The Cauchy tail (t with one df) has an independent closed-form oracle.
    expected = math.atan(1 / 24) / math.pi
    result = tost_equivalence(x, y, lower_margin=-1.7e308, upper_margin=1.7e308, design="independent")
    ni = non_inferiority_test(x, y, tolerated_loss=1.7e308, direction="higher", design="independent")
    assert result.p_lower == pytest.approx(expected)
    assert ni.p_value == pytest.approx(expected)


@pytest.mark.parametrize("boundary", [-2, 2])
def test_paired_tost_is_calibrated_at_each_boundary_under_normal_pairs(boundary: int) -> None:
    draws, alpha = 1500, 0.05
    # At these separated margins, the distant one-sided test has near-unit power.
    # Compare each boundary's false-equivalence count to a 99.9% binomial interval.
    rng = np.random.default_rng(781233 if boundary < 0 else 781237)
    pairs = rng.normal(loc=boundary, scale=1.0, size=(draws, 24))
    zeros = np.zeros(24)
    count = sum(tost_equivalence(sample, zeros, lower_margin=-2, upper_margin=2, design="paired").equivalent
                for sample in pairs)
    low, high = binom.interval(0.999, draws, alpha)
    assert low <= count <= high, (boundary, count, low, high)


def test_p_value_equal_to_alpha_does_not_reject() -> None:
    x, y = [1, 3], [0, 0]
    kwargs = {"lower_margin": -10, "upper_margin": 10, "design": "paired"}
    assert tost_equivalence(x, y, **kwargs, alpha=0.49).equivalent
    tost_p = tost_equivalence(x, y, **kwargs).p_value
    assert not tost_equivalence(x, y, **kwargs, alpha=tost_p).equivalent

    ni_p = non_inferiority_test(x, y, tolerated_loss=1, direction="higher", design="paired").p_value
    assert not non_inferiority_test(x, y, tolerated_loss=1, direction="higher", design="paired",
                                    alpha=ni_p).non_inferior
