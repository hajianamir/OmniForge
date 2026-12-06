"""Independent rational polynomial oracles for two-arm posterior decisions."""

from __future__ import annotations

from fractions import Fraction
from math import comb

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation import bayesian_experiment as sdk

Polynomial = tuple[Fraction, ...]  # ascending monomial coefficients
ONE = Fraction(1)


def _pdf(a: int, b: int) -> Polynomial:
    # Beta(a,b) is an order statistic from a+b-1 independent uniforms.
    weight = (a + b - 1) * comb(a + b - 2, a - 1)
    return (Fraction(0),) * (a - 1) + tuple(Fraction(weight * (-1)**k * comb(b - 1, k)) for k in range(b))


def _primitive(poly: Polynomial) -> Polynomial:
    return (Fraction(0), *(coefficient / power for power, coefficient in enumerate(poly, 1)))


def _evaluate(poly: Polynomial, x: Fraction) -> Fraction:
    value = Fraction(0)
    for coefficient in reversed(poly):
        value = value * x + coefficient
    return value


def _product(first: Polynomial, second: Polynomial) -> Polynomial:
    result = [Fraction(0)] * (len(first) + len(second) - 1)
    for i, lhs in enumerate(first):
        for j, rhs in enumerate(second):
            result[i + j] += lhs * rhs
    return tuple(result)


def _survival(pdf: Polynomial) -> Polynomial:
    cdf = _primitive(pdf)
    assert _evaluate(cdf, ONE) == ONE
    return (ONE, *(-coefficient for coefficient in cdf[1:]))


def _shift(poly: Polynomial, offset: Fraction) -> Polynomial:
    return tuple(sum((poly[j] * comb(j, i) * offset**(j - i) for j in range(i, len(poly))), Fraction(0))
                 for i in range(len(poly)))


def _win(first: Polynomial, second: Polynomial, margin: Fraction) -> Fraction:
    # Integral of f_X(x) times P(Y > x+m) over 0 <= x <= 1-m.
    return _evaluate(_primitive(_product(first, _shift(_survival(second), margin))), ONE - margin)


def _regret(first: Polynomial, second: Polynomial) -> Fraction:
    # E[(Y-X)+] = integral P(X < t < Y) dt, a layer-cake identity
    # distinct from the truncated first moment used by the SDK.
    return _evaluate(_primitive(_product(_primitive(first), _survival(second))), ONE)


def _compare_to_reference(
    successes: tuple[int, int], failures: tuple[int, int], priors: tuple[int, int, int, int],
    margin: Fraction, credibility: Fraction,
) -> None:
    x, y = successes
    u, v = failures
    pa, pb, pc, pd = priors
    a, b, c, d = pa + x, pb + u, pc + y, pd + v
    result = sdk.bayesian_ab_test(x, x + u, y, y + v, first_prior=(pa, pb), second_prior=(pc, pd),
                                  practical_margin=float(margin), credibility=float(credibility))
    first, second = _pdf(a, b), _pdf(c, d)
    p_second, p_first = _win(first, second, margin), _win(second, first, margin)
    regret_first, regret_second = _regret(first, second), _regret(second, first)
    lift = Fraction(c, c + d) - Fraction(a, a + b)
    assert regret_first - regret_second == lift
    expected = (p_second, p_first, ONE - p_first - p_second, regret_first, regret_second, lift)
    actual = (result.probability_second_wins, result.probability_first_wins, result.probability_within_margin,
              result.expected_regret_choose_first, result.expected_regret_choose_second, result.expected_lift)
    assert actual == pytest.approx(tuple(map(float, expected)), abs=4e-9, rel=0)
    assert (result.practical_margin, result.credibility) == (float(margin), float(credibility))
    assert 0 <= result.maximum_quadrature_error <= 5e-9
    for posterior, shapes, pdf in [(result.first, (a, b), first), (result.second, (c, d), second)]:
        assert (posterior.alpha, posterior.beta) == shapes
        assert posterior.mean == pytest.approx(float(Fraction(shapes[0], sum(shapes))), abs=1e-15)
        lower, upper = posterior.credible_interval
        assert 0 < lower < upper < 1
        cdf = _primitive(pdf)
        tail = (ONE - credibility) / 2
        assert tuple(float(_evaluate(cdf, Fraction(q))) for q in (lower, upper)) == pytest.approx(
            (float(tail), float(ONE - tail)), abs=5e-13, rel=0,
        )


@pytest.mark.parametrize("margin", [Fraction(0), Fraction(1, 9), Fraction(3, 5), Fraction(1)])
def test_asymmetric_priors_and_counts_match_exact_decision_regions(margin: Fraction) -> None:
    _compare_to_reference((2, 4), (3, 1), (2, 3, 1, 2), margin, Fraction(4, 5))


@given(successes=st.tuples(st.integers(0, 5), st.integers(0, 5)),
       failures=st.tuples(st.integers(0, 5), st.integers(0, 5)),
       priors=st.tuples(*(st.integers(1, 4) for _ in range(4))),
       margin=st.sampled_from([Fraction(0), Fraction(1, 200), Fraction(1, 9), Fraction(3, 5), Fraction(1)]),
       credibility=st.sampled_from([Fraction(1, 2), Fraction(4, 5), Fraction(19, 20), Fraction(99, 100)]))
@settings(max_examples=64, derandomize=True, deadline=None)
def test_beta_ab_matches_rational_masses_and_receives_marginal_quantiles(
    successes: tuple[int, int], failures: tuple[int, int], priors: tuple[int, int, int, int],
    margin: Fraction, credibility: Fraction,
) -> None:
    _compare_to_reference(successes, failures, priors, margin, credibility)


@pytest.mark.parametrize("margin", [-0.001, 1.01, float("nan"), float("inf")])
def test_bayesian_margin_rejects_out_of_range_or_nonfinite_inputs(margin: float) -> None:
    with pytest.raises(DataValidationError, match="practical margin"):
        sdk.bayesian_ab_test(0, 0, 0, 0, practical_margin=margin)


@pytest.mark.parametrize("fault", ["overlapping-win-tails", "inconsistent-regret"])
def test_bayesian_result_fails_closed_on_each_numerical_invariant_independently(fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Both arms have the same posterior mean. Inject a failure in one
    # inequality while keeping the other invariant satisfied.
    crossed = iter(((0.7, 0.1, 1e-12), (0.6, 0.1, 2e-12)) if fault == "overlapping-win-tails"
                   else ((0.45, 0.1, 1e-12), (0.45, 0.2, 2e-12)))
    monkeypatch.setattr(sdk, "_cross_integrals", lambda *_args: next(crossed))
    with pytest.raises(DataValidationError, match="numerically inconsistent"):
        sdk.bayesian_ab_test(0, 0, 0, 0, practical_margin=0.05)
