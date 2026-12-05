"""Beta–Binomial two-arm experimentation with a deterministic posterior oracle."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.special import betainc, betaincc, betaincinv

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation.sequential import _counts, _open_probability


@dataclass(frozen=True, slots=True)
class BetaPosterior:
    alpha: float
    beta: float
    mean: float
    credible_interval: tuple[float, float]


@dataclass(frozen=True, slots=True)
class BayesianABResult:
    first: BetaPosterior
    second: BetaPosterior
    expected_lift: float
    practical_margin: float
    probability_second_wins: float
    probability_first_wins: float
    probability_within_margin: float
    expected_regret_choose_first: float
    expected_regret_choose_second: float
    credibility: float
    maximum_quadrature_error: float


def _posterior(successes: int, trials: int, prior: tuple[float, float], level: float) -> BetaPosterior:
    s, n = _counts(successes, trials)
    alpha, beta = prior
    if not all(math.isfinite(v) and 0.5 <= v <= 10**6 for v in (alpha, beta)) or n > 10**7:
        raise DataValidationError("Beta shapes must be in [0.5, 10⁶] and the sample count at most 10⁷ per arm.")
    a, b = float(alpha + s), float(beta + n - s)
    tail = (1 - level) / 2
    interval = float(betaincinv(a, b, tail)), float(betaincinv(a, b, 1 - tail))
    return BetaPosterior(a, b, a / (a + b), interval)


def _cross_integrals(first: BetaPosterior, second: BetaPosterior, margin: float) -> tuple[float, float, float]:
    """Integrate strict win probability and positive lift over the first arm's quantile."""
    a, b = first.alpha, first.beta
    c, d = second.alpha, second.beta

    def quantile(u: float) -> float:
        return float(betaincinv(a, b, u))

    def win(u: float) -> float:
        threshold = min(1.0, quantile(u) + margin)
        return float(betaincc(c, d, threshold))

    def regret(u: float) -> float:
        x = quantile(u)
        return max(0.0, float(second.mean * betaincc(c + 1, d, x) - x * betaincc(c, d, x)))

    # Supply breakpoints at the second arm's transition range, expressed in
    # first-arm quantiles. This avoids falsely converging on sharp CDF steps.
    anchors = betaincinv(c, d, np.array([1e-8, 1e-5, 0.001, 0.05, 0.5, 0.95, 0.999, 1 - 1e-5, 1 - 1e-8]))

    def points(shift: float) -> list[float]:
        pivots = np.concatenate((anchors - shift, [1 - shift]))
        values = betainc(a, b, np.clip(pivots, 0, 1))
        result: list[float] = []
        for p in sorted(values):
            z = 2 / math.pi * math.asin(math.sqrt(p)) if p <= 0.5 else 1 - 2 / math.pi * math.asin(math.sqrt(1 - p))
            if 1e-7 < z < 1 - 1e-7 and (not result or z - result[-1] > 1e-12):
                result.append(z)
        return result

    # u = sin²(πz/2) vanishes quadratically at the endpoints after
    # reflection. Its Jacobian damps the beta quantile's endpoint slopes.
    def uniform_mass(z: float) -> float:
        return math.pi / 2 * math.sin(math.pi * z)

    def uniform_probability(z: float) -> float:
        distance = min(z, 1 - z)
        tail = math.sin(math.pi * distance / 2)**2
        return tail if z <= 0.5 else 1 - tail

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            probability, err_p = quad(lambda z: win(uniform_probability(z)) * uniform_mass(z),
                                      0, 1, points=points(margin), epsabs=2e-10, epsrel=2e-9, limit=180)
            loss, err_l = quad(lambda z: regret(uniform_probability(z)) * uniform_mass(z),
                               0, 1, points=points(0), epsabs=2e-10, epsrel=2e-9, limit=180)
    except IntegrationWarning as exc:
        raise DataValidationError("Bayesian A/B quadrature did not converge to the required accuracy.") from exc
    error = float(max(err_p, err_l))
    if not all(math.isfinite(v) for v in (probability, loss, error)) or error > 5e-9:
        raise DataValidationError("Bayesian A/B quadrature did not converge to the required accuracy.")
    return float(np.clip(probability, 0, 1)), float(loss), error


def bayesian_ab_test(
    first_successes: int, first_trials: int, second_successes: int, second_trials: int, *,
    first_prior: tuple[float, float] = (1, 1), second_prior: tuple[float, float] = (1, 1),
    practical_margin: float = 0, credibility: float = 0.95,
) -> BayesianABResult:
    """Independent Beta posteriors for two Bernoulli arms; greater is better.

    Win probabilities require the named arm to exceed the other by more than
    the practical margin. Regret averages the positive *raw* loss from choosing
    that arm rather than the better arm. Arm credible intervals are marginal.
    Posterior probabilities are not frequentist p-values, and do not certify
    random assignment, an error-spending policy, or a data-dependent prior.
    """
    _open_probability(credibility, "Credibility")
    if not math.isfinite(practical_margin) or not 0 <= practical_margin <= 1:
        raise DataValidationError("The practical margin must be in [0, 1].")
    first = _posterior(first_successes, first_trials, first_prior, credibility)
    second = _posterior(second_successes, second_trials, second_prior, credibility)
    p_second, regret_first, err_first = _cross_integrals(first, second, practical_margin)
    p_first, regret_second, err_second = _cross_integrals(second, first, practical_margin)
    inside = 1 - p_first - p_second
    lift = second.mean - first.mean
    error = max(err_first, err_second)
    tolerance = 2 * error + 1e-9
    if inside < -tolerance or abs((regret_first - regret_second) - lift) > tolerance:
        raise DataValidationError("Bayesian A/B posterior integrals are numerically inconsistent.")
    return BayesianABResult(first, second, lift, practical_margin, p_second, p_first, max(0.0, inside),
                            regret_first, regret_second, credibility, error)
