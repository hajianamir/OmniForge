"""Anytime-valid Bernoulli monitoring under explicitly stated sampling assumptions."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.special import betaln

from omniforge.core.exceptions import DataValidationError


@dataclass(frozen=True, slots=True)
class BernoulliConfidenceSequence:
    successes: int
    trials: int
    lower: float
    upper: float
    confidence_level: float


@dataclass(frozen=True, slots=True)
class BernoulliSPRTResult:
    trials: int
    successes: int
    status: Literal["continue", "reject_null", "reject_alternative"]
    log_likelihood_ratio: float
    lower_boundary: float
    upper_boundary: float
    null_probability: float
    alternative_probability: float
    alpha: float
    beta: float


def _counts(successes: int, trials: int) -> tuple[int, int]:
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in (successes, trials)):
        raise DataValidationError("Bernoulli counts must be integers.")
    successes, trials = int(successes), int(trials)
    if not 0 <= successes <= trials <= 10**9:
        raise DataValidationError("Bernoulli counts require 0 ≤ successes ≤ trials ≤ 1 billion.")
    return successes, trials


def _open_probability(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0 < value < 1:
        raise DataValidationError(f"{name} must be strictly between zero and one.")


def bernoulli_confidence_sequence(
    successes: int, trials: int, *, alpha: float = 0.05,
) -> BernoulliConfidenceSequence:
    """Invert a Beta(1/2, 1/2) mixture likelihood-ratio martingale.

    Under iid Bernoulli observations with an unchanged probability, Ville's
    inequality controls the probability of ever falsely excluding that value
    by alpha. Counts must represent the same stream's cumulative prefix, not
    a retrospective subset. The sequence is not an interval on a difference,
    does not handle drift, and does not split alpha across multiple streams.
    """
    s, n = _counts(successes, trials)
    _open_probability(alpha, "Alpha")
    if n == 0:
        return BernoulliConfidenceSequence(s, n, 0, 1, 1 - alpha)
    failures = n - s
    log_mix = float(betaln(s + 0.5, failures + 0.5) - betaln(0.5, 0.5))
    log_cutoff = -math.log(alpha)
    mle = s / n

    def log_e(p: float) -> float:
        if (s and p == 0) or (failures and p == 1):
            return math.inf
        ll = (s * math.log(p) if s else 0) + (failures * math.log1p(-p) if failures else 0)
        return log_mix - ll

    # Retain the outer brackets to avoid understating the accepted interval
    # when a root lies between representable floats.
    lo, hi = 0.0, mle
    for _ in range(64):
        middle = (lo + hi) / 2
        if log_e(middle) > log_cutoff:
            lo = middle
        else:
            hi = middle
    lower = lo
    lo, hi = mle, 1.0
    for _ in range(64):
        middle = (lo + hi) / 2
        if log_e(middle) > log_cutoff:
            hi = middle
        else:
            lo = middle
    return BernoulliConfidenceSequence(s, n, lower, hi, 1 - alpha)


def bernoulli_sprt(
    observations: Iterable[bool | int], *, null_probability: float, alternative_probability: float,
    alpha: float = 0.05, beta: float = 0.2,
) -> BernoulliSPRTResult:
    """Consume an ordered Bernoulli stream until either simple hypothesis is rejected.

    Uses conservative Ville boundaries 1/alpha and beta on the likelihood
    ratio, not Wald's nominal overshoot approximation. Type I is bounded by
    alpha at the simple null, and type II by beta at the simple alternative.
    Reaching the end without crossing a boundary is inconclusive. Specifying
    hypotheses or resetting a stream after examining results voids the claim.
    """
    _open_probability(null_probability, "The null probability")
    _open_probability(alternative_probability, "The alternative probability")
    _open_probability(alpha, "Alpha")
    _open_probability(beta, "Beta")
    if null_probability == alternative_probability:
        raise DataValidationError("SPRT requires distinct, pre-specified null and alternative probabilities.")
    up = math.log(alternative_probability) - math.log(null_probability)
    down = math.log1p(-alternative_probability) - math.log1p(-null_probability)
    lower, upper = math.log(beta), -math.log(alpha)
    status: Literal["continue", "reject_null", "reject_alternative"] = "continue"
    trials = successes = 0
    llr = 0.0
    for value in observations:
        if not isinstance(value, (int, np.integer, bool, np.bool_)) or value not in (0, 1):
            raise DataValidationError("SPRT observations must be binary and in observation order.")
        trials += 1
        successes += int(value)
        llr = successes * up + (trials - successes) * down
        if llr >= upper:
            status = "reject_null"
            break
        if llr <= lower:
            status = "reject_alternative"
            break
    return BernoulliSPRTResult(trials, successes, status, llr, lower, upper,
                               null_probability, alternative_probability, alpha, beta)
