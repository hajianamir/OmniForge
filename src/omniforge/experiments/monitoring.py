"""Prerequisites and immutable configuration for one sequential experiment stream."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from omniforge.core.exceptions import DataValidationError

MAX_MONITORING_TRIALS = 100_000
MIN_MONITORING_ERROR = 0.001
MAX_MONITORING_ERROR = 0.5
MIN_MONITORING_PROBABILITY = 0.000001


def _in_range(value: float | None, lower: float, upper: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and lower <= value <= upper


@dataclass(frozen=True, slots=True)
class SequentialMonitoringPlan:
    """Select one method and arm before any enrollment into a new design.

    This describes a single Bernoulli rate, not a treatment-effect estimand.
    Validity requires unchanged iid Bernoulli outcomes from eligible units
    under a fixed outcome definition; registration cannot enforce those facts.
    """

    arm: str
    method: Literal["confidence_sequence", "sprt"]
    max_trials: int
    alpha: float
    beta: float | None = None
    null_probability: float | None = None
    alternative_probability: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.arm, str) or not self.arm:
            raise DataValidationError("Monitoring requires a registered arm.")
        if type(self.max_trials) is not int or not 1 <= self.max_trials <= MAX_MONITORING_TRIALS:
            raise DataValidationError(f"Monitoring requires a trial limit between 1 and {MAX_MONITORING_TRIALS:,}.")
        if not _in_range(self.alpha, MIN_MONITORING_ERROR, MAX_MONITORING_ERROR):
            raise DataValidationError("Monitoring alpha must be between 0.001 and 0.5.")
        if self.method == "confidence_sequence":
            if any(value is not None for value in (self.beta, self.null_probability, self.alternative_probability)):
                raise DataValidationError("A confidence sequence does not accept SPRT parameters.")
        elif self.method == "sprt":
            if not _in_range(self.beta, MIN_MONITORING_ERROR, MAX_MONITORING_ERROR):
                raise DataValidationError("Monitoring beta must be between 0.001 and 0.5.")
            if not all(_in_range(value, MIN_MONITORING_PROBABILITY, 1 - MIN_MONITORING_PROBABILITY)
                       for value in (self.null_probability, self.alternative_probability)):
                raise DataValidationError("SPRT monitoring requires two probabilities between 0.000001 and 0.999999.")
            if self.null_probability == self.alternative_probability:
                raise DataValidationError("SPRT monitoring requires distinct null and alternative probabilities.")
        else:
            raise DataValidationError("Unknown sequential monitoring method.")


@dataclass(frozen=True, slots=True)
class SequentialMonitoringPrefix:
    """One committed, bounded prefix in assignment order, without unit identifiers."""

    plan: SequentialMonitoringPlan
    outcomes: tuple[int, ...]
    state: Literal["accepting", "blocked_by_missing_outcome", "trial_limit_reached"]
