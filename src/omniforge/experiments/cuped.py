"""Frozen historical CUPED fits and fixed-horizon contrasts."""

from __future__ import annotations

import hmac
import math
from dataclasses import dataclass
from datetime import datetime
from uuid import RFC_4122, UUID

import pandas as pd
from scipy.stats import t

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation.mean_inference import _mean_contrast
from omniforge.experiments.design import CupedAdjustment, ExperimentDesign, _bytes, _unit_digest, _utc, fit_cuped

MAX_CUPED_HISTORY = 2_000
MAX_CUPED_ASSIGNMENTS = 10_000
MAX_CUPED_COVARIATE = 1_000_000


def cuped_unit_ref(value: str) -> str:
    try:
        unit = UUID(value)
        if unit.variant != RFC_4122 or unit.version != 4:
            raise ValueError
    except (AttributeError, TypeError, ValueError) as exc:
        raise DataValidationError("CUPED requires an opaque UUID v4 unit reference.") from exc
    return str(unit)


def checked_covariate(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not -MAX_CUPED_COVARIATE <= value <= MAX_CUPED_COVARIATE:
        raise DataValidationError("CUPED requires a finite covariate between -1,000,000 and 1,000,000; choose its scale in advance.")
    return float(value) or 0.0


@dataclass(frozen=True, slots=True)
class HistoricalPair:
    unit_id: str
    covariate: float
    outcome: int


@dataclass(frozen=True, slots=True, repr=False)
class CupedRegistration:
    """Attested historical pairs; raw row data is never persisted by the ledger."""

    covariate_name: str
    closed_at: datetime
    target_assignments: int
    confidence: float
    rows: tuple[HistoricalPair, ...]

    def freeze(self, design: ExperimentDesign, key: bytes) -> tuple[CupedPlan, tuple[str, ...]]:
        if len(design.allocations) != 2:
            raise DataValidationError("CUPED requires exactly two pre-registered arms.")
        closed = _utc(self.closed_at)
        if not 3 <= len(self.rows) <= MAX_CUPED_HISTORY:
            raise DataValidationError("CUPED requires 3 to 2,000 historical pairs.")
        pairs: dict[str, tuple[float, int]] = {}
        for row in self.rows:
            token = _unit_digest(design, key, cuped_unit_ref(row.unit_id))
            if token in pairs:
                raise DataValidationError("CUPED requires unique historical unit references.")
            if type(row.outcome) is not int or row.outcome not in (0, 1):
                raise DataValidationError("CUPED historical outcomes must be binary integers.")
            pairs[token] = checked_covariate(row.covariate), row.outcome
        tokens = tuple(sorted(pairs))
        fit = fit_cuped(pd.Series([pairs[k][1] for k in tokens], index=list(tokens)),
                        pd.Series([pairs[k][0] for k in tokens], index=list(tokens)), ended_at=closed)
        digest = hmac.digest(key, _bytes(["cuped-history-v1", design.experiment_id, closed.isoformat(),
                                          *(v for k in tokens for v in (k, pairs[k][0].hex(), str(pairs[k][1])))]), "sha256").hex()
        return CupedPlan(self.covariate_name, closed, self.target_assignments, self.confidence,
                         fit.coefficient, fit.center, len(tokens), digest), tokens


@dataclass(frozen=True, slots=True)
class CupedPlan:
    covariate_name: str
    closed_at: datetime
    target_assignments: int
    confidence: float
    coefficient: float
    center: float
    reference_rows: int
    history_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.covariate_name, str) or not 1 <= len(self.covariate_name.strip()) <= 96 or self.covariate_name.strip() != self.covariate_name:
            raise DataValidationError("Name the CUPED covariate using 1 to 96 characters and no surrounding spaces.")
        if (type(self.target_assignments) is not int or not 4 <= self.target_assignments <= MAX_CUPED_ASSIGNMENTS
                or isinstance(self.confidence, bool) or not 0.5 < self.confidence < 1):
            raise DataValidationError("CUPED requires a fixed enrollment cap from 4 to 10,000 and confidence strictly between 0.5 and 1.")
        if (not math.isfinite(self.coefficient) or not math.isfinite(self.center)
                or type(self.reference_rows) is not int or not 3 <= self.reference_rows <= MAX_CUPED_HISTORY
                or not isinstance(self.history_digest, str) or len(self.history_digest) != 64
                or any(c not in "0123456789abcdef" for c in self.history_digest)):
            raise DataValidationError("The CUPED historical fit is invalid.")
        _utc(self.closed_at)


@dataclass(frozen=True, slots=True)
class CupedObservation:
    token: str
    arm: str
    value: int
    covariate: float
    captured_at: datetime
    assigned_at: datetime


@dataclass(frozen=True, slots=True)
class CupedContrast:
    first_arm: str
    second_arm: str
    first_size: int
    second_size: int
    first_rate: float
    second_rate: float
    raw_difference: float
    adjusted_difference: float
    standard_error: float
    degrees_of_freedom: float
    confidence_interval: tuple[float, float]
    p_value: float


def compute_cuped(
    plan: CupedPlan, reference_tokens: frozenset[str], observations: tuple[CupedObservation, ...], arms: tuple[str, str],
) -> CupedContrast:
    """Return a conditional Welch contrast of a separately trained adjustment."""
    if (len(observations) != plan.target_assignments or len(reference_tokens) != plan.reference_rows
            or arms[0] == arms[1] or any(row.arm not in arms or type(row.value) is not int or row.value not in (0, 1)
                                       for row in observations)):
        raise DataValidationError("CUPED requires the complete registered cohort with valid binary outcomes and arm labels.")
    index = [row.token for row in observations]
    y = pd.Series([row.value for row in observations], index=index)
    adjusted = CupedAdjustment(plan.coefficient, plan.center, plan.closed_at, reference_tokens).adjust(
        y, pd.Series([row.covariate for row in observations], index=index),
        measured_at=pd.Series([row.captured_at for row in observations], index=index),
        assigned_at=pd.Series([row.assigned_at for row in observations], index=index),
    )
    first = [row.arm == arms[0] for row in observations]
    second = [row.arm == arms[1] for row in observations]
    result = _mean_contrast(adjusted[first], adjusted[second], "independent")
    radius = float(t.isf((1 - plan.confidence) / 2, result.degrees_of_freedom)) * result.standard_error
    bounds = (result.difference - radius, result.difference + radius)
    statistic = abs(result.difference) / result.standard_error
    if not all(math.isfinite(value) for value in (*bounds, statistic)):
        raise DataValidationError("The CUPED interval is not representable at this scale.")
    first_rate, second_rate = float(y[first].mean()), float(y[second].mean())
    return CupedContrast(*arms, result.first_size, result.second_size, first_rate, second_rate, first_rate - second_rate,
                        result.difference, result.standard_error, result.degrees_of_freedom, bounds,
                        float(2 * t.sf(statistic, result.degrees_of_freedom)))
