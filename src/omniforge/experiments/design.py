"""Pre-registered A/B/n allocation, SRM and pre-treatment CUPED adjustment."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import accumulate

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import chi2

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import numeric_array, validate_alignment


def _identifier(value: str, role: str) -> None:
    if not isinstance(value, str) or not 1 <= len(value) <= 256 or value != value.strip():
        raise DataValidationError(f"{role} must be a nonempty identifier of at most 256 characters without surrounding whitespace.")
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise DataValidationError(f"{role} must be valid UTF-8.") from exc


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise DataValidationError("Experiment event times must be timezone-aware datetimes.")
    return value.astimezone(UTC)


def _bytes(values: Sequence[str]) -> bytes:
    return json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ExperimentDesign:
    """Fixed assignment weights for one isolated experiment version."""

    experiment_id: str
    allocations: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        _identifier(self.experiment_id, "Experiment ID")
        if not isinstance(self.allocations, tuple) or not 2 <= len(self.allocations) <= 100:
            raise DataValidationError("Specify allocations as a tuple containing two to 100 arms.")
        seen: set[str] = set()
        for item in self.allocations:
            if not isinstance(item, tuple) or len(item) != 2:
                raise DataValidationError("Specify every allocation as an immutable (arm, weight) pair.")
            arm, weight = item
            _identifier(arm, "Arm ID")
            if arm in seen or isinstance(weight, bool) or not isinstance(weight, int) or not 1 <= weight <= 10**9:
                raise DataValidationError("Arms must be unique and allocation weights positive bounded integers.")
            seen.add(arm)

    @property
    def fingerprint(self) -> str:
        """Hash the ordered allocation, scope and algorithm version."""
        return hashlib.sha256(_bytes(["omniforge-hmac-sha256-v1", self.experiment_id,
                                      *(v for arm, weight in self.allocations for v in (arm, str(weight)))])).hexdigest()


def _key(key: bytes) -> None:
    if not isinstance(key, bytes) or len(key) < 32:
        raise DataValidationError("An experiment assignment key must contain at least 32 secret bytes.")


def _unit_digest(design: ExperimentDesign, key: bytes, unit_id: str) -> str:
    _key(key)
    _identifier(unit_id, "Unit ID")
    return hmac.digest(key, _bytes(["unit-v1", design.experiment_id, unit_id]), "sha256").hex()


def assign_arm(design: ExperimentDesign, key: bytes, unit_id: str) -> str:
    """Assign using a secret-keyed uniform bucket independent of Python's RNG."""
    _key(key)
    _identifier(unit_id, "Unit ID")
    total = sum(weight for _, weight in design.allocations)
    limit = 2**256 - (2**256 % total)
    counter = 0
    while True:
        raw = hmac.digest(key, _bytes(["assignment-v1", design.fingerprint, unit_id, str(counter)]), "sha256")
        number = int.from_bytes(raw, "big")
        if number < limit:
            bucket = number % total
            break
        counter += 1
    for (arm, _), boundary in zip(design.allocations, accumulate(w for _, w in design.allocations), strict=True):
        if bucket < boundary:
            return arm
    raise AssertionError("A validated allocation always contains the assigned bucket.")


@dataclass(frozen=True, slots=True)
class SampleRatioMismatch:
    statistic: float
    p_value: float
    degrees_of_freedom: int
    assigned: int
    expected_counts: tuple[float, ...]
    observed_counts: tuple[int, ...]
    arm_order: tuple[str, ...]


def sample_ratio_mismatch(design: ExperimentDesign, observed: Mapping[str, int]) -> SampleRatioMismatch:
    """Fixed-horizon Pearson SRM for counts of independent assigned units.

    Use exposure/assignment counts, not only outcome-complete units. The
    asymptotic reference is declined if any expected count is below five.
    Repeated monitoring requires a separate error-spending strategy.
    """
    names = tuple(arm for arm, _ in design.allocations)
    if set(observed) != set(names):
        raise DataValidationError("SRM counts must explicitly include exactly the registered arms.")
    counts = tuple(observed[arm] for arm in names)
    if any(isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, np.integer)) or not 0 <= c <= 10**12 for c in counts):
        raise DataValidationError("SRM counts must be nonnegative bounded integers.")
    counts = tuple(int(c) for c in counts)
    total = sum(counts)
    weights = sum(weight for _, weight in design.allocations)
    expected = tuple(total * weight / weights for _, weight in design.allocations)
    if min(expected) < 5:
        raise DataValidationError("SRM requires an expected count of at least five in every arm.")
    value = math.fsum((count - target) ** 2 / target for count, target in zip(counts, expected, strict=True))
    df = len(names) - 1
    return SampleRatioMismatch(value, float(chi2.sf(value, df)), df, total, expected, counts, names)


@dataclass(frozen=True, slots=True)
class CupedAdjustment:
    coefficient: float
    center: float
    reference_ended_at: datetime
    reference_ids: frozenset[str]

    def adjust(
        self, outcomes: pd.Series, covariate: pd.Series, *, measured_at: pd.Series, assigned_at: pd.Series,
    ) -> pd.Series:
        """Adjust on held-out units whose covariates were logged before assignment."""
        validate_alignment(outcomes, covariate, measured_at, assigned_at)
        ids = _ids(outcomes)
        if not ids.isdisjoint(self.reference_ids):
            raise DataValidationError("CUPED reference units must be disjoint from experiment units.")
        for measured, assigned in zip(measured_at, assigned_at, strict=True):
            exposure = _utc(assigned)
            if _utc(measured) >= exposure or self.reference_ended_at >= exposure:
                raise DataValidationError("CUPED reference data and covariates must precede assignment.")
        y = numeric_array(outcomes, dimensions=(1,), minimum_rows=1)
        x = numeric_array(covariate, dimensions=(1,), minimum_rows=1)
        adjusted = y - self.coefficient * (x - self.center)
        if not np.isfinite(adjusted).all():
            raise DataValidationError("CUPED adjusted values are unrepresentable; rescale the inputs.")
        return pd.Series(adjusted, index=outcomes.index, name=outcomes.name)


def _ids(series: pd.Series) -> frozenset[str]:
    if not isinstance(series, pd.Series) or not series.index.is_unique:
        raise DataValidationError("CUPED requires labelled rows with unique reference or experiment unit IDs.")
    ids = frozenset(series.index)
    for unit in ids:
        _identifier(unit, "Unit ID")
    return ids


def _center(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return values - values.mean()


def fit_cuped(reference_outcomes: pd.Series, reference_covariate: pd.Series, *, ended_at: datetime) -> CupedAdjustment:
    """Fit a common CUPED slope on an independent, pre-experiment reference cohort.

    Callers must establish that this historical outcome/covariate relationship
    is relevant and the timestamps represent actual measurement, not an
    ingestion surrogate. Do not fit separate coefficients per treatment arm.
    """
    validate_alignment(reference_outcomes, reference_covariate)
    ids = _ids(reference_outcomes)
    end = _utc(ended_at)
    y = numeric_array(reference_outcomes, dimensions=(1,), minimum_rows=3)
    x = numeric_array(reference_covariate, dimensions=(1,), minimum_rows=3)
    centered = _center(x)
    denominator = float(centered @ centered)
    if not math.isfinite(denominator) or denominator <= 0 or float(np.ptp(x)) == 0:
        raise DataValidationError("The CUPED reference covariate has no usable variation.")
    coefficient = float(centered @ _center(y) / denominator)
    if not math.isfinite(coefficient):
        raise DataValidationError("The CUPED coefficient is unrepresentable; rescale the inputs.")
    return CupedAdjustment(coefficient, float(x.mean()), end, ids)
