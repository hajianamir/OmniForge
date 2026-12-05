"""Explicit fixed-horizon two-sample inference on the active Workbench study."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from omniforge.api.auth import require_permission
from omniforge.api.studios.study_inputs import InferenceCohort, category_labels
from omniforge.core.exceptions import DataValidationError
from omniforge.core.types import Principal
from omniforge.evaluation.bootstrap import BootstrapInterval, bca_interval, cluster_bootstrap_interval
from omniforge.evaluation.mean_inference import (
    Direction,
    EquivalenceResult,
    NonInferiorityResult,
    cliffs_delta,
    hedges_g,
    non_inferiority_test,
    tost_equivalence,
)
from omniforge.ui.state import StudySnapshot, study_lock

router = APIRouter(tags=["workbench-s04"])
MAX_STUDY_ROWS = 250_000
MAX_BOOTSTRAP_ROWS = 10_000
MAX_RESAMPLED_ROWS = 12_000_000
MIN_BOOTSTRAP_CLUSTERS = 6
Column = Annotated[str, Field(min_length=1, max_length=512)]
GroupLabel = Annotated[str, Field(min_length=1, max_length=256)]
Alpha = Annotated[float, Field(strict=True, gt=0, lt=0.5)]
FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]
Reader = Annotated[Principal, Depends(require_permission("data:read"))]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class PairedColumns(_Request):
    design: Literal["paired"]
    first_column: Column
    second_column: Column


class IndependentGroups(_Request):
    design: Literal["independent"]
    outcome_column: Column
    group_column: Column
    first_group: GroupLabel
    second_group: GroupLabel


SampleRequest = Annotated[PairedColumns | IndependentGroups, Field(discriminator="design")]


class EffectRequest(_Request):
    method: Literal["cliffs_delta", "hedges_g"]


class EquivalenceRequest(_Request):
    method: Literal["equivalence"]
    alpha: Alpha
    lower_margin: FiniteNumber
    upper_margin: FiniteNumber


class NonInferiorityRequest(_Request):
    method: Literal["non_inferiority"]
    alpha: Alpha
    tolerated_loss: Annotated[FiniteNumber, Field(ge=0)]
    direction: Direction


class _BootstrapRequest(_Request):
    confidence: Annotated[float, Field(strict=True, gt=0, lt=1)]
    draws: Annotated[int, Field(strict=True, ge=100, le=5_000)]
    seed: Annotated[int, Field(strict=True, ge=0, lt=2**32)]


class BCaRequest(_BootstrapRequest):
    method: Literal["bca"]


class ClusterBootstrapRequest(_BootstrapRequest):
    method: Literal["cluster_percentile"]
    cluster_column: Column


AnalysisRequest = Annotated[
    EffectRequest | EquivalenceRequest | NonInferiorityRequest | BCaRequest | ClusterBootstrapRequest,
    Field(discriminator="method"),
]

class ComparisonRequest(_Request):
    sample: SampleRequest
    analysis: AnalysisRequest
    confirmed_design: StrictBool


class SampleDisclosure(BaseModel):
    design: Literal["independent", "paired"]
    study_rows: int
    first_size: int
    second_size: int
    rows_in_other_groups: int


class EffectResult(BaseModel):
    estimate: float


class _ComparisonResponse(BaseModel):
    sample: SampleDisclosure
    order: Literal["first_minus_second"] = "first_minus_second"


class EffectResponse(_ComparisonResponse):
    method: Literal["cliffs_delta", "hedges_g"]
    result: EffectResult


class EquivalenceResponse(_ComparisonResponse):
    method: Literal["equivalence"] = "equivalence"
    result: EquivalenceResult


class NonInferiorityResponse(_ComparisonResponse):
    method: Literal["non_inferiority"] = "non_inferiority"
    result: NonInferiorityResult


class BootstrapResponse(_ComparisonResponse):
    method: Literal["bca", "cluster_percentile"]
    resampling_unit: Literal["matched_pair", "cluster"]
    seed: int
    result: BootstrapInterval


ComparisonResponse = Annotated[
    EffectResponse | EquivalenceResponse | NonInferiorityResponse | BootstrapResponse, Field(discriminator="method"),
]

@dataclass(frozen=True, slots=True)
class _StudySamples:
    first: NDArray[np.generic]
    second: NDArray[np.generic]
    disclosure: SampleDisclosure
    row_mask: NDArray[np.bool_] | None


def _wb() -> Any:
    from omniforge.api import workbench

    return workbench


def _columns(frame: pd.DataFrame, first: str, second: str) -> tuple[pd.Series, pd.Series]:
    if first == second or not frame.columns.is_unique or first not in frame or second not in frame:
        raise DataValidationError("Select two distinct, available analysis columns.")
    return frame[first], frame[second]


def _measurements(series: pd.Series) -> NDArray[np.generic]:
    if not len(series):
        raise DataValidationError("Each selected group must have observations.")
    if series.isna().any():
        raise DataValidationError("Participating rows have missing measurements; no rows were removed automatically.")
    if pd.api.types.is_integer_dtype(series.dtype):
        dtype = np.uint64 if pd.api.types.is_unsigned_integer_dtype(series.dtype) else np.int64
        return np.asarray(series.to_numpy(dtype=dtype, copy=True))
    if pd.api.types.is_float_dtype(series.dtype):
        values = np.asarray(series.to_numpy(copy=True))
        if values.dtype.kind != "f":
            values = np.asarray(series.to_numpy(dtype=np.float64, copy=True))
        if np.isfinite(values).all():
            return values
    raise DataValidationError("The comparison requires finite real numeric measurement columns.")


def _samples(frame: pd.DataFrame, request: SampleRequest) -> _StudySamples:
    n_rows = len(frame)
    if not frame.index.is_unique:
        raise DataValidationError("Comparison requires unique row identities and one row per unit or matched pair.")
    other_rows = 0
    row_mask = None
    if isinstance(request, PairedColumns):
        first, second = _columns(frame, request.first_column, request.second_column)
        x, y = _measurements(first), _measurements(second)
    else:
        outcome, groups = _columns(frame, request.outcome_column, request.group_column)
        if request.first_group == request.second_group or not request.first_group.strip() or not request.second_group.strip():
            raise DataValidationError("Enter two distinct, nonblank group labels.")
        labels = category_labels(groups, "Group membership")
        is_first, is_second = labels.eq(request.first_group), labels.eq(request.second_group)
        x, y = _measurements(outcome[is_first]), _measurements(outcome[is_second])
        row_mask = (is_first | is_second).to_numpy(dtype=bool, copy=True)
        other_rows = n_rows - len(x) - len(y)
    return _StudySamples(x, y, SampleDisclosure(design=request.design, study_rows=n_rows, first_size=len(x),
                                                 second_size=len(y), rows_in_other_groups=other_rows), row_mask)


def _paired_differences(first: NDArray[np.generic], second: NDArray[np.generic]) -> NDArray[np.float64]:
    error = DataValidationError("Paired differences cannot be represented safely in float64; rescale the measurements.")
    if first.dtype.kind == second.dtype.kind == "f" and max(first.dtype.itemsize, second.dtype.itemsize) <= 8:
        with np.errstate(over="ignore", invalid="ignore"):
            differences = first.astype(np.float64) - second.astype(np.float64)
    else:
        def exact(value: np.generic) -> int | Fraction:
            if isinstance(value, np.integer):
                return int(value)
            if isinstance(value, np.floating):
                return Fraction(*value.as_integer_ratio())
            raise error

        def difference(a: np.generic, b: np.generic) -> float:
            delta = exact(a) - exact(b)
            value = float(delta)
            is_integral = isinstance(delta, int) or delta.denominator == 1
            if (value == 0 and delta != 0) or (is_integral and int(value) != delta):
                raise error
            return value

        try:
            differences = np.fromiter((difference(a, b) for a, b in zip(first, second, strict=True)),
                                      dtype=np.float64, count=len(first))
        except OverflowError as exc:
            raise error from exc
    if not np.isfinite(differences).all():
        raise error
    if differences.min() == differences.max():
        raise DataValidationError("The paired differences are constant; the bootstrap interval is unavailable.")
    return differences


def _sample_mean(rows: NDArray[np.float64]) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(rows.mean())
    if math.isfinite(mean):
        return mean
    scale = float(np.abs(rows).max())
    return float((rows / scale).mean()) * scale


def _bootstrap_comparison(
    samples: _StudySamples, analysis: BCaRequest | ClusterBootstrapRequest, clusters: NDArray[np.object_] | None,
) -> BootstrapResponse:
    n = len(samples.first)
    if isinstance(analysis, ClusterBootstrapRequest):
        if clusters is None:
            raise DataValidationError("Cluster bootstrap requires one cluster label per matched row.")
        sizes = pd.Series(clusters).value_counts(sort=False)
        if len(sizes) < MIN_BOOTSTRAP_CLUSTERS:
            raise DataValidationError(f"Workbench cluster bootstrap requires at least {MIN_BOOTSTRAP_CLUSTERS} independent clusters.")
        # The largest cluster can be drawn in every position. Check the
        # worst case, not just the expected resample size, before drawing.
        if int(sizes.max()) * len(sizes) * analysis.draws > MAX_RESAMPLED_ROWS:
            raise DataValidationError("Cluster bootstrap exceeds the resampling work limit; reduce draws or use the SDK offline.")
        differences = _paired_differences(samples.first, samples.second)
        result = cluster_bootstrap_interval(differences, clusters, _sample_mean, confidence=analysis.confidence,
                                            draws=analysis.draws, seed=analysis.seed)
        unit: Literal["matched_pair", "cluster"] = "cluster"
    else:
        if n * analysis.draws + n * (n - 1) > MAX_RESAMPLED_ROWS:
            raise DataValidationError("BCa resampling and jackknife exceed the work limit; reduce draws or use the SDK offline.")
        differences = _paired_differences(samples.first, samples.second)
        result = bca_interval(differences, _sample_mean, confidence=analysis.confidence,
                              draws=analysis.draws, seed=analysis.seed)
        unit = "matched_pair"
    if not all(math.isfinite(value) for value in (result.estimate, result.lower, result.upper)):
        raise DataValidationError("Bootstrap endpoints cannot be represented safely; rescale the measurements.")
    return BootstrapResponse(method=analysis.method, resampling_unit=unit, seed=analysis.seed,
                             sample=samples.disclosure, result=result)


def _run_comparison(
    samples: _StudySamples,
    analysis: EffectRequest | EquivalenceRequest | NonInferiorityRequest | BCaRequest | ClusterBootstrapRequest,
    clusters: NDArray[np.object_] | None,
) -> ComparisonResponse:
    if isinstance(analysis, (BCaRequest, ClusterBootstrapRequest)):
        return _bootstrap_comparison(samples, analysis, clusters)
    first, second, scope = samples.first, samples.second, samples.disclosure
    if isinstance(analysis, EffectRequest):
        estimate = cliffs_delta(first, second) if analysis.method == "cliffs_delta" else hedges_g(first, second)
        return EffectResponse(method=analysis.method, sample=scope, result=EffectResult(estimate=estimate))
    if isinstance(analysis, EquivalenceRequest):
        result = tost_equivalence(first, second, lower_margin=analysis.lower_margin, upper_margin=analysis.upper_margin,
                                  design=scope.design, alpha=analysis.alpha)
        return EquivalenceResponse(sample=scope, result=result)
    ni = non_inferiority_test(first, second, tolerated_loss=analysis.tolerated_loss, direction=analysis.direction,
                              design=scope.design, alpha=analysis.alpha)
    return NonInferiorityResponse(sample=scope, result=ni)


@router.post("/s04/mean-comparison", response_model=ComparisonResponse)
def run_fixed_horizon_comparison(
    body: ComparisonRequest, principal: Reader, x_session_id: Annotated[str | None, Header()] = "default",
) -> ComparisonResponse:
    if not body.confirmed_design:
        raise HTTPException(status_code=422, detail="Confirm the study design and analysis plan before running the comparison.")
    analysis = body.analysis
    if isinstance(analysis, EffectRequest) and body.sample.design != "independent":
        raise HTTPException(status_code=422, detail="These effect-size estimators are for independent groups, not paired rows.")
    bootstrap = isinstance(analysis, (BCaRequest, ClusterBootstrapRequest))
    if bootstrap and not isinstance(body.sample, PairedColumns):
        raise HTTPException(status_code=422, detail="Workbench bootstrap intervals require same-row matched measurements.")
    wb = _wb()
    state = wb.get_session_state(wb._sid(x_session_id, principal))
    clusters: NDArray[np.object_] | None = None
    try:
        with study_lock(state):
            active = wb._require_df(state)
            if len(active) > MAX_STUDY_ROWS:
                raise DataValidationError(f"The active study exceeds the {MAX_STUDY_ROWS:,}-row comparison limit; no subsampling was done.")
            if bootstrap and len(active) > MAX_BOOTSTRAP_ROWS:
                raise DataValidationError(f"Workbench bootstrap accepts at most {MAX_BOOTSTRAP_ROWS:,} active rows; no subsampling was done.")
            snapshot = StudySnapshot.capture(state, active)
            frame = snapshot.frame
            samples = _samples(frame, body.sample)
            if isinstance(body.sample, PairedColumns):
                columns = [body.sample.first_column, body.sample.second_column]
                membership = None
            else:
                columns = [body.sample.outcome_column]
                membership = body.sample.group_column
            if isinstance(analysis, ClusterBootstrapRequest) and isinstance(body.sample, PairedColumns):
                if analysis.cluster_column in (body.sample.first_column, body.sample.second_column):
                    raise DataValidationError("The cluster column must be distinct from both measurements.")
                labels, _ = _columns(frame, analysis.cluster_column, body.sample.first_column)
                clusters = np.asarray(category_labels(labels, "Cluster membership").to_numpy(copy=True), dtype=object)
                membership = analysis.cluster_column
            cohort = InferenceCohort.capture(snapshot, columns, membership=membership, row_mask=samples.row_mask)
        response = _run_comparison(samples, analysis, clusters)
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    with study_lock(state):
        if not cohort.is_current(state):
            raise HTTPException(status_code=409, detail="The study changed during the comparison. Review the design and run it again.")
    return response
