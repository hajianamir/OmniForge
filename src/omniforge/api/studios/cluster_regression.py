"""Fixed-horizon cluster-robust inference on an explicit Workbench design."""

from __future__ import annotations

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
from omniforge.evaluation._inference_inputs import cluster_codes, numeric_array
from omniforge.evaluation.cluster_inference import (
    ClusterOLSResult,
    WildClusterResult,
    cluster_robust_ols,
    wild_cluster_bootstrap_test,
)
from omniforge.ui.state import StudySnapshot, study_lock

router = APIRouter(tags=["workbench-s04"])
MAX_ROWS = 20_000
MAX_PREDICTORS = 12
MAX_BOOTSTRAP_WORK = 60_000_000
EXACT_MAX_CLUSTERS = 10
Column = Annotated[str, Field(min_length=1, max_length=512)]
Reader = Annotated[Principal, Depends(require_permission("data:read"))]


class _Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CR1Plan(_Plan):
    method: Literal["cr1"]


class WCRPlan(_Plan):
    method: Literal["wild_cluster"]
    draws: Annotated[int, Field(strict=True, ge=100, le=5_000)]
    seed: Annotated[int, Field(strict=True, ge=0, lt=2**32)]


class ClusterRegressionRequest(_Plan):
    outcome_column: Column
    predictors: Annotated[list[Column], Field(min_length=1, max_length=MAX_PREDICTORS)]
    cluster_column: Column
    coefficient_column: Column
    include_intercept: StrictBool
    null_value: Annotated[float, Field(strict=True, allow_inf_nan=False)]
    confidence: Annotated[float, Field(strict=True, gt=0, lt=1)]
    analysis: Annotated[CR1Plan | WCRPlan, Field(discriminator="method")]
    confirmed_design: StrictBool


class RegressionDesign(BaseModel):
    outcome_column: str
    predictors: list[str]
    cluster_column: str
    coefficient_column: str
    include_intercept: bool


class ClusterDiagnostics(BaseModel):
    smallest_cluster_size: int
    largest_cluster_size: int
    largest_cluster_row_share: float
    max_design_leverage_share: float
    max_coefficient_partial_leverage: float
    partial_leverage_effective_clusters: float


class _RegressionResponse(BaseModel):
    design: RegressionDesign
    diagnostics: ClusterDiagnostics
    study_scope: Literal["active_analysis_rows"] = "active_analysis_rows"


class CR1Response(_RegressionResponse):
    method: Literal["cr1"] = "cr1"
    result: ClusterOLSResult


class WCRResponse(_RegressionResponse):
    method: Literal["wild_cluster"] = "wild_cluster"
    result: WildClusterResult
    seed: int | None


RegressionResponse = Annotated[CR1Response | WCRResponse, Field(discriminator="method")]


def _state(principal: Principal, session: str | None) -> dict[str, Any]:
    from omniforge.api import workbench

    return workbench.get_session_state(workbench._sid(session, principal))


def _numeric_column(series: pd.Series) -> NDArray[np.float64]:
    if series.isna().any():
        raise DataValidationError("Selected regression columns contain missing measurements; no rows were removed.")
    if pd.api.types.is_integer_dtype(series.dtype):
        dtype = np.uint64 if pd.api.types.is_unsigned_integer_dtype(series.dtype) else np.int64
        raw = np.asarray(series.to_numpy(dtype=dtype, copy=True))
    elif pd.api.types.is_float_dtype(series.dtype):
        raw = np.asarray(series.to_numpy(copy=True))
        if raw.dtype.kind == "O":  # nullable/extension floats without missing values
            raw = np.asarray(series.to_numpy(dtype=np.float64, copy=True))
    else:
        raise DataValidationError("Outcome and predictors must be finite real numeric columns; encode categorical predictors explicitly.")
    # Validate each column before stacking so mixing uint64 and floats cannot
    # silently round a large integer into an apparently valid design.
    return numeric_array(raw, dimensions=(1,), minimum_rows=3)


def _diagnostics(design: NDArray[np.float64], codes: NDArray[np.intp], coefficient: int) -> ClusterDiagnostics:
    # Put the selected predictor last. The last Q column is proportional to
    # its residual after projecting on all other design columns (FWL).
    order = [i for i in range(design.shape[1]) if i != coefficient] + [coefficient]
    try:
        q, _ = np.linalg.qr(design[:, order], mode="reduced")
    except np.linalg.LinAlgError as exc:
        raise DataValidationError("Cluster leverage is unavailable at the design's numeric precision.") from exc
    sizes = np.bincount(codes)
    overall = np.bincount(codes, weights=np.square(q).sum(axis=1) / design.shape[1])
    partial = np.bincount(codes, weights=np.square(q[:, -1]))
    # Normalize against tiny QR roundoff before computing concentration.
    partial /= partial.sum()
    return ClusterDiagnostics(smallest_cluster_size=int(sizes.min()), largest_cluster_size=int(sizes.max()),
                              largest_cluster_row_share=float(sizes.max() / len(codes)),
                              max_design_leverage_share=float(overall.max() / overall.sum()),
                              max_coefficient_partial_leverage=float(partial.max()),
                              partial_leverage_effective_clusters=max(1.0, min(float(len(sizes)), float(1 / (partial @ partial)))))


@router.post("/s04/cluster-regression", response_model=RegressionResponse)
def run_cluster_regression(body: ClusterRegressionRequest, principal: Reader,
                           x_session_id: Annotated[str | None, Header()] = "default") -> RegressionResponse:
    if not body.confirmed_design:
        raise HTTPException(status_code=422, detail="Confirm the fixed regression design and independence between clusters.")
    columns = [body.outcome_column, body.cluster_column, *body.predictors]
    if len(set(columns)) != len(columns) or body.coefficient_column not in body.predictors:
        raise HTTPException(status_code=422, detail="Select distinct outcome, cluster and predictor columns and a coefficient from the predictors.")
    state = _state(principal, x_session_id)
    try:
        with study_lock(state):
            active = state.get("uap_df")
            if not isinstance(active, pd.DataFrame) or active.empty:
                raise HTTPException(status_code=400, detail="Load an active study to run a cluster regression.")
            if len(active) > MAX_ROWS:
                raise DataValidationError(f"Cluster regression accepts at most {MAX_ROWS:,} active rows; no subsampling was done.")
            snapshot = StudySnapshot.capture(state, active)
            frame = snapshot.frame
            if not frame.index.is_unique:
                raise DataValidationError("Cluster regression requires unique row identities.")
            if not frame.columns.is_unique or not set(columns).issubset(frame.columns):
                raise DataValidationError("Select available analysis columns for the regression design.")
            outcome = _numeric_column(frame[body.outcome_column])
            variables = [_numeric_column(frame[column]) for column in body.predictors]
            labels = category_labels(frame[body.cluster_column], "Cluster membership").to_numpy(copy=True)
            cohort = InferenceCohort.capture(snapshot, [body.outcome_column, *body.predictors], membership=body.cluster_column)
        procedure = body.analysis
        codes, units = cluster_codes(labels, outcome.size, minimum=6 if isinstance(procedure, WCRPlan) else 2)
        coefficient = body.predictors.index(body.coefficient_column) + int(body.include_intercept)
        if body.include_intercept:
            variables.insert(0, np.ones_like(outcome))
        design = np.column_stack(variables)
        spec = RegressionDesign(outcome_column=body.outcome_column, predictors=body.predictors, cluster_column=body.cluster_column,
                                coefficient_column=body.coefficient_column, include_intercept=body.include_intercept)
        if isinstance(procedure, WCRPlan):
            draws = 2**units if units <= EXACT_MAX_CLUSTERS else procedure.draws
            if draws * len(outcome) * (2 * len(variables) + 8) > MAX_BOOTSTRAP_WORK:
                raise DataValidationError("Wild-cluster bootstrap exceeds the work limit; reduce draws if using Monte Carlo or use the SDK offline. No rows were removed.")
            result = wild_cluster_bootstrap_test(design, outcome, codes, coefficient=coefficient, null=body.null_value,
                                                 confidence=body.confidence, draws=procedure.draws, seed=procedure.seed,
                                                 enumerate_max_clusters=EXACT_MAX_CLUSTERS)
            response: CR1Response | WCRResponse = WCRResponse(design=spec, diagnostics=_diagnostics(design, codes, coefficient),
                                                              result=result, seed=None if result.enumerated else procedure.seed)
        else:
            cr1 = cluster_robust_ols(design, outcome, codes, coefficient=coefficient, null=body.null_value, confidence=body.confidence)
            response = CR1Response(design=spec, diagnostics=_diagnostics(design, codes, coefficient), result=cr1)
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    with study_lock(state):
        if not cohort.is_current(state):
            raise HTTPException(status_code=409, detail="The study changed during the regression. Review the design and run it again.")
    return response
