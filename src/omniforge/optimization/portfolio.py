"""Estimate jointly observed, comparable simple returns before portfolio optimization."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from omniforge.core.exceptions import OptimizationError
from omniforge.data.temporal import resolve_temporal_axis
from omniforge.optimization.solvers import OptimizationEngine, OptimizationResult

PortfolioInputMode = Literal["prices", "returns"]
PortfolioOrder = Literal["row_order", "time_column"]
PortfolioReturnUnit = Literal["fraction", "percent"]
CovarianceEstimator = Literal["sample_covariance", "ledoit_wolf"]


class PortfolioReturnEstimation(BaseModel):
    """Observation and estimator provenance for non-annualized portfolio statistics."""

    method: str
    asset_columns: list[str]
    input_mode: PortfolioInputMode
    input_return_unit: PortfolioReturnUnit | None
    return_unit: Literal["fraction"] = "fraction"
    row_order: Literal["active_dataset", "time_column"]
    time_column: str | None
    cadence: str | None
    sampling_policy: Literal["row_transitions", "calendar_or_modal_cadence", "supplied_return_periods"]
    used_time_start: str | int | None
    used_time_end: str | int | None
    n_source_rows: int
    n_candidate_intervals: int
    n_intervals: int
    n_invalid_intervals: int
    n_irregular_intervals: int
    n_off_cadence_transitions: int
    covariance_method: str
    expected_returns: dict[str, float]
    risk_aversion: float
    risk_free_rate: float


class PortfolioHistoryResult(OptimizationResult):
    return_estimation: PortfolioReturnEstimation


def optimize_portfolio_history(
    frame: pd.DataFrame,
    *,
    asset_columns: list[str],
    input_mode: PortfolioInputMode,
    order: PortfolioOrder,
    time_column: str | None = None,
    input_return_unit: PortfolioReturnUnit | None = None,
    covariance_estimator: CovarianceEstimator = "sample_covariance",
    risk_aversion: float = 2.0,
    risk_free_rate: float = 0.0,
) -> PortfolioHistoryResult:
    """Optimize explicit prices or an already-periodized table of simple returns.

    Price transitions require consecutive rows with jointly observed positive
    prices and, when a clock is supplied, a shared sampling cadence. Supplied
    returns must already describe comparable periods. The optimizer works in
    fractional return per interval and never annualizes the issued statistics.
    """
    if not frame.columns.is_unique:
        raise OptimizationError("Portfolio input columns must have unique names.")
    if len(asset_columns) < 2 or len(set(asset_columns)) != len(asset_columns):
        raise OptimizationError("Select at least two distinct portfolio asset columns.")
    unavailable = [column for column in asset_columns if column not in frame.columns]
    if unavailable:
        raise OptimizationError(f"Portfolio asset columns are unavailable: {', '.join(unavailable)}.")
    if input_mode not in {"prices", "returns"}:
        raise OptimizationError("Specify whether the asset inputs are prices or simple returns.")
    if order not in {"row_order", "time_column"} or (order == "time_column") != bool(time_column):
        raise OptimizationError("Select a time column or explicitly use the dataset row order.")
    if time_column in asset_columns:
        raise OptimizationError("The portfolio time column cannot also be an asset column.")
    if input_mode == "returns" and input_return_unit not in {"fraction", "percent"}:
        raise OptimizationError("Specify whether the supplied simple returns are fractions or percentages.")
    if input_mode == "prices" and input_return_unit is not None:
        raise OptimizationError("A return unit applies only to supplied simple returns.")
    if covariance_estimator not in {"sample_covariance", "ledoit_wolf"}:
        raise OptimizationError("Select sample covariance or Ledoit–Wolf covariance.")

    axis = resolve_temporal_axis(frame, time_column)
    numeric = frame.iloc[axis.order].loc[:, asset_columns].apply(pd.to_numeric, errors="coerce")
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in numeric.dtypes):
        raise OptimizationError("Portfolio assets must contain real numeric prices or returns.")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    off_cadence = int((~axis.regular_edges).sum()) if axis.cadence is not None else 0
    expected_rows = len(values)
    period_filtered = 0
    if input_mode == "prices":
        if time_column is not None and axis.cadence is None and expected_rows >= 3:
            raise OptimizationError(
                "A common observation cadence could not be established for the price columns.",
                suggestions=["Supply regularly spaced observations or precompute comparable one-period simple returns."],
            )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            observations = values[1:] / values[:-1] - 1.0
        observed = np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
        valid = observed[:-1] & observed[1:] & np.isfinite(observations).all(axis=1)
        period_filtered = int((valid & ~axis.regular_edges).sum())
        use = valid & axis.regular_edges
        method = "arithmetic_mean_of_consecutive_simple_returns"
    else:
        observations = values * 0.01 if input_return_unit == "percent" else values
        valid = np.isfinite(observations).all(axis=1) & (observations >= -1.0).all(axis=1)
        use = valid
        method = "arithmetic_mean_of_supplied_simple_returns"

    used = np.flatnonzero(use)
    if len(used) < 2:
        raise OptimizationError(
            "Portfolio optimization needs at least two jointly observed comparable return intervals.",
            context={"candidate_intervals": len(observations), "used_intervals": len(used)},
        )
    returns = observations[used]
    with np.errstate(invalid="ignore", over="ignore"):
        means = np.mean(returns, axis=0)
    result = OptimizationEngine().optimize_portfolio(
        means, returns_history=returns, covariance_estimator=covariance_estimator,
        risk_aversion=risk_aversion, risk_free_rate=risk_free_rate, asset_names=asset_columns,
    )
    labels = axis.display
    estimation = PortfolioReturnEstimation(
        method=method,
        asset_columns=asset_columns,
        input_mode=input_mode,
        input_return_unit=input_return_unit,
        row_order="time_column" if time_column is not None else "active_dataset",
        time_column=time_column,
        cadence=axis.cadence,
        sampling_policy=(
            "supplied_return_periods" if input_mode == "returns" else
            "calendar_or_modal_cadence" if time_column is not None else "row_transitions"
        ),
        used_time_start=labels[used[0]],
        used_time_end=labels[used[-1] + (input_mode == "prices")],
        n_source_rows=expected_rows,
        n_candidate_intervals=len(observations),
        n_intervals=len(used),
        n_invalid_intervals=int((~valid).sum()),
        n_irregular_intervals=period_filtered,
        n_off_cadence_transitions=off_cadence,
        covariance_method=result.details["covariance_estimator"],
        expected_returns=dict(zip(asset_columns, means.tolist(), strict=True)),
        risk_aversion=risk_aversion,
        risk_free_rate=risk_free_rate,
    )
    return PortfolioHistoryResult(**result.model_dump(), return_estimation=estimation)
