"""Studio 08 (Forecasting, Causal Inference, Optimization & Simulation) router."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException

from omniforge.api.auth import require_permission
from omniforge.api.studios.schemas import CausalReq, ForecastReq, OptimizeReq, SimulateReq, wb_cache_and_respond
from omniforge.causal import CausalInferenceEngine
from omniforge.core.utils import to_json_object
from omniforge.data.number_parsing import unresolved_number_columns
from omniforge.forecasting.engine import ForecastingEngine
from omniforge.optimization import optimize_portfolio_history
from omniforge.simulation import MonteCarloSimulator
from omniforge.ui.state import StudySnapshot, study_lock, verify_model_fit_scope

router = APIRouter(tags=["workbench-s08"])


def _wb() -> Any:
    from omniforge.api import workbench as wb

    return wb


@router.post("/s08/forecast", dependencies=[Depends(require_permission("forecast:execute"))])
def s08_forecast(req: ForecastReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    with study_lock(state):
        study = StudySnapshot.capture(state, _wb()._require_df(state))
        if study.split and study.split.get("active"):
            raise HTTPException(
                status_code=409,
                detail="Forecasting uses its own chronological evaluation. Unlock the Workbench split before forecasting.",
            )
    active, df = study.active, study.frame
    if req.target_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column '{req.target_col}' not found.")
    if req.target_col in unresolved_number_columns(df) or not pd.api.types.is_numeric_dtype(df[req.target_col]):
        raise HTTPException(status_code=400, detail="Select a typed numeric outcome with a resolved number format.")
    verify_model_fit_scope(active, [c for c in (req.target_col, req.time_col) if c], None, nested=True)
    result = ForecastingEngine(
        confidence_level=req.confidence_level, include_deep=False, include_foundation=False,
    ).forecast(
        df,
        target_col=req.target_col,
        time_col=req.time_col,
        horizon=req.horizon,
        interval_calibration_origins=req.interval_calibration_origins,
        interval_evaluation_origins=req.interval_evaluation_origins,
        max_history=2_000,
        comparison_deep_architecture=req.deep_arch,
        comparison_deep_epochs=req.epochs,
    )
    deep_df = result.comparison_forecast
    assert deep_df is not None
    execution = deep_df.attrs["execution"]
    classical_payload = asdict(result)
    classical_payload.pop("comparison_forecast")
    metadata = classical_payload["metadata"]
    history = metadata.pop("history")
    comparison = metadata.pop("deep_comparison")
    cl_dump = to_json_object(classical_payload)
    forecast = {
        "deep_arch": execution["executed_architecture"],
        "deep_forecast": deep_df.to_dict(orient="records"),
        "deep_execution": execution,
        "deep_intervals": deep_df.attrs["native_interval"],
        "comparison": comparison,
        "time_axis": result.metadata["time_axis"],
    }
    fc_record = {"classical": cl_dump, **forecast}
    with study_lock(state):
        if state.get("uap_split_lock") is not study.split:
            raise HTTPException(status_code=409, detail="The Workbench split changed during forecasting. Start a new forecast.")
        if not study.is_current(state):
            raise HTTPException(status_code=409, detail="The study scope changed during forecasting. Start a new forecast.")
        state["uap_forecast_report"] = fc_record
        state["uap_forecast_result"] = fc_record
        _wb().record_lineage(
            state, "Forecasting", f"Ran {execution['executed_architecture']} ({execution['backend']}) and classical selection",
            f"Horizon={req.horizon}",
        )
        return wb_cache_and_respond(
            state,
            sid,
            "s08_forecast",
            {"history": history, **forecast, "classical_summary": cl_dump},
        )


@router.post("/s08/causal", dependencies=[Depends(require_permission("causal:execute"))])
def s08_causal(req: CausalReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    df = _wb().get_analysis_dataframe(state, _wb()._require_df(state))
    method = req.method.strip().lower()
    lock = state.get("uap_split_lock")
    active_lock = lock if isinstance(lock, dict) and lock.get("active") else {}
    controls = {active_lock.get(key) for key in ("row_id_col", "group_col", "time_col")}
    roles = {"treatment": req.treatment_col, "outcome": req.outcome_col}
    adjustment: list[str]
    if method == "clustered_did":
        if not req.post_col or not req.cluster_col:
            raise HTTPException(status_code=400, detail="Clustered difference-in-differences requires a period and cluster column.")
        if req.confounders or req.instrument_col is not None:
            raise HTTPException(status_code=400, detail="Clustered difference-in-differences uses period and cluster roles.")
        roles.update(period=req.post_col, cluster=req.cluster_col)
        adjustment = []
    else:
        if req.confounders is None:
            raise HTTPException(
                status_code=400, detail="Supply pre-treatment adjustment columns or explicitly choose no adjustment.",
            )
        if req.post_col is not None or req.cluster_col is not None:
            raise HTTPException(status_code=400, detail="Period and cluster roles apply to clustered difference-in-differences.")
        if method == "iv_2sls":
            if not req.instrument_col:
                raise HTTPException(status_code=400, detail="Select an instrument column for IV-2SLS.")
            roles["instrument"] = req.instrument_col
        elif req.instrument_col is not None:
            raise HTTPException(status_code=400, detail="The instrument role applies to IV-2SLS.")
        adjustment = req.confounders
    selected = [*roles.values(), *adjustment]
    if len(set(selected)) != len(selected):
        raise HTTPException(status_code=400, detail="Choose distinct columns for causal roles and adjustment.")
    if any(column not in df.columns for column in selected):
        raise HTTPException(status_code=400, detail="All causal roles and adjustment columns must be in the active study.")
    forbidden_adjustment = controls | set(_wb().get_selected_targets(state, df))
    if forbidden_adjustment.intersection(adjustment):
        raise HTTPException(status_code=400, detail="Adjustment columns cannot be study outcomes or split controls.")
    for role, column in roles.items():
        allowed_control = {"period": active_lock.get("time_col"), "cluster": active_lock.get("group_col")}.get(role)
        if column in controls and (column == active_lock.get("row_id_col") or column != allowed_control):
            raise HTTPException(status_code=400, detail="Split controls cannot be reused for this causal role.")

    engine = CausalInferenceEngine()
    if method == "clustered_did":
        out = engine.difference_in_differences(
            df, group_col=roles["treatment"], post_col=roles["period"], outcome_col=roles["outcome"],
            cluster_col=roles["cluster"],
        )
    else:
        out = engine.estimate_ate(
            df, treatment_col=roles["treatment"], outcome_col=roles["outcome"], confounders=adjustment,
            method=method, instrument_col=roles.get("instrument"),
        ).model_dump()
    out["study_design"] = {
        "scope": "active_study",
        "method": method,
        "roles": roles,
        "adjustment": "not_applicable" if method == "clustered_did" else ("explicit" if adjustment else "explicit_empty"),
        "adjustment_columns": adjustment,
    }
    out = to_json_object(out)
    state["uap_causal_result"] = out
    return wb_cache_and_respond(state, sid, "s08_causal", {"causal": out})


@router.post("/s08/optimize", dependencies=[Depends(require_permission("optimization:execute"))])
def s08_optimize(req: OptimizeReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    df = _wb().get_analysis_dataframe(state, _wb()._require_df(state))
    result = optimize_portfolio_history(
        df,
        asset_columns=req.asset_cols,
        input_mode=req.input_mode,
        order=req.order,
        time_column=req.time_col,
        input_return_unit=req.input_return_unit,
        covariance_estimator=req.covariance_estimator,
        risk_aversion=req.risk_aversion,
    )
    out = to_json_object(result.model_dump())
    state["uap_opt_result"] = out
    return wb_cache_and_respond(state, sid, "s08_optimize", {"optimization": out})


@router.post("/s08/simulate", dependencies=[Depends(require_permission("simulation:execute"))])
def s08_simulate(req: SimulateReq, x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    df = _wb().get_analysis_dataframe(state, _wb()._require_df(state))
    if req.target_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column '{req.target_col}' not found.")
    target = df.loc[:, [req.target_col]]
    if not target.columns.is_unique or unresolved_number_columns(target):
        raise HTTPException(status_code=422, detail="Simulation needs a unique target with resolved numeric units.")
    numeric = pd.to_numeric(target.iloc[:, 0], errors="coerce")
    if pd.api.types.is_complex_dtype(numeric.dtype):
        raise HTTPException(status_code=422, detail="Simulation needs real-valued observations.")
    vals = numeric.to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(vals)
    if not finite.any():
        raise HTTPException(status_code=422, detail="Simulation needs at least one finite numeric observation.")
    omitted_positions = np.flatnonzero(~finite).tolist()
    vals = vals[finite]
    constant = np.all(vals == vals[0])
    mu = float(vals[0]) if constant else float(np.mean(vals))
    sigma = 0.0 if constant else float(np.std(vals))
    sim_res, samples = MonteCarloSimulator(n_simulations=req.n_simulations, random_seed=req.seed).run(
        input_specs={
            "base": {"dist": "normal", "mean": mu, "std": sigma},
            "drift": {"dist": "normal", "mean": 0.0, "std": sigma * 0.25},
        },
        model_fn=lambda s: s["base"] + np.sqrt(req.horizon_steps) * s["drift"],
    )
    out = sim_res.model_dump()
    out["scenario"] = {
        "target_column": req.target_col, "outcome_unit": f"same as {req.target_col}",
        "horizon_steps": req.horizon_steps, "horizon_unit": "scenario steps",
        "n_source_rows": len(df), "n_used_rows": len(vals), "cohort": "active study rows with a finite numeric target",
        "omitted_study_positions_zero_based": omitted_positions,
        "seed": req.seed, "sampling": "independently shuffled Latin hypercube strata",
        "formula": "base + sqrt(horizon_steps) * drift",
        "base_distribution": "normal", "base_mean": mu, "base_std": sigma,
        "drift_distribution": "normal", "drift_mean": 0.0, "drift_std": sigma * 0.25,
        "scale_estimator": "population standard deviation (ddof=0)",
        "tail_interpretation": "Lower 5% outcome cutoff and mean of the lowest 5% probability mass, in target units.",
    }
    if constant:
        out["histogram"] = [{"label": str(mu), "lower": mu, "upper": mu, "count": len(samples)}]
    else:
        counts, edges = np.histogram(samples, bins=18)
        out["histogram"] = [
            {"label": f"{edges[i]:.3g}", "lower": float(edges[i]), "upper": float(edges[i + 1]), "count": int(count)}
            for i, count in enumerate(counts)
        ]
    state["uap_sim_result"] = out
    return wb_cache_and_respond(state, sid, "s08_simulate", {"simulation": out})
