"""Studio 03 (Universal Statistical Diagnostics) router."""

from __future__ import annotations

import dataclasses
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException

from omniforge.api.auth import authorize_principal, require_permission
from omniforge.api.studios.schemas import DiagnosticsReq, wb_cache_and_respond
from omniforge.core.types import Principal
from omniforge.core.utils import to_json_object
from omniforge.eda.diagnostics import (
    DIAGNOSTIC_TEST_CATALOG,
    DOWNSTREAM_MODULE_CATALOG,
    EXECUTABLE_MODULES,
    StatisticalCriteriaConfig,
    UniversalDiagnosticsSuite,
)
from omniforge.ui.state import clear_supervisory_evaluation, verify_model_fit_scope

router = APIRouter(tags=["workbench-s03"])


def _wb() -> Any:
    from omniforge.api import workbench as wb

    return wb


@router.get("/s03/catalog", dependencies=[Depends(require_permission("data:read"))])
def s03_catalog() -> dict[str, Any]:
    return to_json_object(
        {
            "diagnostic_tests": DIAGNOSTIC_TEST_CATALOG,
            "downstream_modules": DOWNSTREAM_MODULE_CATALOG,
            "executable_modules": EXECUTABLE_MODULES,
        }
    )


@router.post("/s03/run")
def s03_run_diagnostics(
    req: DiagnosticsReq,
    x_session_id: str | None = Header(default="default"),
    principal: Principal = Depends(require_permission("data:read")),
) -> dict[str, Any]:
    sid = _wb()._sid(x_session_id)
    state = _wb().get_session_state(sid)
    active = _wb()._require_df(state)
    df = _wb().get_analysis_dataframe(state, active)
    train, test, lock = _wb().get_active_split_frames(state, active)
    partitions = (train.loc[:, df.columns], test.loc[:, df.columns]) if test is not None else None
    targets = _wb().get_selected_targets(state, df)
    if set(req.ignored_columns) - set(active.columns) or set(req.ignored_columns) & set(targets):
        raise HTTPException(status_code=400, detail="Ignored columns must exist and cannot include an outcome.")
    controls = [lock[key] for key in ("row_id_col", "group_col", "time_col") if lock and lock.get(key)]
    criteria = StatisticalCriteriaConfig(
        alpha=req.alpha,
        confidence_level=req.confidence_level,
        multiple_testing_correction=req.fdr_method,
        parametric_mode=req.parametric_mode,
        normality_method=req.normality_method,
        correlation_method=req.correlation_method,
        outlier_method=req.outlier_method,
        vif_threshold=req.vif_threshold,
        risk_tail_alpha=req.risk_tail_alpha,
        holdout_ratio=req.holdout_ratio,
        baseline_significant_only=req.baseline_significant_only,
    )
    suite = UniversalDiagnosticsSuite()
    modules: list[str]
    if req.mode == "auto":
        modules = [name for name in suite.recommend_modules(df, target_cols=targets) if name in EXECUTABLE_MODULES]
    elif req.mode == "custom":
        modules = list(req.selected_modules)
    else:
        modules = list(EXECUTABLE_MODULES)
    if req.time_col is not None and req.time_col not in df:
        raise HTTPException(status_code=400, detail="Select a time column from the active study.")
    clock_name = req.time_col or (lock.get("time_col") if lock else None)
    clock = active[clock_name] if clock_name and clock_name in active else None
    if req.mode == "auto" and clock is not None and "stationarity_autocorrelation" not in modules:
        modules.append("stationarity_autocorrelation")
    fit_baselines = bool(targets and "baseline_benchmark" in modules)
    if fit_baselines:
        authorize_principal(principal, "model:train")
    report = suite.run(
        df, target_cols=targets, selected_modules=modules, criteria=criteria, baseline_partitions=partitions,
        baseline_fit_guard=lambda columns, rows: verify_model_fit_scope(active, columns, rows),
        sequential_clock=clock, ignored_columns=[*req.ignored_columns, *controls], baseline_split_strategy=lock.get("strategy") if lock else None,
    )
    state["uap_diag_report"] = report
    state["uap_diag_criteria"] = criteria.model_dump() if hasattr(criteria, "model_dump") else dataclasses.asdict(criteria)
    state["uap_baseline_results"] = report.baseline_benchmarks
    state["uap_baseline_equations"] = report.baseline_equations
    if fit_baselines:
        clear_supervisory_evaluation(state)
        state["uap_baseline_models"] = dict(getattr(suite, "last_baseline_models_", {}) or {})
    state["uap_risk_report"] = report.risk_assessment
    _wb().record_lineage(
        state,
        "Diagnostics",
        f"Ran Universal Diagnostics ({req.mode})",
        f"Tests={len(report.hypothesis_ledger)} | Targets={len(targets)}",
    )
    rep_dict = report.model_dump() if hasattr(report, "model_dump") else dataclasses.asdict(report)
    if lock is not None:
        rep_dict["split_lock_audit"] = lock.get("audit_report")
    rep_dict["total_tests"] = report.total_tests
    rep_dict["significant_tests"] = report.significant_tests
    return wb_cache_and_respond(state, sid, "s03_diagnostics", {"report": rep_dict})
