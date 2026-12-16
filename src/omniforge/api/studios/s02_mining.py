"""Studio 02 (Data Mining & Advanced Diagnostics) router."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException

from omniforge.api.auth import require_permission
from omniforge.api.studios.schemas import AdvancedMiningReq, wb_cache_and_respond
from omniforge.core.logging import get_logger
from omniforge.eda.statistics import distance_correlation
from omniforge.models.clustering.clusterer import ClusteringEngine
from omniforge.models.mining.miner import subgroup_beam_search_report
from omniforge.ui.state import StudySnapshot, get_session_state, study_lock


def _wb() -> Any:
    from omniforge.api import workbench as wb

    return wb

router = APIRouter(tags=["workbench-s02"])


logger = get_logger(__name__)


def run_mining_component(
    component: str,
    calculate: Callable[[], dict[str, Any]],
    failure: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Keep independent diagnostics available when one calculation fails."""
    try:
        result = calculate()
    except Exception as exc:
        logger.warning("mining_component_failed", component=component, error_type=type(exc).__name__)
        return {"error": failure}, {"status": "failed", "message": failure}
    if result.get("status") == "unavailable" or result.get("evaluable") is False:
        return result, {"status": "unavailable", "message": result.get("reason") or failure}
    return result, {"status": "completed"}


def resolve_mining_target(targets: list[str], requested: str | None) -> str | None:
    if requested is not None:
        if requested not in targets:
            raise HTTPException(status_code=400, detail="Choose a mining target from the selected study targets.")
        return requested
    if len(targets) > 1:
        raise HTTPException(status_code=400, detail="Choose one target for this mining run.")
    return targets[0] if targets else None


@router.post("/s02/advanced_mining", dependencies=[Depends(require_permission("analysis:execute"))])
def s02_advanced_mining(
    target_col: str | None = None,
    n_clusters: int = 3,
    req: AdvancedMiningReq | None = None,
    x_session_id: str | None = Header(default="default"),
) -> dict[str, Any]:
    """Run Subgroup Beam Search, Bootstrap ARI Cluster Stability, and Distance Correlation."""
    sid = _wb()._sid(x_session_id)
    state = get_session_state(sid)
    with study_lock(state):
        study = StudySnapshot.capture(state, _wb()._require_df(state))
    df, targets = study.frame, list(study.targets)
    tgt = resolve_mining_target(targets, target_col)
    predictors = df.drop(columns=targets)
    if predictors.shape[1] == 0:
        raise HTTPException(status_code=400, detail="Advanced mining requires an eligible predictor.")

    component_status: dict[str, dict[str, str]] = {}
    beam, component_status["beam_subgroups"] = run_mining_component(
        "beam_subgroups",
        lambda: subgroup_beam_search_report(
            df.drop(columns=[c for c in targets if c != tgt]), tgt,
            positive_category=req.positive_category if req is not None else None,
        ),
        "Subgroup beam search could not evaluate this study. Check the target and eligible predictor cohorts.",
    )
    subgroups = beam.pop("subgroups", [])
    stability, component_status["cluster_stability_ari"] = run_mining_component(
        "cluster_stability_ari",
        lambda: ClusteringEngine.bootstrap_stability_ari(predictors, n_clusters=max(2, n_clusters), n_bootstraps=15),
        "Cluster stability is unavailable. Check complete numeric rows and the requested cluster count.",
    )
    hopkins, component_status["hopkins_clustering_tendency"] = run_mining_component(
        "hopkins_clustering_tendency",
        lambda: ClusteringEngine.hopkins_statistic(predictors),
        "Hopkins tendency is unavailable. Check complete numeric rows and predictor variation.",
    )

    numeric = predictors.select_dtypes(include=[np.number])
    complete_case_rows = len(numeric.replace([np.inf, -np.inf], np.nan).dropna())
    numeric_features = list(numeric.columns)
    dcor_results: dict[str, Any] = {}
    dcor_status: dict[str, dict[str, str]] = {}
    if tgt and pd.api.types.is_numeric_dtype(df[tgt]):
        for col in numeric_features[:6]:
            dcor_results[col], dcor_status[col] = run_mining_component(
                "distance_correlation",
                partial(distance_correlation, df[col], df[tgt]),
                "Distance correlation could not evaluate this pair. Check the numeric predictor and target values.",
            )
    successful_pairs = sum(entry["status"] == "completed" for entry in dcor_status.values())
    if not dcor_status:
        component_status["distance_correlation"] = {
            "status": "unavailable", "message": "Select a numeric target and at least one numeric predictor.",
        }
    elif successful_pairs < len(dcor_status):
        component_status["distance_correlation"] = {
            "status": "partial" if successful_pairs else "failed",
            "message": "Distance correlation could not evaluate some selected pairs. See the affected predictors.",
        }
    else:
        component_status["distance_correlation"] = {"status": "completed"}

    body = {
        "target": tgt,
        "component_status": component_status,
        "analysis_scope": {
            "source_rows": len(df),
            "beam_search": {
                **beam,
                "target_numeric_rows": (
                    beam.get("eligible_target_rows") if pd.api.types.is_numeric_dtype(df[tgt]) else 0
                ) if tgt is not None else None,
            },
            "clustering": {"complete_case_rows": complete_case_rows, "bootstrap_trials_requested": 15,
                           "hopkins_sample_cap": 50, "hopkins_sampled_rows": hopkins.get("sample_size")},
            "distance_correlation": {
                "eligible_numeric_predictors": len(numeric_features) if dcor_results else 0,
                "attempted_predictors": len(dcor_results),
                "evaluated_predictors": successful_pairs,
                "predictor_status": dcor_status, "predictor_cap": 6,
                "selection": "study column order; finite pairs per predictor (n)",
            },
        },
        "beam_subgroups": subgroups,
        "cluster_stability_ari": stability,
        "hopkins_clustering_tendency": hopkins,
        "distance_correlation": dcor_results,
    }
    with study_lock(state):
        if not study.is_current(state):
            raise HTTPException(status_code=409, detail="The study scope changed during advanced mining. Start a new run.")
        return wb_cache_and_respond(state, sid, "s02_advanced_mining", body)
