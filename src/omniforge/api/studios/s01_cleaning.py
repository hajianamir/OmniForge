"""Studio 01 (Data Preparation & Cleaning Audit) router."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Header, HTTPException

from omniforge.api.auth import require_permission
from omniforge.core.utils import to_json_object
from omniforge.data.cleaning import benford_digit_test, cleaning_distortion_audit, robust_mahalanobis_outliers
from omniforge.ui.state import get_analysis_dataframe, get_session_state


def _wb() -> Any:
    from omniforge.api import workbench as wb

    return wb

router = APIRouter(tags=["workbench-s01"])


@router.post("/s01/advanced_audit", dependencies=[Depends(require_permission("analysis:execute"))])
def s01_advanced_audit(x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    """Run Benford's Law, MCD Robust Mahalanobis outliers, and Cleaning Distortion Audit."""
    sid = _wb()._sid(x_session_id)
    state = get_session_state(sid)
    raw = state.get("uap_df")
    if raw is None or len(raw) == 0:
        raise HTTPException(status_code=400, detail="No active dataset in session. Ingest a dataset first.")
    df = get_analysis_dataframe(state, raw)
    raw_df = state.get("uap_raw_df")
    audit_df = raw_df if isinstance(raw_df, pd.DataFrame) and not raw_df.empty else df

    num_cols = list(audit_df.select_dtypes(include=[np.number]).columns)[:6]
    benford_results = {col: benford_digit_test(audit_df[col]) for col in num_cols}
    mcd_res = robust_mahalanobis_outliers(audit_df)
    has_raw = isinstance(raw_df, pd.DataFrame) and not raw_df.empty
    sources = _wb()._raw_screening_columns(state, df, audit_df) if has_raw else {}
    comparison = pd.DataFrame({name: audit_df[source] for name, source in sources.items()})
    distortion = cleaning_distortion_audit(comparison, df)
    return to_json_object(
        {
            "audit_scope": {
                "forensic_source": "raw_snapshot" if has_raw else "active_analysis",
                "forensic_rows": len(audit_df), "benford_columns": num_cols,
                "mahalanobis_columns": list(audit_df.select_dtypes(include=[np.number]).columns),
                "distortion_raw_sources": sources, "active_analysis_columns": list(df.columns),
                "partition": "all_available_rows", "split_locked": bool(state.get("uap_split_lock")),
            },
            "benford_tests": benford_results,
            "robust_mahalanobis": mcd_res,
            "cleaning_distortion": distortion,
        }
    )
