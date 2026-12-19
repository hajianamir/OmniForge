"""Studio 00 (Data Ingestion & Relationships) router."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Header
from scipy import stats

from omniforge.api.auth import require_permission
from omniforge.core.utils import to_json_object
from omniforge.data.number_parsing import unresolved_comma_numbers, unresolved_number_columns
from omniforge.eda.statistics import distance_correlation
from omniforge.ui.state import (
    get_analysis_dataframe,
    get_audit_only_columns,
    get_excluded_columns,
    get_selected_targets,
    get_session_state,
)

_COLUMN_LIMIT = 30
_MATRIX_LIMIT = 12
_PAIR_LIMIT = 200
_MIN_PAIR_ROWS = 5
_DCOR_LIMIT = 400
_DCOR_SEED = 42
_NOMINAL_LEVEL_LIMIT = 100
_NUMBER_REVIEW_REASON = "Confirm the number format at intake before analyzing this column."


def _wb() -> Any:
    from omniforge.api import workbench as wb

    return wb


router = APIRouter(tags=["workbench-s00"])


@dataclass(frozen=True)
class _RelationshipColumn:
    values: np.ndarray
    observed: np.ndarray
    kind: Literal["numeric", "nominal", "unavailable"]
    reason: str | None = None


def _prepare_column(series: pd.Series, *, unresolved_reason: str | None) -> _RelationshipColumn:
    dtype = series.dtype
    nominal = (
        pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
        or pd.api.types.is_object_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    )
    if unresolved_reason:
        return _RelationshipColumn(series.to_numpy(), series.notna().to_numpy(), "unavailable", unresolved_reason)
    if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype) and not pd.api.types.is_complex_dtype(dtype):
        values = series.to_numpy(dtype=float, na_value=np.nan)
        return _RelationshipColumn(values, np.isfinite(values), "numeric")
    if nominal:
        try:
            codes, _ = pd.factorize(series)
        except TypeError:
            # Nested values may be ingested as objects but cannot serve as nominal levels.
            pass
        else:
            return _RelationshipColumn(codes, codes >= 0, "nominal")
    return _RelationshipColumn(
        series.to_numpy(), series.notna().to_numpy(), "unavailable",
        "This column type has no supported relationship metric.",
    )


def _normalize_numeric(values: np.ndarray) -> np.ndarray:
    """Center and scale a finite column without overflow or a unit-dependent floor."""
    scale = float(np.max(np.abs(values)))
    scaled = values / scale if scale else values.copy()
    scaled -= scaled.min()
    span = float(scaled.max())
    return scaled / span if span else scaled


def _corrected_cramers_v(x_codes: np.ndarray, y_codes: np.ndarray, x_levels: int, y_levels: int) -> float | None:
    n = len(x_codes)
    counts = np.bincount(x_codes * y_levels + y_codes, minlength=x_levels * y_levels).reshape(x_levels, y_levels)
    chi2 = float(stats.chi2_contingency(counts, correction=False).statistic)
    # Bergsma (2013) finite-sample correction, applied to the observed table.
    df = (x_levels - 1) * (y_levels - 1)
    phi_squared = max(0.0, chi2 / n - df / (n - 1))
    effective_x = (x_levels - 1) * (n - x_levels) / (n - 1)
    effective_y = (y_levels - 1) * (n - y_levels) / (n - 1)
    denominator = min(effective_x, effective_y)
    return float(np.clip(np.sqrt(phi_squared / denominator), 0.0, 1.0)) if denominator > 0 else None


def _eta_squared(numbers: np.ndarray, codes: np.ndarray, levels: int) -> float | None:
    if levels >= len(numbers):
        return None
    centered = _normalize_numeric(numbers)
    centered -= centered.mean()
    total_ss = float(centered @ centered)
    if total_ss == 0:
        return None
    counts = np.bincount(codes, minlength=levels)
    totals = np.bincount(codes, weights=centered, minlength=levels)
    return float(np.clip(np.sum(totals**2 / counts) / total_ss, 0.0, 1.0))


def _numeric_relationship(result: dict[str, Any], x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    x_scaled, y_scaled = _normalize_numeric(x), _normalize_numeric(y)
    if not x_scaled.any() or not y_scaled.any():
        return {**result, "reason": "A column is constant within the paired observations."}
    pearson = float(np.clip(np.corrcoef(x_scaled, y_scaled)[0, 1], -1.0, 1.0))
    spearman = float(stats.spearmanr(x, y).statistic)
    dcor_n = min(len(x), _DCOR_LIMIT)
    dcor_reason = None
    dcor = None
    if len(x) > _DCOR_LIMIT:
        # Sorting by paired values before seeded sampling keeps the result
        # invariant to upload order and retains duplicate observations.
        order = np.lexsort((y, x))
        positions = np.random.default_rng(_DCOR_SEED).choice(len(x), size=_DCOR_LIMIT, replace=False)
        sample = order[positions]
        x_scaled, y_scaled = _normalize_numeric(x[sample]), _normalize_numeric(y[sample])
    if x_scaled.any() and y_scaled.any():
        dcor = distance_correlation(x_scaled, y_scaled)["dcor"]
    else:
        dcor_reason = "A column is constant within the distance correlation sample."
    use_dcor = dcor is not None and dcor > round(abs(pearson), 6)
    return {
        **result,
        "pearson": pearson,
        "spearman": spearman,
        "dcor": dcor,
        "dcor_n": dcor_n if dcor is not None else 0,
        "dcor_reason": dcor_reason,
        "association_metric": "distance_correlation" if use_dcor else "pearson",
        "association_value": dcor if use_dcor else abs(pearson),
        "n_used": dcor_n if use_dcor else len(x),
        "relationship_type": "Numeric association",
    }


def _describe_relationship(first: _RelationshipColumn, second: _RelationshipColumn) -> dict[str, Any]:
    paired = first.observed & second.observed
    n = int(np.count_nonzero(paired))
    result: dict[str, Any] = {
        "pearson": None,
        "spearman": None,
        "dcor": None,
        "cramers_v": None,
        "eta_squared": None,
        "association_metric": None,
        "association_value": None,
        "n_complete": n,
        "n_used": 0,
        "dcor_n": 0,
        "reason": None,
        "dcor_reason": None,
        "relationship_type": "Unavailable",
    }
    if first.reason or second.reason:
        return {**result, "reason": first.reason or second.reason}
    if n < _MIN_PAIR_ROWS:
        return {**result, "reason": f"At least {_MIN_PAIR_ROWS} paired observations are required."}
    x, y = first.values[paired], second.values[paired]
    if first.kind == second.kind == "numeric":
        return _numeric_relationship(result, x, y)

    if first.kind == second.kind == "nominal":
        x_categories, x_codes = np.unique(x, return_inverse=True)
        y_categories, y_codes = np.unique(y, return_inverse=True)
        low, high = sorted((len(x_categories), len(y_categories)))
        metric, field, label = "cramers_v_bias_corrected", "cramers_v", "Nominal association"
    else:
        numbers, nominal = (x, y) if first.kind == "numeric" else (y, x)
        categories, codes = np.unique(nominal, return_inverse=True)
        low = high = len(categories)
        if float(numbers.min()) == float(numbers.max()):
            return {**result, "reason": "A column is constant within the paired observations."}
        metric, field, label = "eta_squared", "eta_squared", "Numeric variation across groups"
    if low < 2:
        return {**result, "reason": "A nominal column has only one observed level within the paired observations."}
    if high > _NOMINAL_LEVEL_LIMIT:
        return {**result, "reason": f"A nominal column exceeds the {_NOMINAL_LEVEL_LIMIT}-level analysis limit."}
    if first.kind == second.kind == "nominal":
        association = _corrected_cramers_v(x_codes, y_codes, len(x_categories), len(y_categories))
    else:
        association = _eta_squared(numbers, codes, len(categories))
    if association is None:
        return {**result, "reason": "The paired observations provide insufficient replication across nominal levels."}
    return {
        **result,
        field: association,
        "association_metric": metric,
        "association_value": association,
        "n_used": n,
        "relationship_type": label,
    }


def _rank_relationship(row: dict[str, Any]) -> float:
    value = row["association_value"]
    return float(value) if value is not None else -1.0


@router.get("/s00/data_relationships", dependencies=[Depends(require_permission("data:read"))])
def s00_data_relationships(x_session_id: str | None = Header(default="default")) -> dict[str, Any]:
    """Summarize descriptive associations in the active typed study frame."""
    sid = _wb()._sid(x_session_id)
    state = get_session_state(sid)
    active = _wb()._require_df(state)
    study = get_analysis_dataframe(state, active)
    targets = get_selected_targets(state, study)
    active_cols = list(study.columns)
    target_set = set(targets)
    predictors = [column for column in active_cols if column not in target_set]
    work_cols = [*targets, *predictors][:_COLUMN_LIMIT]
    considered_targets = [column for column in targets if column in work_cols]
    considered_predictors = [column for column in predictors if column in work_cols]

    unresolved = set(unresolved_number_columns(study))
    unresolved.update(
        str(column)
        for column, series in study.select_dtypes(include=["string", "object", "category"]).items()
        if column not in unresolved and unresolved_comma_numbers(series).any()
    )
    review = (state.get("uap_intake_audit") or {}).get("number_format_review") or []
    intake_reasons = {
        finding["column"]: finding["reason"] for finding in review
        if isinstance(finding, dict) and isinstance(finding.get("reason"), str) and "column" in finding
    }
    prepared = {
        column: _prepare_column(
            study[column],
            unresolved_reason=(intake_reasons.get(column) or _NUMBER_REVIEW_REASON) if column in unresolved else None,
        )
        for column in work_cols
    }

    results = {
        (a, b): _describe_relationship(prepared[a], prepared[b])
        for a, b in combinations(sorted(work_cols), 2)
    }
    pairs = [
        {"feature_a": a, "feature_b": b, **results[tuple(sorted((a, b)))]}
        for a, b in combinations(work_cols, 2)
    ]
    pairs.sort(key=_rank_relationship, reverse=True)

    target_relationships = [
        {"feature": feature, "target": target, **results[tuple(sorted((feature, target)))]}
        for target in considered_targets for feature in considered_predictors
    ]
    target_relationships.sort(key=_rank_relationship, reverse=True)

    numeric = [column for column in work_cols if prepared[column].kind == "numeric"]
    corr_cols = numeric[:_MATRIX_LIMIT]
    matrix_values: list[list[float | None]] = []
    matrix_counts: list[list[int]] = []
    for a in corr_cols:
        values: list[float | None] = []
        counts: list[int] = []
        for b in corr_cols:
            if a == b:
                column = prepared[a]
                observed = column.values[column.observed]
                n = len(observed)
                values.append(1.0 if n >= _MIN_PAIR_ROWS and observed.min() < observed.max() else None)
                counts.append(n)
            else:
                row = results[tuple(sorted((a, b)))]
                values.append(row["pearson"])
                counts.append(row["n_complete"])
        matrix_values.append(values)
        matrix_counts.append(counts)
    return to_json_object(
        {
            "n_rows": len(study),
            "n_cols": len(active_cols),
            "target": targets[0] if targets else None,
            "targets": targets,
            "excluded_columns": sorted(get_excluded_columns(state, active)),
            "audit_only_columns": get_audit_only_columns(state, active),
            "unresolved_number_columns": sorted(unresolved),
            "numeric_cols": numeric,
            "active_cols": work_cols,
            "target_relationships": target_relationships,
            "pairs": pairs[:_PAIR_LIMIT],
            "correlation_matrix": {"columns": corr_cols, "values": matrix_values, "n_complete": matrix_counts},
            "scope": {
                "row_population": "active_study_pairwise_complete",
                "columns_considered": work_cols,
                "columns_omitted": [column for column in active_cols if column not in prepared],
                "targets_omitted": [column for column in targets if column not in prepared],
                "max_columns": _COLUMN_LIMIT,
                "min_pair_rows": _MIN_PAIR_ROWS,
                "nominal_level_cap": _NOMINAL_LEVEL_LIMIT,
                "pairs_possible": len(active_cols) * (len(active_cols) - 1) // 2,
                "pairs_considered": len(pairs),
                "pairs_available": sum(row["association_value"] is not None for row in pairs),
                "pairs_returned": min(len(pairs), _PAIR_LIMIT),
                "target_pairs_possible": len(targets) * len(predictors),
                "target_pairs_considered": len(target_relationships),
                "target_pairs_returned": len(target_relationships),
                "pair_cap": _PAIR_LIMIT,
                "matrix_column_cap": _MATRIX_LIMIT,
                "distance_correlation_cap": _DCOR_LIMIT,
                "distance_correlation_selection": "seeded uniform sample of lexicographically ordered complete pairs",
                "distance_correlation_seed": _DCOR_SEED,
            },
        }
    )
