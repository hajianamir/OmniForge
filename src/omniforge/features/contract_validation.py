"""Feature contract checks and independent value and definition skew reports."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from omniforge.core.exceptions import FeatureEngineeringError
from omniforge.mlops.evidence import EvidenceRecord, EvidenceStore
from omniforge.mlops.lifecycle_contracts import FeatureContract


def validate_feature(
    values: pd.Series, event_times: pd.Series, contract: FeatureContract, *, as_of: datetime,
) -> dict[str, Any]:
    """Check schema and row freshness against an explicit evaluation instant."""
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise FeatureEngineeringError("Feature evaluation requires a timezone-aware instant.")
    if not values.index.equals(event_times.index):
        raise FeatureEngineeringError("Feature values and event timestamps must align.")
    times = pd.to_datetime(event_times, utc=True, errors="coerce")
    age = (pd.Timestamp(as_of) - times).dt.total_seconds()
    observed = values.dropna()
    completeness = float(values.notna().mean()) if len(values) else 0.0
    issues = []
    if str(values.dtype) != contract.dtype:
        issues.append("dtype_mismatch")
    if not contract.nullable and values.isna().any():
        issues.append("null_values")
    if completeness < contract.completeness_floor:
        issues.append("completeness_below_floor")
    if times.isna().any() or (age < 0).any() or (age > contract.freshness_sla_seconds).any():
        issues.append("freshness_violation")
    if contract.allowed_range is not None:
        numeric = pd.to_numeric(observed, errors="coerce")
        if not np.isfinite(numeric.to_numpy(dtype=float)).all() or not numeric.between(*contract.allowed_range).all():
            issues.append("range_violation")
    if contract.allowed_categories is not None and not observed.isin(contract.allowed_categories).all():
        issues.append("category_violation")
    if contract.deprecation_status == "retired":
        issues.append("retired_feature")
    return {"status": "insufficient_evidence" if values.empty else "unhealthy" if issues else "healthy",
            "sample_count": len(values), "completeness": completeness, "issues": issues,
            "contract": contract.model_dump(mode="json")}


def compare_feature_skew(
    offline: pd.Series, online: pd.Series, offline_contract: FeatureContract,
    online_contract: FeatureContract, *, minimum_sample_size: int,
) -> dict[str, Any]:
    """Report definition differences separately from observed distribution distances."""
    if isinstance(minimum_sample_size, bool) or not isinstance(minimum_sample_size, int) or minimum_sample_size < 1:
        raise FeatureEngineeringError("Skew comparison requires a positive minimum sample size.")
    fields = ("name", "version", "dtype", "transformation_hash", "nullable", "allowed_range", "allowed_categories")
    differences = [field for field in fields if getattr(offline_contract, field) != getattr(online_contract, field)]
    left, right = offline.dropna(), online.dropna()
    report: dict[str, Any] = {
        "definitional_skew": {"mismatch": bool(differences), "fields": differences},
        "value_skew": {"status": "insufficient_evidence", "offline_count": len(left), "online_count": len(right),
                       "offline_missing": int(offline.isna().sum()), "online_missing": int(online.isna().sum())},
    }
    if min(len(left), len(right)) < minimum_sample_size:
        return report
    if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
        if not np.isfinite(left.to_numpy(dtype=float)).all() or not np.isfinite(right.to_numpy(dtype=float)).all():
            raise FeatureEngineeringError("Skew comparisons require finite observed numeric values.")
        distance = float(ks_2samp(left, right).statistic)
        metric = "ks_distance"
    else:
        left_freq = left.value_counts(normalize=True)
        right_freq = right.value_counts(normalize=True)
        support = left_freq.index.union(right_freq.index)
        distance = float((left_freq.reindex(support, fill_value=0) - right_freq.reindex(support, fill_value=0)).abs().sum() / 2)
        metric = "total_variation"
    report["value_skew"].update(status="measured", metric=metric, value=distance)
    return report


def record_feature_validation(
    store: EvidenceStore, values: pd.Series, event_times: pd.Series, contract: FeatureContract,
    *, as_of: datetime, subject_id: str, idempotency_key: str,
) -> EvidenceRecord:
    """Persist feature checks with fingerprints of the evaluated rows and timestamps."""
    from omniforge.core.performance import compute_df_fingerprint

    report = validate_feature(values, event_times, contract, as_of=as_of)
    report["input_hash"] = compute_df_fingerprint(pd.DataFrame({
        "value": values.to_numpy(), "event_time": event_times.to_numpy(),
    }, index=values.index))
    report["as_of"] = as_of.isoformat()
    artifact = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    record = EvidenceRecord.create(
        artifact=artifact, tenant_id=store.tenant_id, evidence_type="feature_validation",
        version="1", subject_ids=(subject_id,), produced_at=as_of, signer=store.signer,
    )
    return store.put(record, artifact, idempotency_key=idempotency_key)
