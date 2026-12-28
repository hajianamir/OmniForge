"""Evaluate explicit monitoring evidence requirements for a model version."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from pydantic import Field, ValidationError

from omniforge.core.exceptions import MLOpsError
from omniforge.mlops.evidence import EvidenceStore
from omniforge.mlops.lifecycle_contracts import ContractModel, MonitoringContract, MonitoringWindow


class MonitoringManifest(ContractModel):
    contract: MonitoringContract
    maximum_age_seconds: int = Field(gt=0, strict=True)


def evaluate_monitoring_gate(
    store: EvidenceStore, manifest: MonitoringManifest, evidence_ids: dict[str, str], *, as_of: datetime,
) -> dict[str, Any]:
    """Require verified, fresh measurements for every metric in the bound contract."""
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise MLOpsError("Monitoring gates require a timezone-aware evaluation time.")
    expected = manifest.contract
    if expected.tenant_id != store.tenant_id:
        raise MLOpsError("Monitoring manifest belongs to another tenant.")
    results: dict[str, str] = {}
    for threshold in expected.thresholds:
        evidence_id = evidence_ids.get(threshold.metric)
        if evidence_id is None:
            results[threshold.metric] = "missing"
            continue
        record, artifact = store.read(evidence_id)
        if record.type != "monitoring_window" or record.subject_ids != (expected.model_version,):
            results[threshold.metric] = "subject_or_type_mismatch"
            continue
        try:
            payload = json.loads(artifact)
            contract = MonitoringContract.model_validate(payload["contract"])
            window = MonitoringWindow.model_validate(payload["window"])
        except (ValueError, KeyError, TypeError, ValidationError):
            raise MLOpsError("Monitoring evidence payload has an invalid schema.") from None
        if contract != expected or window.metric != threshold.metric:
            results[threshold.metric] = "contract_mismatch"
            continue
        age = (as_of - window.window_end).total_seconds()
        if age < 0 or record.produced_at > as_of:
            results[threshold.metric] = "future_evidence"
        elif age > manifest.maximum_age_seconds:
            results[threshold.metric] = "stale"
        elif window.value is None or window.sample_count < expected.minimum_sample_size or (
            window.window_end - window.window_start
        ).total_seconds() < expected.minimum_window_seconds:
            results[threshold.metric] = "insufficient_evidence"
        else:
            direction = 1 if threshold.direction == "above" else -1
            value = direction * window.value
            if value >= direction * threshold.blocking:
                results[threshold.metric] = "unhealthy"
            elif value >= direction * threshold.warning:
                results[threshold.metric] = "warning"
            else:
                results[threshold.metric] = "healthy"
    return {"eligible": all(status == "healthy" for status in results.values()), "metrics": results,
            "model_version": expected.model_version, "as_of": as_of.isoformat()}
