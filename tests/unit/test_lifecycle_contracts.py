from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from omniforge.core.security import ArtifactSigner
from omniforge.mlops.evidence import EvidenceStore
from omniforge.mlops.lifecycle_contracts import (
    MetricThreshold,
    MonitoringContract,
    MonitoringWindow,
    record_monitoring_window,
)


@pytest.mark.parametrize("count,value,status", [(5, 0.9, "insufficient_evidence"), (100, None, "insufficient_evidence"),
                                                (100, 0.1, "healthy"), (100, 0.2, "warning"), (100, 0.3, "unhealthy")])
def test_monitoring_decision_survives_signed_storage(tmp_path, count, value, status):
    store = EvidenceStore(tmp_path / "evidence.db", tenant_id="tenant", signer=ArtifactSigner("test-only-" + "x" * 40))
    contract = MonitoringContract(
        tenant_id="tenant", model_version="model:1", reference_dataset_hash="a" * 64,
        feature_contract_versions=("feature:1",), thresholds=(MetricThreshold(metric="psi", direction="above", warning=0.2, blocking=0.3),),
        label_delay_seconds=3600, minimum_sample_size=100, minimum_window_seconds=60,
    )
    start = datetime(2026, 1, 1, tzinfo=UTC)
    window = MonitoringWindow(window_start=start, window_end=start + timedelta(minutes=2), metric="psi", value=value, sample_count=count)
    record = record_monitoring_window(store, contract, window, idempotency_key="one")
    assert record_monitoring_window(store, contract, window, idempotency_key="one") == record
    result = json.loads(store.read(record.evidence_id)[1])
    assert result["status"] == status
    assert result["automatic_approval_eligible"] == (status == "healthy")


def test_threshold_and_future_schema_validation():
    for fields in ({"warning": 0.3, "blocking": 0.2}, {"warning": float("nan"), "blocking": 0.3},
                   {"warning": 0.2, "blocking": 0.3, "schema_version": 2}):
        with pytest.raises(ValidationError):
            MetricThreshold(metric="psi", direction="above", **fields)
