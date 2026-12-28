from __future__ import annotations

from datetime import UTC, datetime, timedelta

from omniforge.core.security import ArtifactSigner
from omniforge.mlops.evidence import EvidenceStore
from omniforge.mlops.lifecycle_contracts import (
    MetricThreshold,
    MonitoringContract,
    MonitoringWindow,
    record_monitoring_window,
)
from omniforge.mlops.monitoring_gate import MonitoringManifest, evaluate_monitoring_gate


def test_gate_checks_contract_binding_missing_metrics_and_freshness(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db", tenant_id="one", signer=ArtifactSigner("test-only-" + "x" * 40))
    contract = MonitoringContract(
        tenant_id="one", model_version="model:1", reference_dataset_hash="a" * 64,
        feature_contract_versions=("amount:1",), thresholds=(MetricThreshold(metric="psi", direction="above", warning=.2, blocking=.3),),
        label_delay_seconds=60, minimum_sample_size=100, minimum_window_seconds=60,
    )
    manifest = MonitoringManifest(contract=contract, maximum_age_seconds=300)
    end = datetime(2026, 1, 1, tzinfo=UTC)
    window = MonitoringWindow(window_start=end - timedelta(minutes=2), window_end=end, metric="psi", value=.1, sample_count=100)
    evidence = record_monitoring_window(store, contract, window, idempotency_key="window:1")
    ids = {"psi": evidence.evidence_id}
    assert evaluate_monitoring_gate(store, manifest, ids, as_of=end)["eligible"]
    assert evaluate_monitoring_gate(store, manifest, {}, as_of=end)["metrics"] == {"psi": "missing"}
    assert evaluate_monitoring_gate(store, manifest, ids, as_of=end + timedelta(seconds=301))["metrics"] == {"psi": "stale"}
    changed = manifest.model_copy(update={"contract": contract.model_copy(update={"reference_dataset_hash": "b" * 64})})
    assert evaluate_monitoring_gate(store, changed, ids, as_of=end)["metrics"] == {"psi": "contract_mismatch"}
    small = record_monitoring_window(store, contract, window.model_copy(update={"sample_count": 2}), idempotency_key="small")
    assert evaluate_monitoring_gate(store, manifest, {"psi": small.evidence_id}, as_of=end)["metrics"] == {"psi": "insufficient_evidence"}
