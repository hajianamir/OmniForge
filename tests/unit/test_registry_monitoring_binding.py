from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from omniforge.core.exceptions import MLOpsError
from omniforge.core.security import ArtifactSigner
from omniforge.core.types import ModelStage
from omniforge.mlops.evidence import EvidenceStore
from omniforge.mlops.lifecycle_contracts import (
    MetricThreshold,
    MonitoringContract,
    MonitoringWindow,
    record_monitoring_window,
)
from omniforge.mlops.monitoring_gate import MonitoringManifest
from omniforge.mlops.registry import ModelRegistry


def test_bound_monitoring_survives_reopening_and_blocks_promotion(tmp_path):
    registry = ModelRegistry.for_tenant("one", tmp_path)
    model = DecisionTreeRegressor().fit(np.arange(10).reshape(-1, 1), np.arange(10))
    registry.register_model(model, "example")
    store = EvidenceStore(tmp_path / "evidence.db", tenant_id="one", signer=ArtifactSigner())
    contract = MonitoringContract(tenant_id="one", model_version="example:1", reference_dataset_hash="a" * 64,
        feature_contract_versions=("x:1",), thresholds=(MetricThreshold(metric="psi", direction="above", warning=.2, blocking=.3),),
        label_delay_seconds=0, minimum_sample_size=10, minimum_window_seconds=60)
    manifest = MonitoringManifest(contract=contract, maximum_age_seconds=3600)
    registry.bind_monitoring("example", 1, manifest=manifest, evidence_store=store, evidence_ids={})
    registry = ModelRegistry.for_tenant("one", tmp_path)
    with pytest.raises(MLOpsError, match="monitoring evidence"):
        registry.transition_stage("example", 1, ModelStage.PRODUCTION)
    assert registry.get_version("example", 1).stage != ModelStage.PRODUCTION
    end = datetime.now(UTC)
    window = MonitoringWindow(window_start=end - timedelta(minutes=2), window_end=end, metric="psi", value=.1, sample_count=10)
    evidence = record_monitoring_window(store, contract, window, idempotency_key="window:1")
    registry.bind_monitoring("example", 1, manifest=manifest, evidence_store=store, evidence_ids={"psi": evidence.evidence_id})
    assert registry.transition_stage("example", 1, ModelStage.PRODUCTION).stage == ModelStage.PRODUCTION


def test_required_monitoring_prevents_direct_registration_promotion_and_rollback(tmp_path):
    registry = ModelRegistry.for_tenant("one", tmp_path)
    registry.require_monitoring("example")
    registry.require_monitoring("example")
    registry = ModelRegistry.for_tenant("one", tmp_path)
    model = DecisionTreeRegressor().fit(np.arange(10).reshape(-1, 1), np.arange(10))
    with pytest.raises(MLOpsError, match="staging"):
        registry.register_model(model, "example", stage=ModelStage.PRODUCTION)
    assert registry.list_versions("example") == []
    registry.register_model(model, "example", stage=ModelStage.STAGING)
    with pytest.raises(MLOpsError, match="bound monitoring"):
        registry.transition_stage("example", 1, ModelStage.PRODUCTION)
    with pytest.raises(MLOpsError, match="bound monitoring"):
        registry.rollback_production("example", target_version=1)
    assert registry.get_version("example", 1).stage == ModelStage.STAGING
