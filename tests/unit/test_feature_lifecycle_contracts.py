from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from omniforge.core.exceptions import MLOpsError
from omniforge.core.security import ArtifactSigner
from omniforge.features.contract_validation import compare_feature_skew, record_feature_validation, validate_feature
from omniforge.mlops.evidence import EvidenceStore
from omniforge.mlops.lifecycle_contracts import FeatureContract


def contract():
    return FeatureContract(
        name="amount", dtype="float64", nullable=False, allowed_range=(0, 100),
        freshness_sla_seconds=60, completeness_floor=1, owner="owner", approver="reviewer",
        version="1", transformation_hash="a" * 64,
    )


def test_freshness_range_and_completeness_are_independent():
    values = pd.Series([50.0, 120.0, None])
    times = pd.Series(pd.to_datetime(["2026-01-01T00:00:00Z"] * 3))
    result = validate_feature(values, times, contract(), as_of=datetime(2026, 1, 1, 0, 2, tzinfo=UTC))
    assert result["status"] == "unhealthy"
    assert set(result["issues"]) == {"null_values", "range_violation", "freshness_violation", "completeness_below_floor"}


def test_definition_mismatch_survives_identical_values_and_small_samples():
    original = contract()
    changed = original.model_copy(update={"transformation_hash": "b" * 64})
    values = pd.Series([1.0, 2.0, 3.0])
    result = compare_feature_skew(values, values, original, changed, minimum_sample_size=3)
    assert result["value_skew"]["value"] == 0
    assert result["definitional_skew"] == {"mismatch": True, "fields": ["transformation_hash"]}
    result = compare_feature_skew(values, values, original, changed, minimum_sample_size=4)
    assert result["value_skew"]["status"] == "insufficient_evidence"
    assert result["definitional_skew"]["mismatch"]


def test_feature_evidence_binds_values_even_when_check_status_is_identical(tmp_path):
    instant = datetime(2026, 1, 1, tzinfo=UTC)
    store = EvidenceStore(tmp_path / "evidence.db", tenant_id="one", signer=ArtifactSigner("test-only-" + "x" * 40))
    times = pd.Series([instant, instant])
    values = pd.Series([1.0, 2.0])
    first = record_feature_validation(store, values, times, contract(), as_of=instant, subject_id="view:1", idempotency_key="batch:1")
    assert store.get(first.evidence_id) == first
    assert record_feature_validation(store, values, times, contract(), as_of=instant, subject_id="view:1", idempotency_key="batch:1") == first
    with pytest.raises(MLOpsError, match="different evidence"):
        record_feature_validation(store, values + 1, times, contract(), as_of=instant, subject_id="view:1", idempotency_key="batch:1")
