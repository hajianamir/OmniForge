from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest

from omniforge.core.exceptions import MLOpsError
from omniforge.core.security import ArtifactSigner
from omniforge.mlops.evidence import EvidenceRecord, EvidenceStore


def test_concurrent_retries_tenant_isolation_and_tamper_detection(tmp_path):
    signer = ArtifactSigner("test-only-evidence-key-" + "x" * 40)
    artifact = b'{"status":"healthy","sample_count":600}'
    record = EvidenceRecord.create(
        artifact=artifact, tenant_id="one", evidence_type="monitoring_window",
        version="1", subject_ids=("model:1",), produced_at=datetime.now(UTC), signer=signer,
    )
    path = tmp_path / "evidence.sqlite"
    store = EvidenceStore(path, tenant_id="one", signer=signer)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: store.put(record, artifact, idempotency_key="window:1"), range(8)))
    assert results == [record] * 8
    assert store.get(record.evidence_id) == record
    assert store.find_by_key("window:1") == (record, artifact)
    assert store.find_by_key("missing") is None
    other = EvidenceStore(path, tenant_id="two", signer=signer)
    assert other.find_by_key("window:1") is None
    with pytest.raises(MLOpsError, match="unavailable"):
        other.get(record.evidence_id)
    with pytest.raises(MLOpsError, match="verification"):
        other.put(record, artifact, idempotency_key="window:1")
    changed = EvidenceRecord.create(
        artifact=b'{}', tenant_id="one", evidence_type="monitoring_window", version="1",
        subject_ids=("model:1",), produced_at=record.produced_at, signer=signer,
    )
    with pytest.raises(MLOpsError, match="different evidence"):
        store.put(changed, b'{}', idempotency_key="window:1")
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE evidence_v1 SET artifact=?", (b'{}',))
    with pytest.raises(MLOpsError, match="integrity"):
        store.get(record.evidence_id)
    with pytest.raises(MLOpsError, match="integrity"):
        store.find_by_key("window:1")


def test_envelope_changes_invalidate_signature():
    signer = ArtifactSigner("test-only-evidence-key-" + "x" * 40)
    record = EvidenceRecord.create(
        artifact=b'{}', tenant_id="one", evidence_type="evaluation", version="1",
        subject_ids=("model:1",), produced_at=datetime.now(UTC), signer=signer,
    )
    for update in ({"tenant_id": "two"}, {"subject_ids": ("model:2",)}, {"version": "2"}):
        assert not record.model_copy(update=update).verify(b'{}', signer)
