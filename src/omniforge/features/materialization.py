"""Recoverable, tenant-scoped materialization of immutable feature snapshots."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from omniforge.core.exceptions import FeatureEngineeringError
from omniforge.core.performance import compute_df_fingerprint
from omniforge.core.security import _locked_file_path
from omniforge.data.feature_store import LocalFeatureStore, _validate_store_identifier
from omniforge.features.contract_validation import validate_feature
from omniforge.mlops.evidence import EvidenceRecord, EvidenceStore
from omniforge.mlops.lifecycle_contracts import FeatureContract


class FeatureMaterializer:
    """Publish one complete feature view version with replayable signed intent."""

    def __init__(self, root: Path, evidence: EvidenceStore) -> None:
        tenant = hashlib.sha256(evidence.tenant_id.encode()).hexdigest()
        self.root = root / tenant
        self.root.mkdir(parents=True, exist_ok=True)
        self.evidence = evidence

    def materialize(
        self, frame: pd.DataFrame, *, view: str, version: str,
        join_keys: tuple[str, ...], timestamp_column: str,
        contracts: tuple[FeatureContract, ...], as_of: datetime,
    ) -> tuple[LocalFeatureStore, EvidenceRecord]:
        """Retry a full snapshot after interruption using identical input and evaluation time."""
        _validate_store_identifier(view, "feature view")
        if not version.strip() or not join_keys or not contracts:
            raise FeatureEngineeringError("Materialization requires version, keys and feature contracts.")
        if not frame.columns.is_unique or len(set(join_keys)) != len(join_keys) or timestamp_column in join_keys:
            raise FeatureEngineeringError("Materialization columns and key roles must be unambiguous.")
        required = set(join_keys) | {timestamp_column}
        names = [contract.name for contract in contracts]
        if len(set(names)) != len(names) or set(names) & required or set(frame.columns) != required | set(names):
            raise FeatureEngineeringError("Every feature column must have one contract and distinct control columns.")
        if frame.empty or frame[list(required)].isna().any().any():
            raise FeatureEngineeringError("Materialization requires observed entity keys and event timestamps.")
        snapshot = frame.copy(deep=True)
        snapshot[timestamp_column] = pd.to_datetime(snapshot[timestamp_column], utc=True, errors="coerce")
        if snapshot[timestamp_column].isna().any() or snapshot.duplicated([*join_keys, timestamp_column]).any():
            raise FeatureEngineeringError("Entity and event-time keys must be valid and unique within the snapshot.")
        reports = [validate_feature(snapshot[c.name], snapshot[timestamp_column], c, as_of=as_of) for c in contracts]
        if any(report["status"] != "healthy" for report in reports):
            raise FeatureEngineeringError("Feature snapshot failed its contract checks.")
        request = {
            "schema_version": 1, "view": view, "version": version,
            "join_keys": join_keys, "timestamp_column": timestamp_column,
            "input_hash": compute_df_fingerprint(snapshot), "checks": reports,
        }
        artifact = json.dumps(request, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        identity = json.dumps([view, version], separators=(",", ":"))
        location = self.root / hashlib.sha256(identity.encode()).hexdigest()
        lock_path = self.root / (location.name + ".lock")
        record = EvidenceRecord.create(
            artifact=artifact, tenant_id=self.evidence.tenant_id, evidence_type="feature_materialization_intent",
            version="1", subject_ids=(identity,), produced_at=as_of, signer=self.evidence.signer,
        )
        with _locked_file_path(lock_path):
            self.evidence.put(record, artifact, idempotency_key="feature-materialization:" + identity)
            store = LocalFeatureStore(location)
            store.register_feature_view(
                view, snapshot, join_keys=list(join_keys), timestamp_column=timestamp_column,
                ttl_seconds=min(c.freshness_sla_seconds for c in contracts),
                tags={"version": version, "intent_evidence_id": record.evidence_id},
            )
            complete = EvidenceRecord.create(
                artifact=artifact, tenant_id=self.evidence.tenant_id, evidence_type="feature_materialization_completed",
                version="1", subject_ids=(identity,), produced_at=as_of, signer=self.evidence.signer,
            )
            self.evidence.put(complete, artifact, idempotency_key="feature-materialization-completed:" + identity)
        return store, complete
