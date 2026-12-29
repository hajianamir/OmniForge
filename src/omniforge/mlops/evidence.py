"""Versioned, immutable evidence envelopes with tenant-scoped retry protection."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from omniforge.core.exceptions import MLOpsError
from omniforge.core.security import ArtifactSigner
from omniforge.data.feature_store import _sqlite_conn

_CONTEXT = b"omniforge:evidence:v1"


class EvidenceRecord(BaseModel):
    """The signed envelope binds identity, provenance and exact artifact bytes."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal[1] = 1
    type: str = Field(min_length=1)
    version: str = Field(min_length=1)
    subject_ids: tuple[str, ...] = Field(min_length=1)
    artifact_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    tenant_id: str = Field(min_length=1)
    produced_at: AwareDatetime
    evidence_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    signature: str = Field(pattern=r"^[0-9a-f]{64}$")

    def canonical_bytes(self) -> bytes:
        fields = self.model_dump(mode="json", exclude={"evidence_id", "signature"})
        return json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

    @classmethod
    def create(
        cls, *, artifact: bytes, tenant_id: str, evidence_type: str,
        version: str, subject_ids: tuple[str, ...], produced_at: datetime,
        signer: ArtifactSigner,
    ) -> EvidenceRecord:
        record = cls(
            type=evidence_type, version=version, subject_ids=subject_ids,
            artifact_hash=hashlib.sha256(artifact).hexdigest(), tenant_id=tenant_id,
            produced_at=produced_at, evidence_id="0" * 64, signature="0" * 64,
        )
        payload = record.canonical_bytes()
        return record.model_copy(update={
            "evidence_id": hashlib.sha256(payload).hexdigest(),
            "signature": signer.sign_bytes(payload, context=_CONTEXT),
        })

    def verify(self, artifact: bytes, signer: ArtifactSigner) -> bool:
        payload = self.canonical_bytes()
        return (
            hashlib.sha256(artifact).hexdigest() == self.artifact_hash
            and hashlib.sha256(payload).hexdigest() == self.evidence_id
            and signer.verify_bytes(payload, self.signature, context=_CONTEXT)
        )


class EvidenceStore:
    """Append-only SQLite evidence storage scoped to a trusted caller's tenant."""

    def __init__(self, path: Path, *, tenant_id: str, signer: ArtifactSigner) -> None:
        if not tenant_id.strip():
            raise MLOpsError("Evidence storage requires a tenant identifier.")
        self.path = path
        self.tenant_id = tenant_id
        self.signer = signer
        path.parent.mkdir(parents=True, exist_ok=True)
        with _sqlite_conn(path) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS evidence_v1 (
                tenant_id TEXT NOT NULL, idempotency_key TEXT NOT NULL,
                evidence_id TEXT NOT NULL, envelope TEXT NOT NULL, artifact BLOB NOT NULL,
                PRIMARY KEY (tenant_id, idempotency_key), UNIQUE (tenant_id, evidence_id))""")

    def put(self, record: EvidenceRecord, artifact: bytes, *, idempotency_key: str) -> EvidenceRecord:
        if not idempotency_key.strip():
            raise MLOpsError("Evidence writes require an idempotency key.")
        if record.tenant_id != self.tenant_id or not record.verify(artifact, self.signer):
            raise MLOpsError("Evidence integrity or tenant verification failed.")
        with _sqlite_conn(self.path, timeout=30) as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                "SELECT evidence_id FROM evidence_v1 WHERE tenant_id=? AND idempotency_key=?",
                (self.tenant_id, idempotency_key),
            ).fetchone()
            if previous:
                if previous[0] != record.evidence_id:
                    raise MLOpsError("Idempotency key already binds different evidence.")
                return self.get(record.evidence_id)
            try:
                connection.execute("INSERT INTO evidence_v1 VALUES (?, ?, ?, ?, ?)", (
                    self.tenant_id, idempotency_key, record.evidence_id, record.model_dump_json(), artifact,
                ))
            except sqlite3.IntegrityError as exc:
                raise MLOpsError("Evidence is already registered under another idempotency key.") from exc
        return record

    def get(self, evidence_id: str) -> EvidenceRecord:
        return self.read(evidence_id)[0]

    def find_by_key(self, idempotency_key: str) -> tuple[EvidenceRecord, bytes] | None:
        """Retrieve a verified checkpoint within this tenant's idempotency namespace."""
        with _sqlite_conn(self.path) as connection:
            row = connection.execute(
                "SELECT evidence_id FROM evidence_v1 WHERE tenant_id=? AND idempotency_key=?",
                (self.tenant_id, idempotency_key),
            ).fetchone()
        return None if row is None else self.read(row[0])

    def read(self, evidence_id: str) -> tuple[EvidenceRecord, bytes]:
        """Return verified evidence and the exact artifact used to produce it."""
        with _sqlite_conn(self.path) as connection:
            row = connection.execute(
                "SELECT envelope, artifact FROM evidence_v1 WHERE tenant_id=? AND evidence_id=?",
                (self.tenant_id, evidence_id),
            ).fetchone()
        if row is None:
            raise MLOpsError("Evidence is unavailable for this tenant.")
        try:
            record = EvidenceRecord.model_validate_json(row[0])
        except ValidationError:
            raise MLOpsError("Stored evidence has an invalid or unsupported envelope.") from None
        if record.evidence_id != evidence_id or record.tenant_id != self.tenant_id or not record.verify(row[1], self.signer):
            raise MLOpsError("Stored evidence failed integrity verification.")
        return record, bytes(row[1])
