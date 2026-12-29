"""Tenant-scoped label arrival accounting with replayable observation windows."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Self

from pydantic import AwareDatetime, model_validator
from pydantic_core import PydanticCustomError

from omniforge.core.exceptions import MLOpsError
from omniforge.data.feature_store import _sqlite_conn
from omniforge.mlops.evidence import EvidenceRecord, EvidenceStore
from omniforge.mlops.lifecycle_contracts import ContractModel, Identifier


class LabelExpectation(ContractModel):
    model_version: Identifier
    prediction_id: Identifier
    predicted_at: AwareDatetime
    expected_at: AwareDatetime

    @model_validator(mode="after")
    def ordered_times(self) -> Self:
        if self.expected_at < self.predicted_at:
            raise PydanticCustomError("unordered_label_times", "Label deadline must follow prediction time.")
        return self


class LabelArrivalTracker:
    """Record expected and actual arrivals without retaining outcome values."""

    def __init__(self, path: Path, evidence: EvidenceStore) -> None:
        self.path = path
        self.evidence = evidence
        path.parent.mkdir(parents=True, exist_ok=True)
        with _sqlite_conn(path) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS label_arrivals_v1 (
                tenant TEXT NOT NULL, model TEXT NOT NULL, prediction TEXT NOT NULL,
                expected_record TEXT NOT NULL, arrived_at REAL,
                PRIMARY KEY (tenant, model, prediction))""")

    def expect(self, record: LabelExpectation) -> None:
        key = (self.evidence.tenant_id, record.model_version, record.prediction_id)
        with _sqlite_conn(self.path, timeout=30) as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                "SELECT expected_record FROM label_arrivals_v1 WHERE tenant=? AND model=? AND prediction=?", key,
            ).fetchone()
            if previous:
                if LabelExpectation.model_validate_json(previous[0]) != record:
                    raise MLOpsError("Prediction already has a different label expectation.")
                return
            connection.execute("INSERT INTO label_arrivals_v1 VALUES (?, ?, ?, ?, NULL)", (*key, record.model_dump_json()))

    def arrive(self, model_version: str, prediction_id: str, *, arrived_at: datetime) -> None:
        self._validate_time(arrived_at)
        key = (self.evidence.tenant_id, model_version, prediction_id)
        with _sqlite_conn(self.path, timeout=30) as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                "SELECT expected_record, arrived_at FROM label_arrivals_v1 WHERE tenant=? AND model=? AND prediction=?", key,
            ).fetchone()
            if previous is None:
                raise MLOpsError("Prediction has no label expectation for this tenant.")
            expected = LabelExpectation.model_validate_json(previous[0])
            if arrived_at < expected.predicted_at:
                raise MLOpsError("A label arrival cannot precede prediction time.")
            timestamp = arrived_at.timestamp()
            if previous[1] is not None and previous[1] != timestamp:
                raise MLOpsError("Prediction already has a different arrival timestamp.")
            connection.execute(
                "UPDATE label_arrivals_v1 SET arrived_at=? WHERE tenant=? AND model=? AND prediction=?", (timestamp, *key),
            )

    @staticmethod
    def _validate_time(value: datetime) -> None:
        if value.tzinfo is None or value.utcoffset() is None:
            raise MLOpsError("Label tracking requires timezone-aware timestamps.")

    def report(self, model_version: str, *, start: datetime, end: datetime, as_of: datetime) -> EvidenceRecord:
        for value in (start, end, as_of):
            self._validate_time(value)
        if start >= end or as_of < end:
            raise MLOpsError("Label report requires a closed prediction window and a later evaluation time.")
        counts = dict(expected=0, arrived=0, pending=0, overdue=0, arrived_late=0)
        with _sqlite_conn(self.path) as connection:
            rows = connection.execute(
                "SELECT expected_record, arrived_at FROM label_arrivals_v1 WHERE tenant=? AND model=?",
                (self.evidence.tenant_id, model_version),
            )
            for envelope, arrival in rows:
                record = LabelExpectation.model_validate_json(envelope)
                if not start <= record.predicted_at < end:
                    continue
                counts["expected"] += 1
                if arrival is not None and arrival <= as_of.timestamp():
                    counts["arrived"] += 1
                    counts["arrived_late"] += int(arrival > record.expected_at.timestamp())
                elif record.expected_at <= as_of:
                    counts["overdue"] += 1
                else:
                    counts["pending"] += 1
        payload = json.dumps({
            "schema_version": 1, "model_version": model_version,
            "window_start": start.isoformat(), "window_end": end.isoformat(), "as_of": as_of.isoformat(),
            "counts": counts, "stale_label_alert": counts["overdue"] > 0,
            "label_coverage": counts["arrived"] / counts["expected"] if counts["expected"] else None,
        }, sort_keys=True, separators=(",", ":")).encode()
        evidence_record = EvidenceRecord.create(
            artifact=payload, tenant_id=self.evidence.tenant_id, evidence_type="label_arrival_report",
            version="1", subject_ids=(model_version,), produced_at=as_of, signer=self.evidence.signer,
        )
        return self.evidence.put(evidence_record, payload, idempotency_key="label-report:" + evidence_record.evidence_id)
