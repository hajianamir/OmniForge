from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from omniforge.copilot.copilot_ops import CaseOutcome, CaseResult, CopilotOpsError, EvalReport
from omniforge.copilot.regression_evidence import content_identifier, record_paired_evaluation
from omniforge.core.security import ArtifactSigner
from omniforge.mlops.evidence import EvidenceStore


def test_paired_evaluation_records_exact_regression_without_raw_case_ids(tmp_path):
    signer = ArtifactSigner("test-only-" + "x" * 40)
    store = EvidenceStore(tmp_path / "evidence.db", tenant_id="one", signer=signer)
    baseline = EvalReport(tuple(CaseResult(f"private-case-{i}", CaseOutcome.CORRECT, (), False, "private detail") for i in range(10)))
    candidate = EvalReport(tuple(CaseResult(item.case_id, CaseOutcome.ERROR, (), False, "private error") for item in reversed(baseline.results)))
    options = dict(dataset_version="eval:1", baseline_version="base:1", candidate_version="new:1", minimum_sample_size=10, evaluated_at=datetime.now(UTC))
    record = record_paired_evaluation(store, baseline, candidate, idempotency_key="run:1", **options)
    artifact = store.read(record.evidence_id)[1]
    report = json.loads(artifact)
    assert report["p_value"] == 1 / 1024
    assert report["status"] == "regression_detected" and report["pass_rate_delta"] == -1
    assert b"private" not in artifact
    options["minimum_sample_size"] = 11
    small = record_paired_evaluation(store, baseline, candidate, idempotency_key="run:2", **options)
    assert json.loads(store.read(small.evidence_id)[1])["status"] == "insufficient_evidence"
    with pytest.raises(CopilotOpsError, match="unique"):
        record_paired_evaluation(store, baseline, EvalReport(candidate.results[:-1]), idempotency_key="bad", **options)
    a = content_identifier("short prompt", tenant_id="one", purpose="prompt", signer=signer)
    b = content_identifier("short prompt", tenant_id="two", purpose="prompt", signer=signer)
    assert a["hmac_sha256"] != b["hmac_sha256"] and a["length"] == 12
