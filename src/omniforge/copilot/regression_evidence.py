"""Paired Copilot evaluation evidence with tenant-keyed content identifiers."""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any

from scipy.stats import binomtest

from omniforge.copilot.copilot_ops import CopilotOpsError, EvalReport
from omniforge.core.security import ArtifactSigner
from omniforge.mlops.evidence import EvidenceRecord, EvidenceStore


def content_identifier(text: str, *, tenant_id: str, purpose: str, signer: ArtifactSigner) -> dict[str, Any]:
    """Identify prompt, response or rater content without persisting that content."""
    if not tenant_id.strip() or purpose not in {"prompt", "response", "rater", "case"}:
        raise CopilotOpsError("Content identifiers require a tenant and supported purpose.")
    context = json.dumps(["omniforge:llm-content:v1", tenant_id, purpose], separators=(",", ":")).encode()
    return {"hmac_sha256": signer.sign_bytes(text.encode(), context=context), "length": len(text), "purpose": purpose}


def record_paired_evaluation(
    store: EvidenceStore, baseline: EvalReport, candidate: EvalReport, *,
    dataset_version: str, baseline_version: str, candidate_version: str,
    minimum_sample_size: int, evaluated_at: datetime, idempotency_key: str,
    alpha: float = 0.05,
) -> EvidenceRecord:
    """Detect binary pass-rate regression using the exact paired discordance test.

    The test conditions on discordant cases. Its null is equal marginal pass
    probabilities. Failure to reject provides no equivalence guarantee.
    """
    if isinstance(minimum_sample_size, bool) or not isinstance(minimum_sample_size, int) or minimum_sample_size < 1:
        raise CopilotOpsError("Specify a positive integer minimum evaluation size.")
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise CopilotOpsError("Evaluation alpha must lie strictly between zero and one.")
    if not all(value.strip() for value in (dataset_version, baseline_version, candidate_version)):
        raise CopilotOpsError("Evaluation dataset and model versions are required.")
    left = {result.case_id: result for result in baseline.results}
    right = {result.case_id: result for result in candidate.results}
    if len(left) != len(baseline.results) or len(right) != len(candidate.results) or left.keys() != right.keys():
        raise CopilotOpsError("Paired evaluation requires identical, unique case identifiers.")
    losses = sum(left[key].passed and not right[key].passed for key in left)
    gains = sum(not left[key].passed and right[key].passed for key in left)
    n = len(left)
    p_value = float(binomtest(losses, losses + gains, p=0.5, alternative="greater").pvalue) if losses + gains else 1.0
    if n < minimum_sample_size:
        status = "insufficient_evidence"
    elif p_value < alpha:
        status = "regression_detected"
    else:
        status = "no_regression_detected"
    payload = {
        "schema_version": 1, "dataset_version": dataset_version,
        "baseline_version": baseline_version, "candidate_version": candidate_version,
        "method": "exact_mcnemar_one_sided", "sample_count": n,
        "minimum_sample_size": minimum_sample_size, "losses": losses, "gains": gains,
        "pass_rate_delta": (gains - losses) / n if n else None,
        "p_value": p_value, "alpha": alpha, "status": status,
        "equivalence_established": False,
        "cases": [{"case": content_identifier(key, tenant_id=store.tenant_id, purpose="case", signer=store.signer),
                   "baseline_passed": left[key].passed, "candidate_passed": right[key].passed} for key in sorted(left)],
    }
    artifact = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    record = EvidenceRecord.create(
        artifact=artifact, tenant_id=store.tenant_id, evidence_type="llm_paired_evaluation", version="1",
        subject_ids=(candidate_version, dataset_version), produced_at=evaluated_at, signer=store.signer,
    )
    return store.put(record, artifact, idempotency_key=idempotency_key)
