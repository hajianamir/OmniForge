from __future__ import annotations

from datetime import UTC, datetime

import pytest

from omniforge.copilot.copilot_ops import CaseOutcome, CaseResult, CopilotOpsError, EvalReport
from omniforge.copilot.evaluation_dataset import (
    EvaluationDataset,
    EvaluationExample,
    evaluate_registered_dataset,
    record_evaluation_feedback,
    register_evaluation_dataset,
)
from omniforge.core.security import ArtifactSigner
from omniforge.mlops.evidence import EvidenceStore


def test_dataset_binding_split_checks_and_redacted_feedback(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db", tenant_id="one", signer=ArtifactSigner("test-only-" + "x" * 40))
    now = datetime.now(UTC)
    dataset = EvaluationDataset(name="test", version="1", examples=(
        EvaluationExample(case_id="a", prompt="private prompt", reference_answer_or_rubric="answer", split="test"),
        EvaluationExample(case_id="b", prompt="training prompt", reference_answer_or_rubric="answer", split="train"),
    ))
    manifest = register_evaluation_dataset(store, dataset, produced_at=now)
    assert b"private prompt" not in store.read(manifest.evidence_id)[1]
    report = EvalReport((CaseResult("a", CaseOutcome.CORRECT, (), False, "detail"),))
    options = dict(baseline_version="base:1", candidate_version="new:1", minimum_sample_size=1, evaluated_at=now, idempotency_key="run:1")
    evidence = evaluate_registered_dataset(store, manifest.evidence_id, report, report, **options)
    wrong = EvalReport((CaseResult("b", CaseOutcome.CORRECT, (), False, "detail"),))
    with pytest.raises(CopilotOpsError, match="test split"):
        evaluate_registered_dataset(store, manifest.evidence_id, wrong, wrong, **options)
    feedback = record_evaluation_feedback(store, evaluation_id=evidence.evidence_id, rater_id="person@example.com",
        text="Contact reviewer@example.com", produced_at=now, idempotency_key="feedback:1")
    saved = store.read(feedback.evidence_id)[1]
    assert b"person@example.com" not in saved and b"reviewer@example.com" not in saved
    assert b"[REDACTED]" in saved
