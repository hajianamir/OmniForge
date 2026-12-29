from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from omniforge.copilot.copilot_ops import CopilotOpsError
from omniforge.copilot.evaluation_dataset import EvaluationDataset, EvaluationExample, register_evaluation_dataset
from omniforge.copilot.evaluation_runner import EvaluationJudgment, EvaluationTarget, run_registered_evaluation
from omniforge.core.exceptions import MLOpsError
from omniforge.core.security import ArtifactSigner
from omniforge.mlops.evidence import EvidenceStore


@pytest.fixture
def run_context(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db", tenant_id="tenant", signer=ArtifactSigner("test-" + "x" * 40))
    now = datetime.now(UTC)
    dataset = EvaluationDataset(name="qa", version="1", examples=(
        EvaluationExample(case_id="heldout", prompt="private test question", reference_answer_or_rubric="secret reference", split="test"),
        EvaluationExample(case_id="train", prompt="excluded question", reference_answer_or_rubric="reference", split="train"),
    ))
    manifest = register_evaluation_dataset(store, dataset, produced_at=now)
    return store, dataset, manifest.evidence_id, dict(judge_version="exact:1", minimum_sample_size=1,
        evaluated_at=now, idempotency_key="trial-1")


def test_execution_uses_exact_test_prompts_and_reuses_checkpoints(run_context):
    store, dataset, dataset_id, options = run_context
    calls = []

    def generate(prompt, *, request_id):
        calls.append((prompt, request_id))
        return "private response"

    def judge(example, response):
        assert example.reference_answer_or_rubric == "secret reference"
        assert response == "private response"
        return EvaluationJudgment(passed=True, citation_check="not_applicable")

    targets = dict(baseline=EvaluationTarget("base:1", generate), candidate=EvaluationTarget("new:1", generate), judge=judge)
    result = run_registered_evaluation(store, dataset, dataset_id, **targets, **options)
    assert run_registered_evaluation(store, dataset, dataset_id, **targets, **options) == result
    assert [prompt for prompt, _ in calls] == ["private test question"] * 2
    assert calls[0][1] != calls[1][1]
    payload = json.loads(store.read(result.evidence_id)[1])
    for evidence_id in payload["case_evidence_ids"]:
        saved = store.read(evidence_id)[1]
        assert b"private response" not in saved and b"secret reference" not in saved
    comparison = json.loads(store.read(payload["comparison_id"])[1])
    assert comparison["sample_count"] == 1
    assert comparison["status"] == "no_regression_detected"
    with pytest.raises(MLOpsError, match="Idempotency"):
        run_registered_evaluation(store, dataset, dataset_id, **targets, **{**options, "judge_version": "changed"})
    assert len(calls) == 2


def test_changed_content_rejected_before_provider_execution(run_context):
    store, dataset, dataset_id, options = run_context

    def forbidden(prompt, *, request_id):
        pytest.fail("Provider must not run on a changed manifest")

    changed = dataset.model_copy(update={"examples": (dataset.examples[0].model_copy(update={"prompt": "changed"}), dataset.examples[1])})
    with pytest.raises(CopilotOpsError, match="manifest"):
        run_registered_evaluation(store, changed, dataset_id, baseline=EvaluationTarget("base", forbidden),
            candidate=EvaluationTarget("candidate", forbidden), judge=lambda *_: None, **options)


def test_interrupted_run_resumes_and_citation_failure_blocks_pass(run_context):
    store, dataset, _, options = run_context
    dataset = dataset.model_copy(update={"version": "2", "examples": (
        dataset.examples[0].model_copy(update={"source_grounding_refs": ("source-1",)}), dataset.examples[1])})
    manifest = register_evaluation_dataset(store, dataset, produced_at=options["evaluated_at"])
    calls = []
    interrupted = True

    def baseline(prompt, *, request_id):
        calls.append("baseline")
        return "grounded"

    def candidate(prompt, *, request_id):
        nonlocal interrupted
        calls.append("candidate")
        if interrupted:
            interrupted = False
            raise ConnectionError("provider unavailable")
        return "unsupported"

    def judge(example, response):
        return EvaluationJudgment(passed=True, citation_check="passed" if response == "grounded" else "failed")

    targets = dict(baseline=EvaluationTarget("base", baseline), candidate=EvaluationTarget("new", candidate), judge=judge)
    with pytest.raises(ConnectionError):
        run_registered_evaluation(store, dataset, manifest.evidence_id, **targets, **options)
    result = run_registered_evaluation(store, dataset, manifest.evidence_id, **targets, **options)
    assert calls == ["baseline", "candidate", "candidate"]
    payload = json.loads(store.read(result.evidence_id)[1])
    comparison = json.loads(store.read(payload["comparison_id"])[1])
    assert comparison["losses"] == 1
    assert comparison["cases"][0]["candidate_passed"] is False


def test_judgment_requires_boolean_and_grounding_availability(run_context):
    with pytest.raises(ValidationError):
        EvaluationJudgment(passed="false", citation_check="not_applicable")
    store, dataset, dataset_id, options = run_context

    def generate(prompt, *, request_id):
        return "answer"

    with pytest.raises(CopilotOpsError, match="grounding"):
        run_registered_evaluation(store, dataset, dataset_id, baseline=EvaluationTarget("base", generate),
            candidate=EvaluationTarget("new", generate),
            judge=lambda *_: EvaluationJudgment(passed=True, citation_check="passed"), **options)
