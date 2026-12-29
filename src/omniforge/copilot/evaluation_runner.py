"""Execute registered test prompts with signed, restartable judging checkpoints."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol

from pydantic import StrictBool

from omniforge.copilot.copilot_ops import CaseOutcome, CaseResult, CopilotOpsError, EvalReport
from omniforge.copilot.evaluation_dataset import (
    EvaluationDataset,
    EvaluationExample,
    evaluate_registered_dataset,
    evaluation_dataset_manifest,
)
from omniforge.copilot.regression_evidence import content_identifier
from omniforge.mlops.evidence import EvidenceRecord, EvidenceStore
from omniforge.mlops.lifecycle_contracts import ContractModel


class ResponseProvider(Protocol):
    def __call__(self, prompt: str, *, request_id: str) -> str: ...


@dataclass(frozen=True)
class EvaluationTarget:
    version: str
    generate: ResponseProvider


class EvaluationJudgment(ContractModel):
    passed: StrictBool
    citation_check: Literal["passed", "failed", "not_applicable"]


def run_registered_evaluation(
    store: EvidenceStore, dataset: EvaluationDataset, dataset_id: str, *,
    baseline: EvaluationTarget, candidate: EvaluationTarget,
    judge: Callable[[EvaluationExample, str], EvaluationJudgment], judge_version: str,
    minimum_sample_size: int, evaluated_at: datetime, idempotency_key: str,
) -> EvidenceRecord:
    """Run only registered test cases, then persist paired regression evidence.

    Provider and judge adapters are trusted, versioned application configuration.
    Providers receive prompts only; references remain with the judge. Providers
    must honor request_id for external exactly-once charging: a process can fail
    between the provider response and the durable checkpoint. Completed cases
    are reused on retry, and changed run configuration is rejected before calls.
    """
    manifest, artifact = store.read(dataset_id)
    if manifest.type != "llm_eval_dataset" or json.loads(artifact) != evaluation_dataset_manifest(store, dataset):
        raise CopilotOpsError("Execution dataset does not match its registered manifest.")
    if evaluated_at.tzinfo is None or evaluated_at.utcoffset() is None or evaluated_at < manifest.produced_at:
        raise CopilotOpsError("Execution time must be timezone-aware and cannot precede dataset registration.")
    examples = tuple(row for row in dataset.examples if row.split == "test")
    if not examples or not all(value.strip() for value in (baseline.version, candidate.version, judge_version, idempotency_key)):
        raise CopilotOpsError("Execution requires test cases, versioned adapters and an idempotency key.")
    if type(minimum_sample_size) is not int or minimum_sample_size < 1:
        raise CopilotOpsError("Specify a positive integer minimum evaluation size.")
    prefix = "llm-run:" + hashlib.sha256(idempotency_key.encode()).hexdigest()

    def persist(payload: dict[str, Any], kind: str, key: str) -> EvidenceRecord:
        data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        record = EvidenceRecord.create(artifact=data, tenant_id=store.tenant_id, evidence_type=kind,
            version="1", subject_ids=(candidate.version, dataset_id), produced_at=evaluated_at, signer=store.signer)
        return store.put(record, data, idempotency_key=key)

    intent = persist({"schema_version": 1, "run_key_hash": prefix, "dataset_id": dataset_id, "baseline_version": baseline.version,
        "candidate_version": candidate.version, "judge_version": judge_version,
        "minimum_sample_size": minimum_sample_size}, "llm_eval_run_intent", prefix)
    reports: list[EvalReport] = []
    checkpoints: list[str] = []
    for role, target in (("baseline", baseline), ("candidate", candidate)):
        results: list[CaseResult] = []
        for index, example in enumerate(examples):
            key = f"{prefix}:{role}:{index}"
            previous = store.find_by_key(key)
            if previous is None:
                request_id = content_identifier(key, tenant_id=store.tenant_id, purpose="case", signer=store.signer)["hmac_sha256"]
                response = target.generate(example.prompt, request_id=request_id)
                if not isinstance(response, str):
                    raise CopilotOpsError("Evaluation providers must return text.")
                judgment = EvaluationJudgment.model_validate(judge(example, response))
                if bool(example.source_grounding_refs) == (judgment.citation_check == "not_applicable"):
                    raise CopilotOpsError("Citation judgment must respect registered grounding availability.")
                payload = {"schema_version": 1, "intent_id": intent.evidence_id, "role": role,
                    "case": content_identifier(example.case_id, tenant_id=store.tenant_id, purpose="case", signer=store.signer),
                    "response": content_identifier(response, tenant_id=store.tenant_id, purpose="response", signer=store.signer),
                    "judgment": judgment.model_dump(mode="json")}
                checkpoint = persist(payload, "llm_eval_case", key)
            else:
                checkpoint, saved = previous
                payload = json.loads(saved)
                if checkpoint.type != "llm_eval_case" or payload.get("intent_id") != intent.evidence_id:
                    raise CopilotOpsError("Evaluation checkpoint does not match the run intent.")
                judgment = EvaluationJudgment.model_validate(payload["judgment"])
            checkpoints.append(checkpoint.evidence_id)
            outcome = CaseOutcome.CORRECT if judgment.passed else CaseOutcome.ERROR
            if judgment.citation_check == "failed":
                outcome = CaseOutcome.UNGROUNDED
            results.append(CaseResult(example.case_id, outcome, (), judgment.citation_check == "passed", ""))
        reports.append(EvalReport(tuple(results)))
    comparison = evaluate_registered_dataset(store, dataset_id, reports[0], reports[1],
        baseline_version=baseline.version, candidate_version=candidate.version,
        minimum_sample_size=minimum_sample_size, evaluated_at=evaluated_at, idempotency_key=prefix + ":paired")
    return persist({"schema_version": 1, "intent_id": intent.evidence_id,
        "comparison_id": comparison.evidence_id, "case_evidence_ids": checkpoints}, "llm_eval_run", prefix + ":complete")
