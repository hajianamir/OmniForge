"""Versioned evaluation manifests and redacted human feedback evidence."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Literal, Self

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from omniforge.copilot.copilot_ops import CopilotOpsError, EvalReport
from omniforge.copilot.regression_evidence import content_identifier, record_paired_evaluation
from omniforge.core.security import PIIRedactor
from omniforge.mlops.evidence import EvidenceRecord, EvidenceStore
from omniforge.mlops.lifecycle_contracts import ContractModel, Identifier


class EvaluationExample(ContractModel):
    case_id: Identifier
    prompt: Identifier
    reference_answer_or_rubric: Identifier
    source_grounding_refs: tuple[Identifier, ...] = ()
    split: Literal["train", "validation", "test"]


class EvaluationDataset(ContractModel):
    name: Identifier
    version: Identifier
    examples: tuple[EvaluationExample, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_examples(self) -> Self:
        if len({example.case_id for example in self.examples}) != len(self.examples):
            raise PydanticCustomError("duplicate_case", "Evaluation case identifiers must be unique across splits.")
        if len({example.prompt for example in self.examples}) != len(self.examples):
            raise PydanticCustomError("duplicate_prompt", "Repeated prompts require deduplication before assigning evaluation splits.")
        return self


def evaluation_dataset_manifest(store: EvidenceStore, dataset: EvaluationDataset) -> dict[str, Any]:
    """Describe exact curated content without retaining prompts or reference text."""
    def identify(text: str, purpose: str) -> dict[str, Any]:
        return content_identifier(text, tenant_id=store.tenant_id, purpose=purpose, signer=store.signer)

    return {"schema_version": 1, "name": dataset.name, "version": dataset.version, "examples": [
        {"case": identify(example.case_id, "case"), "prompt": identify(example.prompt, "prompt"),
         "reference": identify(example.reference_answer_or_rubric, "response"), "split": example.split,
         "grounding_refs": [identify(ref, "case") for ref in example.source_grounding_refs],
         "citation_check": "available" if example.source_grounding_refs else "not_applicable"}
        for example in dataset.examples]}


def register_evaluation_dataset(store: EvidenceStore, dataset: EvaluationDataset, *, produced_at: datetime) -> EvidenceRecord:
    """Register identifiers for curated content held in the caller's protected dataset store."""
    payload = evaluation_dataset_manifest(store, dataset)
    artifact = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    identity = json.dumps([dataset.name, dataset.version], separators=(",", ":"))
    record = EvidenceRecord.create(artifact=artifact, tenant_id=store.tenant_id, evidence_type="llm_eval_dataset",
        version="1", subject_ids=(identity,), produced_at=produced_at, signer=store.signer)
    return store.put(record, artifact, idempotency_key="eval-dataset:" + identity)


def evaluate_registered_dataset(
    store: EvidenceStore, dataset_id: str, baseline: EvalReport, candidate: EvalReport, *,
    baseline_version: str, candidate_version: str, minimum_sample_size: int,
    evaluated_at: datetime, idempotency_key: str,
) -> EvidenceRecord:
    record, artifact = store.read(dataset_id)
    if record.type != "llm_eval_dataset":
        raise CopilotOpsError("Evaluation requires a registered dataset manifest.")
    expected = {row["case"]["hmac_sha256"] for row in json.loads(artifact)["examples"] if row["split"] == "test"}
    for report in (baseline, candidate):
        actual = {content_identifier(row.case_id, tenant_id=store.tenant_id, purpose="case", signer=store.signer)["hmac_sha256"] for row in report.results}
        if not expected or actual != expected:
            raise CopilotOpsError("Evaluation results must cover exactly the registered test split.")
    return record_paired_evaluation(store, baseline, candidate, dataset_version=dataset_id,
        baseline_version=baseline_version, candidate_version=candidate_version, minimum_sample_size=minimum_sample_size,
        evaluated_at=evaluated_at, idempotency_key=idempotency_key)


def record_evaluation_feedback(
    store: EvidenceStore, *, evaluation_id: str, rater_id: str, text: str,
    produced_at: datetime, idempotency_key: str,
) -> EvidenceRecord:
    evaluation = store.get(evaluation_id)
    if evaluation.type != "llm_paired_evaluation" or not rater_id.strip():
        raise CopilotOpsError("Feedback requires an evaluation record and a rater identifier.")
    payload = {"schema_version": 1, "evaluation_id": evaluation_id,
        "rater": content_identifier(rater_id, tenant_id=store.tenant_id, purpose="rater", signer=store.signer),
        "text": PIIRedactor().redact_text(text)}
    artifact = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    record = EvidenceRecord.create(artifact=artifact, tenant_id=store.tenant_id, evidence_type="llm_eval_feedback",
        version="1", subject_ids=(evaluation_id,), produced_at=produced_at, signer=store.signer)
    return store.put(record, artifact, idempotency_key=idempotency_key)
