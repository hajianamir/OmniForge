# Registered LLM evaluation execution

The SDK runner binds the prompts actually passed to providers to a previously
registered, signed evaluation manifest. It uses the existing evidence store and
paired-regression calculation. This is an execution and provenance interface;
the application supplies its provider adapters and versioned judging logic.

## Local example

This example uses deterministic local providers so it makes no external requests
and incurs no provider charges. The default artifact signer uses OmniForge's
configured signing-key management. Keep that key available when reopening the
evidence store. Application code must derive `tenant_id` from trusted identity,
not an arbitrary request body.

```python
from datetime import UTC, datetime
from pathlib import Path

from omniforge.copilot.evaluation_dataset import (
    EvaluationDataset,
    EvaluationExample,
    register_evaluation_dataset,
)
from omniforge.copilot.evaluation_runner import (
    EvaluationJudgment,
    EvaluationTarget,
    run_registered_evaluation,
)
from omniforge.core.security import ArtifactSigner
from omniforge.mlops.evidence import EvidenceStore

store = EvidenceStore(
    Path("workspace/evaluation/evidence.sqlite"),
    tenant_id="example-tenant",
    signer=ArtifactSigner(),
)
dataset = EvaluationDataset(
    name="arithmetic-smoke",
    version="1",
    examples=(
        EvaluationExample(
            case_id="addition-1",
            prompt="Return only the integer sum of 2 and 3.",
            reference_answer_or_rubric="5",
            split="test",
        ),
    ),
)
registered_at = datetime.now(UTC)
manifest = register_evaluation_dataset(store, dataset, produced_at=registered_at)

def baseline(prompt: str, *, request_id: str) -> str:
    return "5"

def candidate(prompt: str, *, request_id: str) -> str:
    return "5"

def exact_match(example: EvaluationExample, response: str) -> EvaluationJudgment:
    return EvaluationJudgment(
        passed=response.strip() == example.reference_answer_or_rubric,
        citation_check="not_applicable",
    )

evaluated_at = datetime.now(UTC)
run = run_registered_evaluation(
    store,
    dataset,
    manifest.evidence_id,
    baseline=EvaluationTarget("local-baseline:1", baseline),
    candidate=EvaluationTarget("local-candidate:1", candidate),
    judge=exact_match,
    judge_version="exact-match:1",
    minimum_sample_size=100,
    evaluated_at=evaluated_at,
    idempotency_key="arithmetic-smoke-run-1",
)
print(run.evidence_id)
```

The example intentionally has one test case against a minimum of 100. Its linked
comparison therefore reports `insufficient_evidence`. A passing smoke example
does not qualify a model for production.

## Evidence and interpretation

Read the completion artifact with `store.read(run.evidence_id)`. Its JSON contains
`intent_id`, `comparison_id`, and `case_evidence_ids`. Every linked record is
verified when read. The comparison contains the sample size, discordant losses
and gains, exact one-sided McNemar p-value, and the minimum-sample decision.

The runner stores response HMACs, character lengths and structured judgments. It
does not persist prompt text, reference text or response text. Source content must
remain in the application's protected dataset repository if later human review
is required. A content identifier is not a substitute for that protected store.

The provider receives only the prompt and a stable request identifier. The judge
receives the example, including reference/rubric and grounding references, plus
the provider response. The application must choose trustworthy adapters and
declare versions that identify their exact configuration. The runner cannot
prove that an adapter actually called the provider version it names.

Grounding references do not automatically verify citations. A judge must resolve
and assess them through an authorized application path. It must return `passed`
or `failed` when references exist, and `not_applicable` when they do not. A failed
citation judgment prevents the case from passing even if `passed=True` was
returned for the general rubric.

`no_regression_detected` does not establish equivalence or noninferiority. The
statistical comparison assumes independent cases and a predeclared comparison.
Repeated model selection, correlated prompts and multiple comparisons require
additional statistical policies. The runner does not automatically promote a
model based on this result.

## Retries and failures

Persist the dataset registration time, run evaluation time, idempotency key,
dataset identifier and adapter versions with the application's job metadata.
Reuse them on retry. Changed content under an existing dataset version or changed
run configuration under a reused key is rejected. A new experiment needs a new
key and evaluation time.

Provider or judge exceptions abort the run without emitting completion evidence.
Already completed cases remain as signed checkpoints and are reused on retry.
Adapters should sanitize their exceptions before exposing them to clients or
logs. Failed calls and provider timeouts are operational errors, not automatically
converted into a model-quality judgment.

A crash after a provider call and before checkpoint persistence can cause the call
to be repeated. Concurrent workers can also issue the same uncheckpointed request.
Provider adapters must honor `request_id` if duplicate remote charges or effects
must be prevented. The SDK does not claim exactly-once remote execution.

## Integration still required

- Provider authentication, request validation, timeouts, bounded responses and
  provider-specific idempotency support.
- Usage collection and aggregation through the existing cost ledger.
- Protected dataset storage, annotation review and calibrated judging policies.
- Production feedback ingestion, Studio controls and governance promotion policy.

The current implementation adds no REST route that accepts arbitrary provider or
judge code. Callables belong to trusted application configuration.
