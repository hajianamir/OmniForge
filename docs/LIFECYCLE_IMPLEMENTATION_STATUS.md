# Lifecycle implementation status

## Available SDK foundations

`omniforge.mlops.evidence` provides immutable version-1 evidence envelopes and SQLite storage. The signature binds tenant, subjects, evidence type, version, timestamp and artifact digest. Reads verify the artifact and envelope. Transactional idempotency keys reject conflicting retries within a tenant. The store requires a trusted caller to select the tenant and signing key.

`omniforge.mlops.lifecycle_contracts` provides feature contracts, metric thresholds, monitoring contracts and monitoring windows. `record_monitoring_window` persists the measurement and contract together. A sample or duration shortfall produces insufficient evidence. Only a healthy individual window is marked eligible for automatic approval. Registry promotion enforcement remains pending. Callers currently supply the window metrics and the label delay is declared but has no arrival tracker yet.

`omniforge.features.contract_validation` checks types, constraints, completeness and freshness. It measures value skew separately from definition mismatches. `record_feature_validation` stores signed checks with input fingerprints so changed values conflict with a reused batch key. It uses the supplied evaluation instant as the evidence timestamp. Callers must preserve that instant on retries.

## Remaining agreed work

- Extend immutable snapshot materialization to incremental per-entity event replay and production publication controls.
- Connect delayed-label arrival tracking and monitoring manifests to inference ingestion and registry promotion.
- Enforce evidence freshness, subject identity and approvals in registry transitions.
- Add runtime policy overlays and reproducible governance exports.
- Integrate LLM evaluation, feedback, tenant-keyed identifiers and paired regression gates.
- Integrate honest uplift evaluation and policy evidence with Split Lock.
- Integrate synthetic-data utility, disclosure evidence, origin tracking and mechanism-appropriate privacy accounting.
- Add migration fixtures, cleaning golden datasets and API compatibility gates.
- Complete end-to-end Studio integration and whole-suite functional and performance validation.

These additions are SDK foundations. They have no new REST routes or Studio controls yet. Version 1 accepts its declared schema and rejects unsupported versions. A migration implementation will be required when a successor schema is introduced.

Basic sequential privacy composition remains valid and conservative. Tighter RDP or zCDP accounting requires a valid bound for each participating mechanism.

## Feature snapshot integration

`FeatureMaterializer` validates a complete feature view against its contracts, records signed intent, and publishes offline and online data through `LocalFeatureStore`. Storage is scoped by tenant and immutable view version. A retry supplies the same input and evaluation instant. Changed content under the same view version is rejected. Signed completion evidence is written after successful materialization. Failed publication can be retried from its intent.

This first integration uses whole snapshots. Incremental event replay, background job scheduling, a reader publication barrier and REST/Studio controls remain pending. Callers obtain the feature store after successful completion. The integration test exercises an online-write interruption, retry, historical and online retrieval, and changed-input rejection. Twelve lifecycle tests, full Ruff and full mypy checks passed.

## Label arrivals and monitoring manifests

`LabelArrivalTracker` persists expected deadlines and actual arrival times per tenant, model and prediction. Repeated identical registrations succeed and conflicting retries fail. Reports account for pending, overdue, arrived and late labels as of an explicit evaluation time and persist signed evidence. Outcome values are held by the existing modeling systems. Callers supply trusted arrival timestamps.

`MonitoringManifest` specifies a monitoring contract and evidence freshness limit. `evaluate_monitoring_gate` requires every declared metric, verifies signed artifacts and model identity, matches the entire expected contract, and recomputes threshold decisions from measurements. Missing, future, stale, insufficient, warning and unhealthy evidence prevents eligibility. This SDK gate still requires integration with registry promotion and deployed inference ingestion. Fourteen combined lifecycle tests cover these additions and the previous feature and evidence paths.

## Registry monitoring integration

Tenant-scoped registries now support `bind_monitoring` for registered non-production versions. The model identifier in the contract is `model_name:version`. The binding persists the manifest, artifact checksum, evidence database location and selected evidence IDs. A bound manifest is immutable and its evidence IDs may be refreshed before promotion. Evidence must use the configured default artifact signer so a reopened registry can verify it.

Stage transitions to production and rollback targets enforce the persisted requirement inside their registry transaction and retain existing fairness checks. Existing versions acquire this requirement when explicitly bound. Direct production registration and unbound versions retain their existing behavior, so platform-wide mandatory monitoring policy remains pending. Eleven lifecycle and integration tests plus fourteen existing registry tests passed, along with Ruff and mypy.

## Model-wide monitoring policy

`ModelRegistry.require_monitoring(model_name)` now persists a requirement for all versions of a model in a tenant-scoped registry. It is idempotent and survives registry reopening. A model covered by this policy must be registered outside production, have its monitoring manifest bound, and satisfy that manifest before promotion or rollback. Failed checks preserve the existing registry stages. Enabling a policy for an already active model requires its current production version to satisfy a bound manifest. Principal-backed policy and binding changes require `model:promote` permission. The SDK exposes no policy-removal operation yet.

This closes the direct-registration bypass for models explicitly enrolled in monitoring policy. Organization-level defaults, UI/API configuration and automatic incident response remain pending. Seventeen registry and monitoring regression tests passed with Ruff and mypy.

## Registry REST configuration

The API now exposes `POST /api/v1/registry/{model_name}/monitoring/require` and `POST /api/v1/registry/{model_name}/v{version}/monitoring`. Both require `model:promote`. Binding accepts a manifest and evidence IDs. The evidence database is fixed to `lifecycle_evidence.db` beside the tenant's registry. Trusted evidence producers must publish their signed records there before binding through REST. Client-supplied filesystem paths are excluded from the request schema. The shared default-tenant registry is explicitly bound to that tenant.

The REST additions expose configuration only. Automated evidence ingestion and Studio controls remain pending. API authorization and tenant-isolation tests and existing registry regressions passed, alongside Ruff and mypy.

## Copilot paired evaluation evidence

`record_paired_evaluation` consumes the existing Copilot `EvalReport` objects and aligns results by unique case identifier. It records exact one-sided McNemar evidence for binary pass-rate regression, with explicit dataset/model versions, minimum cohort size and signed persistence. Missing or duplicate case identities are rejected. The method assumes independent evaluation cases and a predeclared comparison. Multiple comparisons and clustered cases need additional statistical policies. Failure to detect regression does not establish equivalence or noninferiority.

`content_identifier` provides tenant- and purpose-separated HMAC identifiers for prompts, responses, raters and evaluation cases. Evaluation evidence retains these identifiers and binary outcomes while excluding raw identifiers and diagnostic text. The production evaluator must still bind a trusted dataset manifest and collect provider usage. Dataset curation, human feedback, toxicity evaluation and cost dashboards remain pending.

The new regression/evidence tests passed three checks, including the exact 1/1,024 discordance probability and tenant separation. All 87 existing Copilot operations tests passed. Ruff and mypy passed across 271 source files.

## Evaluation datasets and feedback

`EvaluationDataset` and `EvaluationExample` define versioned cases, prompts, reference answers or rubrics, grounding references and train/validation/test splits. Registration persists a signed manifest containing tenant-keyed content identifiers. Source prompts and references remain in the caller's protected dataset store. Exact repeated prompts and duplicate case IDs are rejected. Semantic duplicate detection remains pending.

`evaluate_registered_dataset` requires reports to contain exactly the registered test-case identities and links regression evidence to the manifest's evidence ID. The caller remains responsible for executing those prompts against the named model versions. Grounding availability is declared in the manifest, with missing grounding marked not applicable.

Human feedback references an existing evaluation record, uses a tenant-keyed rater identifier and redacts text through the existing PII detector. Pattern-based redaction cannot guarantee removal of all sensitive information. Automated production feedback ingestion, annotation review controls, protected raw dataset storage and a Studio interface remain pending. Ninety-one relevant tests, Ruff and mypy passed.
