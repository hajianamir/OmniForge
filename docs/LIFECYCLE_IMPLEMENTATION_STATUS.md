# Lifecycle implementation status

## Available SDK foundations

`omniforge.mlops.evidence` provides immutable version-1 evidence envelopes and SQLite storage. The signature binds tenant, subjects, evidence type, version, timestamp and artifact digest. Reads verify the artifact and envelope. Transactional idempotency keys reject conflicting retries within a tenant. The store requires a trusted caller to select the tenant and signing key.

`omniforge.mlops.lifecycle_contracts` provides feature contracts, metric thresholds, monitoring contracts and monitoring windows. `record_monitoring_window` persists the measurement and contract together. A sample or duration shortfall produces insufficient evidence. Only a healthy individual window is marked eligible for automatic approval. Registry promotion enforcement and label-arrival tracking are implemented as described below. Callers currently supply the window metrics and register label expectations explicitly; inference ingestion does not yet automate them.

`omniforge.features.contract_validation` checks types, constraints, completeness and freshness. It measures value skew separately from definition mismatches. `record_feature_validation` stores signed checks with input fingerprints so changed values conflict with a reused batch key. It uses the supplied evaluation instant as the evidence timestamp. Callers must preserve that instant on retries.

## Remaining agreed work

- Extend immutable snapshot materialization to incremental per-entity event replay and production publication controls.
- Connect delayed-label arrival tracking and monitoring manifests to inference ingestion. Registry promotion already enforces bound monitoring manifests.
- Extend the existing evidence freshness and subject checks to the full governance lifecycle, with human approvals and deployment registration.
- Add runtime policy overlays and reproducible governance exports.
- Connect the implemented LLM evaluation runner, feedback, tenant-keyed identifiers and paired regression evidence to production adapters, cost aggregation and Studio controls.
- Integrate honest uplift evaluation and policy evidence with Split Lock.
- Integrate synthetic-data utility, disclosure evidence, origin tracking and mechanism-appropriate privacy accounting.
- Add migration fixtures, cleaning golden datasets and API compatibility gates.
- Complete end-to-end Studio integration and whole-suite functional and performance validation.

Most additions are SDK integrations. Monitoring policy configuration also has REST routes, described below. Studio controls remain pending. Version 1 accepts its declared schema and rejects unsupported versions. A migration implementation will be required when a successor schema is introduced.

Basic sequential privacy composition remains valid and conservative. Tighter RDP or zCDP accounting requires a valid bound for each participating mechanism.

## Feature snapshot integration

`FeatureMaterializer` validates a complete feature view against its contracts, records signed intent, and publishes offline and online data through `LocalFeatureStore`. Storage is scoped by tenant and immutable view version. A retry supplies the same input and evaluation instant. Changed content under the same view version is rejected. Signed completion evidence is written after successful materialization. Failed publication can be retried from its intent.

This first integration uses whole snapshots. Incremental event replay, background job scheduling, a reader publication barrier and REST/Studio controls remain pending. Callers obtain the feature store after successful completion. The integration test exercises an online-write interruption, retry, historical and online retrieval, and changed-input rejection. Twelve lifecycle tests, full Ruff and full mypy checks passed.

## Label arrivals and monitoring manifests

`LabelArrivalTracker` persists expected deadlines and actual arrival times per tenant, model and prediction. Repeated identical registrations succeed and conflicting retries fail. Reports account for pending, overdue, arrived and late labels as of an explicit evaluation time and persist signed evidence. Outcome values are held by the existing modeling systems. Callers supply trusted arrival timestamps.

`MonitoringManifest` specifies a monitoring contract and evidence freshness limit. `evaluate_monitoring_gate` requires every declared metric, verifies signed artifacts and model identity, matches the entire expected contract, and recomputes threshold decisions from measurements. Missing, future, stale, insufficient, warning and unhealthy evidence prevents eligibility. The gate is integrated with registry promotion; deployed inference ingestion remains pending. Fourteen combined lifecycle tests covered the initial addition and the previous feature and evidence paths.

## Registry monitoring integration

Tenant-scoped registries now support `bind_monitoring` for registered non-production versions. The model identifier in the contract is `model_name:version`. The binding persists the manifest, artifact checksum, evidence database location and selected evidence IDs. A bound manifest is immutable and its evidence IDs may be refreshed before promotion. Evidence must use the configured default artifact signer so a reopened registry can verify it.

Stage transitions to production and rollback targets enforce the persisted requirement inside their registry transaction and retain existing fairness checks. Existing versions acquire this requirement when explicitly bound. Direct production registration and unbound versions retain their existing behavior, so platform-wide mandatory monitoring policy remains pending. Eleven lifecycle and integration tests plus fourteen existing registry tests passed, along with Ruff and mypy.

## Model-wide monitoring policy

`ModelRegistry.require_monitoring(model_name)` now persists a requirement for all versions of a model in a tenant-scoped registry. It is idempotent and survives registry reopening. A model covered by this policy must be registered outside production, have its monitoring manifest bound, and satisfy that manifest before promotion or rollback. Failed checks preserve the existing registry stages. Enabling a policy for an already active model requires its current production version to satisfy a bound manifest. Principal-backed policy and binding changes require `model:promote` permission. The SDK exposes no policy-removal operation yet.

This closes the direct-registration bypass for models explicitly enrolled in monitoring policy. API configuration is implemented below. Organization-level defaults, Studio controls and automatic incident response remain pending. Seventeen registry and monitoring regression tests passed with Ruff and mypy.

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

## Registered evaluation execution

`run_registered_evaluation` verifies the complete supplied dataset against its signed manifest before invoking provider adapters. It executes only the test split. Prompts go to the baseline and candidate providers; the judge receives the response, reference answer or rubric, and grounding references. Provider and judge versions are explicit trusted application configuration. The runner does not independently attest a remote provider's identity or a judge's accuracy.

The runner persists a signed run intent before execution. Each completed case stores tenant-keyed response and case identifiers, the strict Boolean judgment, citation-check status and its run-intent reference. Raw responses and judge inputs are not persisted. Missing grounding must produce `not_applicable`; declared grounding requires a passed or failed citation judgment. A citation failure overrides a passing general judgment. Signed completion evidence links every case checkpoint and the existing exact paired-regression evidence.

Retries reuse verified completed checkpoints. Changed dataset content or run configuration is rejected before provider invocation. Provider request identifiers are tenant-separated and stable across retries. Provider adapters must honor these identifiers to prevent duplicate external charges after a crash between response receipt and checkpoint persistence. Concurrent workers can still issue the same request before either checkpoints it. This is not a claim of exactly-once remote execution. A retry must preserve the evaluation timestamp and adapter versions. Evaluation timestamps cannot precede dataset registration.

The execution tests cover exact test-only prompts, raw-content exclusion, completed-run replay, interruption and recovery, changed-content/configuration rejection, strict judgment types, and grounding availability. Evidence lookup tests cover cross-tenant absence and checkpoint tampering. Production provider adapters, versioned judge calibration, protected dataset storage, provider usage/cost integration, annotation review and Studio controls remain pending.

See [Registered LLM evaluation execution](LLM_EVALUATION_EXECUTION.md) for a runnable local example, the evidence graph, statistical interpretation and adapter/retry responsibilities.

## Validation during this continuation

The pre-change full Python run completed with **2,953 passed, 11 skipped and 1 failed** in 918 seconds. The failure was the repository's prohibition on bare `ValueError` in library modules, reproduced in the recent evaluation-dataset, monitoring-contract and label-expectation validators. These now use Pydantic's typed custom validation errors, preserving structured schema validation. The previously failing audit test and focused regressions passed.

The existing latency benchmark passed all six configured budgets over 25 repeats on the Linux cloud environment. Observed p95 times were 4.46 ms for the 5,000-row fingerprint, 8.01 ms for the 1,000-row PII scan, 6.56 ms for hash pseudonymization, 2.80 ms for the 500-by-5 quality profile, 17.09 ms for the TTL cache workload, and 18.99 ms for the in-process health endpoint. Quality-profile peak tracked allocation was 0.028 MB. These are the benchmark's selected workloads, not a whole-suite throughput or native Windows certification.

The frontend TypeScript/Vite rebuild passed and produced no committed-asset changes. All **47 chart browser regressions** and **23 live Workbench browser regressions** passed using Chromium on Linux. The live checks used an isolated, authenticated service and covered workspace persistence, Studio handoffs, cleaning percentages, preregistered experiments, clustered inference, held-out AUC, mean comparisons and forecast contracts.

An isolated wheel build passed. The installed-wheel SDK verifier checked all 18 domain defaults, configuration overrides and `py.typed`. Seven evaluation-runner/dataset/evidence tests also passed against the installed wheel from outside the checkout. Ruff and mypy passed across 273 source modules. Native Windows installation, ARM64 runtime and unavailable optional-backend checks were not certified by these runs.

The final full Python suite on implementation commit `feb7ae0` completed with **2,958 passed, 11 skipped, no failures**, and 177 warnings in **1,015.39 seconds**. Skips were two Torch checks, one live Redis check, two causal-learn checks, two EconML checks, one staged installer-payload check, one UMAP check and two PaCMAP checks. This run included the new execution tests and the previously failing library-error audit. Browser tests and build verification ran concurrently during part of the Python run, so its elapsed time is not a controlled performance comparison with the baseline.

## Large-data findings added to the remediation queue

The [original real-data Studio benchmark](REAL_DATA_STUDIO_BENCHMARK.md) exercised representative Studio 00–14 workflows on 53,794 distinct diamond records and larger ingestion/graph/forecast workloads from 336,776 flight records. Its numerical checks passed, but it reproduced a quadratic row-removal accounting loop in Studio 01 and a stalled cleaning request. That report remains the historical pre-remediation evidence.

Implementation commit `e34d93a` removes repeated set construction in both deletion accounting and Split Lock frame recombination. Regression tests count actual membership construction work and check deletion evidence, preview, undo, canonical row order, retained extra rows and empty partitions. The same-revision large-data reruns are recorded in [remediation verification](REAL_DATA_REMEDIATION_VERIFICATION.md).

Native AutoML now rejects invalid scheduling budgets, avoids starting an ensemble after expiry, and publishes non-overlapping phase timings plus explicit soft-budget semantics. Leaderboard rows and champion evaluation metadata identify fitted frameworks/estimators and optional classical-package substitutions, including voting-ensemble members. See [the execution evidence contract](AUTOML_EXECUTION_EVIDENCE.md). This does not introduce hard cancellation or extend the native timing contract to every optional backend.

Studio 06 now presents execution identities, fallback reasons, native phase timings and budget overruns, with a JSON observation-report download. Archived results without these fields remain explicitly unavailable. Implementation `87d431c` also removes the extra full-model buffer used by artifact signing while preserving the existing signature format. See [registration memory verification](REGISTRY_MEMORY_VERIFICATION.md) for measurements and compatibility checks.

Implementation `802bd2d` removes fitted-tree copies before native AutoML champion and voting-ensemble refits, using independent configuration-only clones for supported wrappers. A probe on the existing 392 MiB diamond-model artifact reduced duplication's traced allocation from 411,566,896 bytes to 6,116 bytes, with matching refit predictions on 1,000 observed rows. Fitted candidates remain available to downstream consumers; this does not introduce a retention policy or solve deserialization memory.

The same revision passed the full Python suite (**2,991 passed, 11 skipped, 180 warnings**, 688.50 seconds) and **50 browser regressions**. Representative Studio 00–14 diamond workflows and the larger flight ingestion/graph/forecast workflow completed with **33 successful requests, 13 passing harness checks and 14 passing independent calculations**. See [refit memory and suite verification](AUTOML_REFIT_MEMORY_VERIFICATION.md) for per-studio observations, skipped capabilities and concurrency limitations on timing comparisons.

Remaining performance/reporting priorities are consistent execution disclosure across other report/export formats, bounded fitted-candidate retention and deserialization memory, wider and concurrent/sustained workloads, and native Windows/ARM64 verification. Sampling caps remain explicit workload constraints. These changes do not close the lifecycle integrations listed above or certify every Studio route and optional backend.
