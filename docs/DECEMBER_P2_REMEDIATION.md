# December audit P2 remediation record

This change follows P0 ddadc85 and P1 c13379a. The original audit targeted 8dab3d9. The observations in section 5 of that audit were static leads and require individual verification.

## F-21 and operating changes

- The numeric `missforest` option now fits successive random forest regressions in ascending order of missingness, starting with median imputation. It replays fitted rounds on new rows. Configure `random_seed` and `imputation_max_iter` on CleaningConfig. This uses scikit-learn's iterative stopping rule and supports numeric features. It does not implement the original mixed-type MissForest convergence criterion.
- Regenerate exported notebooks. AutoML receives raw predictors and a separate target. Descriptive cleaning and profiling run after evaluation on development rows only. Previously generated notebooks retain their old behavior.
- Regenerate inference bundles in empty directories using a signed, unencrypted artifact with its metadata. The bundle includes SDK source and hash-locked Linux dependencies. Inject the original OMNIFORGE_ARTIFACT_SIGNING_KEY and a distinct OMNIFORGE_INFERENCE_API_KEY at runtime, each at least 32 bytes. Send the latter as X-API-Key over TLS. Terminate TLS at the deployment boundary. Keep both secrets out of build contexts. Verify optional model dependencies before deployment.
- Continuous training requires explicit promotion opt-in through OMNIFORGE_CT_AUTO_PROMOTE or the constructor. Promotion requires improvement. Review existing deployment settings before rollout.
- Browser credentials move to per-tab session storage. Scripts in the same origin still have access. The UI exposes group splits, training budgets, explanation controls and an explicit fairness target.

## Integrity checks

Copilot binds training and Pareto search to the locked dataset fingerprint, split controls and reserved rows. Fairness and explanation require matching holdout evidence. A changed champion clears dependent reports and predictions. Causal requests require explicit adjustment choices. Numeric grounding recognizes scientific notation and no longer certifies empty evidence.

Feature registry updates use a lock and atomic replacement. Quality cache entries are tenant scoped. Sampling uses proportional quotas and chart downsampling accounts for horizontal spacing. SQL query readers cap materialized results. That cap does not bound server computation. Workspace export takes the study lock.

## Evidence and remaining work

- 99 selected Python checks passed across test_december_p2_integrity, test_grounding, test_ct_kill_switch, test_phase6, test_phase2_statistical_and_pipeline_hardening and test_pass4_reporting_cli_docker_spa. The Copilot tests intercept search at fit to inspect the exact partitions. Eleven repository-path checks also passed from /tmp.
- The generated notebook executed against a CSV with missing data, with 96 development and 24 reserved rows. The exported container ran offline as UID 10001 and returned HTTP 401 for absent and incorrect keys and 200 for authenticated prediction. The wheel contained both architecture locks. Native ARM64 service execution remains unverified.
- TypeScript and Vite built successfully. All 47 local Chromium chart tests passed with mocked responses. This does not establish the cause of the historical hosted failure or verify live API integration.
- Ruff and mypy passed. Run the full Python suite, hosted browser workflow, optional backend matrix and Windows installer on the final revision before release.
- Remaining section 5 reviews include MongoDB DNS and TLS handling, SQL dialect coverage, model metadata authentication, audit log scaling, concurrent studio state updates, unused API controls and optional dependency compatibility. Resolve hosted artifact storage availability separately.

## Full regression follow-up

The full Python suite on c9c9357 completed with 2,927 passed, 11 skipped and one failure in 782.90 seconds. The failure concerned drawdown duration after ruin. Return statistics continue to stop at bankruptcy, while elapsed drawdown duration now includes the complete observed horizon. The P1 padding test now checks that duration grows with elapsed time and that all other reported metrics remain unchanged. All 63 tests across test_audit_numerical_evidence, test_december_p1_integrity and test_audit_phase3_followup passed after this correction. Ruff, mypy and whitespace checks passed. The full suite has not been rerun after this localized change.

The skipped checks require torch, causal-learn, econml, umap, pacmap, live Redis configuration or a staged installer payload. These are outstanding verification targets.

Model loading restores descriptive metadata from the signed serialized model. The sidecar supplies the artifact signature and checksum but does not overwrite those restored descriptive fields. Unsigned descriptive sidecar content should not be treated as authoritative by external consumers.

## Audit reader hardening

Audit verification now streams records under the read lock and rejects non-object JSON records without raising an attribute error. On malformed records it returns the number of preceding verified events. Recent-event reads retain only the requested tail in memory. Six new regressions and the existing anchor, browser-header and remediation-loop tests passed, totaling 43 checks. Ruff and mypy passed.

Append-time synchronization still rehashes historical bytes to detect edits to previously verified records. Its cumulative I/O cost remains an open scaling issue. This change does not remove that integrity check or claim to resolve append scalability.

## Interrupted-run recovery verification

The completed full-suite run reported 2,934 passed and 11 skipped. Pending edits were verified separately because the run overlapped development. Audit append synchronization now streams the historical prefix in chunks up to 1 MiB and validates the tail record by record, retaining historical tamper detection. Total cumulative append I/O remains quadratic in log size. Studios 06 and 14 capture study scope under its lock and check freshness while holding the lock through model publication.

The automl extra no longer requests AutoGluon Tabular, whose available 1.6 releases require pandas below 2.4. Core pandas remains at 3.1.1 or newer. The AutoGluon adapter remains in source, but a compatible upstream release is needed before adding it back to this environment. AutoML resolution succeeded for Python 3.12 and 3.13 with pandas 3.1.2. This is dependency resolution evidence, not backend runtime verification.

The all extra still fails resolution because Feast requires pandas below 3. MongoDB DNS/TLS protection, remaining SQL dialect verification, broader Studio concurrency, optional backend execution and native installer checks remain open.

Pending-change verification passed 38 tests covering audit streaming and anchors, AutoML partitions and preprocessing, and Studio 14 exports. Ruff, mypy and whitespace checks passed. The complete suite must still run on the final combined revision.

## MLOps dependency compatibility

Feast's pandas upper bound excludes the core pandas range. The mlops extra now installs MLflow and skl2onnx. The local feature store remains available and the separately imported Feast adapter remains in source. Linux dependency resolution of the all extra succeeded for Python 3.12 and 3.13 with pandas 3.1.2. The rebuilt wheel lists the two expected MLOps requirements. The feature freshness and data layer test modules passed all six tests. Runtime execution of the entire optional dependency set remains unverified.
