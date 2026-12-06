# Four-phase delivery record and auditor verification guide

**Purpose.** This document is an evidence map for an independent auditor. It records the four delivery phases in the advanced-features plan, points to implementation and test artifacts, gives reproducible repository-level checks, and separates shipped SDK capability from deployment sign-off or claims that are not made. It is not a claim that every item in the historical research audit was implemented.

**Audited source snapshot:** merge commit `83cc8c7b5f1dbc52a20bc516b07bc44d5084b3d6` (PR #42, merged 2026-12-06), based on Phase 4 candidate `9d83448`. The reviewable plan and detailed contracts are [ADVANCED_FEATURES_IMPLEMENTATION_PLAN.md](ADVANCED_FEATURES_IMPLEMENTATION_PLAN.md), [PHASE1_EXPERIMENT_INFERENCE.md](PHASE1_EXPERIMENT_INFERENCE.md), [PHASE2_CAUSAL_TEMPORAL_LEARNING.md](PHASE2_CAUSAL_TEMPORAL_LEARNING.md), and [PHASE3_PRIVACY_RELEASES.md](PHASE3_PRIVACY_RELEASES.md). Phase 4's detailed delivery record is in the Phase 4 section of the implementation plan and the `[Unreleased]` entry in `CHANGELOG.md`.

## Auditor's short conclusion

The four phases delivered a substantial set of statistical/experimental, causal/temporal, governance/operations, and copilot/collaboration SDK slices. Each has source-level implementation and focused tests in this repository. Recorded local verification on the Phase 4 candidate was **2,816 passed** with **10 skipped**, with Ruff and mypy clean on 262 source files; PR #42 had 13/13 hosted checks successful before merge. An independent review has since reported a detached merge-checkout run at the same tree on CPython 3.12.14 with Redis 7.4.12; its detailed results are recorded in the supplemental section below. The current working tree also contains remediation edits that are not part of the pinned merge tree. Treat baseline evidence and working-tree verification as separate sets.

The original phase tables are an implementation roadmap, not a promise to ship every broader research-audit proposal, Workbench feature, backend, or operational control. Outstanding items and explicit non-claims are listed below and in the linked phase contracts.

## Phase 1 — Statistical evidence and experimentation

### Delivered

- Statistical inference primitives: effect-size and equivalence testing, bootstrap confidence intervals, cluster-robust inference and wild-cluster bootstrap, held-out paired model comparisons, and AUC evidence paths.
- Sequential and Bayesian experimentation primitives: confidence sequences, SPRT, Bayesian A/B summaries, sticky assignment/SRM controls, and pre-treatment CUPED support.
- Workbench/Studio 04 integration for selected experimental and held-out comparison workflows, with evidence provenance and fail-closed design checks described in the Phase 1 contract.
- Property-based tests and a pinned mutation-testing panel for selected statistical and provenance behavior.

### Source and tests to inspect

- Core SDK: `src/omniforge/evaluation/` and `src/omniforge/experiments/`.
- Focused suites: `tests/unit/test_mean_inference.py`, `test_experiment_inference.py`, `test_resampling_inference.py`, `test_experiment_ledger_recovery.py`, `test_phase1_experiment_receipts.py`, `test_phase1_heldout_provenance.py`, and adjacent evaluation tests.
- Contract and limitations: [PHASE1_EXPERIMENT_INFERENCE.md](PHASE1_EXPERIMENT_INFERENCE.md), especially the held-out ROC-AUC, monitoring/Bayesian A/B, ledger/CUPED, and verification sections.
- Hosted evidence recorded in the plan: PR #41 passed 12 hosted checks at Phase 1 revision `43f9970`; the mutation workflow reports 121 required kills and two reviewed equivalents. The uploaded ZIP was not downloaded for independent artifact inspection.

### Boundaries / open sign-off

- The mutation panel is a selected, pinned gate, **not** an exhaustive whole-program mutation score. Reviewed equivalents, survivors, and timeouts should be considered as such, not silently treated as kills.
- Operational rollout remains open: validate the target SQLite storage, backup/encryption/retention, protected digest inventory, assignment-key custody, access policies, and perform a target-environment restore/cutover/rollback rehearsal.
- The described inference methods have stated design assumptions. For example, paired swaps require exchangeability under swaps; DeLong is asymptotic; generic bootstrap support does not automatically generalize to clustered or serial samples. See the contract for method-specific limitations.

## Phase 2 — Causal, temporal, and learning engines

### Delivered

- Causal discovery and effect estimation slices, including graph-learning entry points, honest forest / generalized random forest support, cross-fitted orthogonal learners, mediation and sensitivity utilities, and synthetic panel estimators.
- Time-series and representation-learning slices, including changepoint methods, train-only manifold/supervised projections, volatility/cointegration/tail methods, and resource-aware multi-fidelity scheduling.
- Incremental estimation and active-labeling support, with frozen split/resource and leakage-sensitive contracts.

### Source and tests to inspect

- Core implementations: `src/omniforge/causal/`, `src/omniforge/features/embeddings.py`, and the relevant temporal/forecasting/AutoML modules under `src/omniforge/` (locate the exported entry points through `src/omniforge/__init__.py` and the package exports).
- Focused suites include `tests/unit/test_causal_discovery.py`, `test_honest_causal_forest.py`, `test_causal_mediation.py`, `test_temporal_split_gap.py`, and related causal, forecasting, and scheduling tests.
- Contract, assumptions, and reproduction commands: [PHASE2_CAUSAL_TEMPORAL_LEARNING.md](PHASE2_CAUSAL_TEMPORAL_LEARNING.md). It documents per-method inputs, numerical references, optional-backend status, and explicit caveats.
- Phase evidence in that contract: the installed Python 3.12.12 wheel passed 110 focused tests; Ruff and mypy passed. A full suite on an earlier Phase 2 candidate reported 1,846 passed and 3 skipped. Later project checkpoints recorded full-suite runs as phases accumulated; do not interpret the earlier Phase 2 run as a current merge-commit result.

### Boundaries / open sign-off

- Optional algorithm backends are independently gated and may be absent in a given environment. A module/API existing does not prove every backend was installed, benchmarked, or exercised on the auditor's platform.
- Causal discovery does not make observational data causal by itself; graph assumptions, identification, overlap, split integrity, and estimator-specific limitations remain material.
- The phase contract and test fixtures—not feature names in the plan—define what is supported. Verify each named backend separately if the audit scope requires backend certification.

## Phase 3 — Governed data and operational decisions

### Delivered

- **Semantic metrics, contracts, engines, and lineage (B5/B10/B21/B22):** versioned metric definitions, restricted predicate parsing/re-emission, pandas/DuckDB/Polars parity checks, lineage DAG invalidation, and schema compatibility rules.
- **Off-policy bandits and decision logs (B12/B13):** IPS/SNIPS/DM/DR with overlap disclosures and assumptions; hash-chained decision records, replay checks, and explicitly estimated what-if comparisons.
- **Predict-then-optimize and SDDP (B14):** point and box-robust decisions plus a lower-bound / sampled-upper-bound reporting contract; an extensive-form solver serves as a small-instance oracle.
- **Privacy and risk controls (B15/B16):** DP mechanisms with a fail-closed sequential budget ledger, k-anonymity as a distinct generalization/suppression method, and model-risk workflow controls.
- **Provenance, replay, and fairness drift (B18/B19/B20):** C2PA-shaped HMAC/SHA-256 manifests, pinned execution-envelope replay, and delayed-label/small-group-aware fairness drift monitoring.

### Source and tests to inspect

- Implementations: `src/omniforge/semantics/`, `src/omniforge/privacy/`, `src/omniforge/optimization/predict_then_optimize.py`, `src/omniforge/mlops/bandits.py`, `decision_log.py`, and `model_risk.py`, `src/omniforge/reporting/provenance.py`, and `src/omniforge/evaluation/fairness_drift.py`.
- Focused suites: `test_semantic_metrics.py`, `test_semantic_lineage.py`, `test_semantic_contracts.py`, `test_semantic_replay.py`, `test_privacy_release.py`, `test_predict_then_optimize.py`, `test_bandits.py`, `test_decision_log.py`, `test_model_risk.py`, `test_reporting_provenance.py`, and `test_fairness_drift.py`.
- Contracts and per-slice verification history: [ADVANCED_FEATURES_IMPLEMENTATION_PLAN.md](ADVANCED_FEATURES_IMPLEMENTATION_PLAN.md), Phase 3 progress section; privacy-specific contract: [PHASE3_PRIVACY_RELEASES.md](PHASE3_PRIVACY_RELEASES.md).
- Recorded checkpoint results include the B15 run at 1,923 passed / 10 skipped, the semantic-engine CI-lane run at 2,189 passed / 24 skipped, and the cumulative pre-Phase-4 baseline at 2,345 passed / 10 skipped. These are historical checkpoints on different revisions/environments, not interchangeable totals.

### Boundaries / open sign-off

- DP budget accounting is a local SDK ledger, not durable or distributed accounting; advanced composition is not implemented. Sensitivity bounds, deployment configuration, side channels, and Workbench routes need separate review.
- Semantic lineage has no durable store or full Workbench-route coverage; automatic contract migration/backfills are not included.
- Decision and model-risk hash chains detect modifications within the represented chain but do not independently prevent wholesale file replacement without external anchoring. Principal names are not authentication.
- The provenance module is explicitly **C2PA-shaped, not C2PA-conforming**: no COSE_Sign1, X.509 trust list, timestamp authority, public-verification guarantee, or revocation. HMAC does not establish public authorship.
- Replay guarantees are bounded to the recorded execution envelope; they do not promise cross-machine, BLAS/thread-count, or arbitrary GPU bit-exactness.
- SDDP is limited to the implemented linear RHS-recourse/stage-independence model and does not claim a multistage optimality certificate. See the implementation plan for the remaining method-specific limitations.

## Phase 4 — Governed copilot, execution, and collaboration

### Delivered

- **B1–B4 copilot:** bounded multi-step loop; tenant/sensitivity-filtered retrieval with no-evidence behavior; cost, guardrail, routing, and evaluation controls; and number-by-number narrative grounding.
- **B23 execution:** idempotent plan/partition execution, canonical output digests, local/distributed parity checks, and lazy optional Ray/Dask adapters.
- **B24 notebooks/collaboration:** read-only SQL-cell validation, a named denylist of filesystem/network table functions, and an RGA-tree collaborative document with merge convergence and site revocation.
- **B25 narratives/export:** deterministic branching narrative resolution plus semantic-table exports to LookML and Tableau CSV, with destination losses reported.
- **Critical integration seam:** `OmniForgeCopilotAgent.chat(allowed_tools=...)` and `run_governed()` enforce the tool allow-list through `_ScopedToolRegistry.invoke`, rather than relying only on planner policy. Permission-granting prose is checked before a planner sees it.

### Source and tests to inspect

- Implementations: `src/omniforge/copilot/{agent.py,agent_loop.py,retrieval.py,copilot_ops.py,grounding.py}`, `src/omniforge/pipelines/{execution.py,notebook.py}`, and `src/omniforge/reporting/narrative_export.py`.
- Focused suites: `tests/unit/test_agent_loop.py` (48), `test_retrieval.py` (65), `test_copilot_ops.py` (87), `test_grounding.py` (49), `test_execution.py` (65), `test_notebook.py` (84), `test_narrative_export.py` (53), and `test_copilot_governance_seam.py` (20). These add to **471 tests** across the seven slices and the integration seam.
- Detailed behavior and limits: Phase 4 delivery notes in [ADVANCED_FEATURES_IMPLEMENTATION_PLAN.md](ADVANCED_FEATURES_IMPLEMENTATION_PLAN.md) and the Phase 4 entry in `CHANGELOG.md`.
- On candidate `9d83448`: cumulative suite 2,816 passed; 10 skipped; Ruff and mypy clean on 262 source files; wheel build succeeded; hosted PR checks were 13/13 successful before merge.

### Boundaries / open sign-off

- The PR/CHANGELOG/plan line saying “451 new unit tests” is stale/inaccurate: the seven focused suites total 451 and the integration seam adds 20, for **471**. The cumulative test result is 2,816 passed / 10 skipped. Fixing the documentation discrepancy is not evidence that tests were re-run.
- `notebook.StaleRevisionError` (`OmniForge-CRDT-003`) is declared but has no reachable raise site or corresponding test in the recorded review. Treat this as an unresolved contract defect for audit; either implement and test the stale-revision behavior or remove the unused error contract.
- **PR #42 baseline:** DuckDB ran in-process with external access enabled; the denylist was not an OS-level sandbox. This was a real gap found by the independent review.
- **Current working-tree remediation:** each notebook connection now explicitly disables external access, auto-extension loading/installation, and unsigned extensions, and verifies effective settings on startup. It also fixes the connection to one thread and a 256 MiB DuckDB memory limit. Two regression tests check the effective setting and exercise a direct DuckDB file-read attempt bypassing the SQL validator. This is defense in depth, not process/container isolation or a hard CPU deadline; callers executing hostile SQL still need an appropriately isolated service boundary. The denylist must remain current with supported DuckDB versions.
- Retrieval search results disclose tenant/sensitivity exclusion counts. Treat those diagnostics as private service metadata: derive tenant and clearance from the authenticated principal at a service boundary, and avoid exposing aggregate inventory counts to unauthorized tenants. The SDK currently trusts the caller-supplied scope.
- With no explicit `allowed_tools`, the copilot exposes all registered tools. Prompt prose screening is a heuristic, not authorization; callers must provide scope for restricted workflows.
- Ray/Dask are optional integrations; this SDK slice does not provide cluster lifecycle management. Notebook persistence, binary Tableau Hyper generation, and per-user CRDT permissions are not included.

## Reproduction and whole-program verification

Run from the repository root with the project's supported Python version, installed development dependencies, and a Redis service for the tests that use it. The historical evidence used CPython 3.12.12 and Redis; the exact current environment should be recorded by the auditor.

```bash
# Focused phase-4 additions
python -m pytest -q \
  tests/unit/test_agent_loop.py \
  tests/unit/test_retrieval.py \
  tests/unit/test_copilot_ops.py \
  tests/unit/test_grounding.py \
  tests/unit/test_execution.py \
  tests/unit/test_notebook.py \
  tests/unit/test_narrative_export.py \
  tests/unit/test_copilot_governance_seam.py --no-header

# Whole-program quality gates
ruff check src tests
mypy src/omniforge
OMNIFORGE_TEST_REDIS_URL=redis://127.0.0.1:6379/0 python -m pytest -q tests --no-header

# Packaging and lockfile integrity (uv must be on PATH)
uv build --wheel
python scripts/build_locks.py --check
```

For a merge-commit assurance result, run the whole-program gates against this document's audited snapshot and record the exact `git rev-parse HEAD`, interpreter/dependency versions, Redis version, pass/skip/fail counts, wheel filename/hash, and command exit statuses. The existing report does **not** claim those commands were re-run after merge on `83cc8c7`.

## Auditor checklist

- [ ] Confirm `HEAD` is `83cc8c7b5f1dbc52a20bc516b07bc44d5084b3d6` (or identify and record the audited descendant).
- [ ] Trace each phase summary above to implementation, public exports, and tests; distinguish tests for an SDK contract from tests for deployment or optional backends.
- [ ] Re-run focused suites, then lint, type checking, complete test suite, lock check, and wheel build. Save raw command output and environment versions.
- [ ] Independently inspect security boundaries: tenant/sensitivity filter order, tool invocation gate, SQL function denylist, permission-prose refusal, hash-chain semantics, and failure/ambiguity paths.
- [ ] Resolve or explicitly accept the stale `StaleRevisionError` contract issue; check all declared error types for a reachable raise path and a test.
- [ ] Correct the “451” count in release documentation if desired, preserving the auditable distinction between 451 Phase 4 slice tests and 20 integration tests.
- [ ] Treat all “open sign-off” items above as out of scope until target-environment evidence exists; do not infer completion from unit/hosted CI results.

## Supplemental independent review of PR #42

The user-provided independent review states that merge commit `83cc8c7b5f1dbc52a20bc516b07bc44d5084b3d6` and candidate `9d83448` resolve to the same tree, `4edcfad3fc4ff417a7029e744d20a77838383381`. Its execution environment was detached Linux, CPython 3.12.14, Redis 7.4.12. The reported merge-commit full source suite exited 0: **2,816 passed, 10 skipped, 179 warnings**. Focused Phase 1–3 verification reported 696 passed / 4 optional skips; Phase 4 reported 471 passed. Those focused counts overlap the full suite. The optional-backend run exercised seven tests otherwise skipped in the baseline, and the two CPU Torch skips passed; the remaining local skip required a staged Windows installer payload, which the same-revision Windows workflow reportedly staged and exercised.

The independent review also reports Ruff, 11-file lock check, wheel build, and CI-lock-environment mypy exited 0; GitHub merge-commit CI completed successfully. A separate connectors-enabled mypy run failed on `src/omniforge/data/ingestion.py`'s unannotated MongoClient local, traced to pre-advanced-feature commit `433942f`. The current working tree now annotates that local as `Any` to satisfy the optional-import boundary. This annotation has **not yet** been checked in a connectors-enabled mypy environment. The independent reviewer supplied names for `environment.txt`, `status.txt`, focused/full logs, type-check logs, lock/wheel logs, exports, hosted checks, and DuckDB settings, but those files are not present in this repository tree; record the report as supplied evidence, not as locally re-opened raw logs.

### Findings and response status

1. **Notebook external I/O (fixed in the current working tree; needs supported-Python full verification).** The pinned PR #42 tree enabled DuckDB external access despite using an in-memory connection. The current patch disables external access and extension autoload/install/unsigned extensions in connection config, checks the effective security settings (plus one thread) before accepting queries, and constrains DuckDB to 256 MiB. A direct DuckDB 2.0.0 probe confirmed `enable_external_access` is false and a raw `read_csv_auto('/etc/passwd')` attempt fails with `PermissionException`. The current notebook suite passed in the focused CPython 3.12.16 run recorded in `WHOLE_PROGRAM_INTEGRITY_AUDIT.md` (included within the 292-test notebook/retrieval/execution/Copilot group); this supersedes the earlier 86-test Python 3.11-only preliminary check for that slice. The local CPython build uses temporary external libraries and a SQLite compatibility shim, so it is not a project-managed release image. The connection remains in-process; these controls do not supply OS isolation or a CPU deadline. Run the full notebook suite in the supported CI/runtime image and across each supported DuckDB version before considering this closed.
2. **Retrieval scope and diagnostics (documented boundary).** Filtering is before tokenization/scoring, but exclusion counts are returned. A service must derive tenant/clearance from authenticated identity and decide whether those counts may be disclosed. The SDK does not authenticate that principal.
3. **Copilot permissions (documented boundary).** Explicit scopes are filtered and rechecked at invoke time; when `allowed_tools` is omitted, all registered tools are available. Text permission screening is heuristic, not an authorization mechanism.
4. **Exception inventory (open).** The reviewer found 92 exception declarations by inheritance and four with no direct named raise. `StaleRevisionError` is declaration-only; it remains open until a supported stale-parent precondition and regression test exist, or the declaration is removed. `TaskFailedError` is described as raised on retry exhaustion, but task execution returns a failed result. `TenantViolationError` is not raised for cross-tenant search because search filters other tenants. `SensitivityError`'s direct rank guard is unreachable for the supported `Sensitivity` enum. `ReplayError` is a base whose subclasses are raised. Align these contracts deliberately; a syntax inventory or same-name test reference alone does not prove a reachable behavior. Eight exception classes lacked a same-name test reference in the review's inventory; indirect coverage is possible and needs manual confirmation.
5. **Optional connector typing (open verification).** `ingestion.py` now explicitly annotates the MongoClient local as `Any`; run mypy with the optional connector installed and confirm the reported finding is resolved without suppressing unrelated errors.
6. **Test accounting.** The 451 count is seven Phase 4 slice suites; the integration seam contributes 20, so the Phase 4 total is 471. The current working tree adds two notebook hardening tests, taking that focused notebook suite from 84 to 86; this is a local, unmerged change and does not alter the pinned PR #42 count.

The findings distinguish two different deliverables: the earlier four-phase computational feature program and this independent verification/remediation pass. Merge-commit evidence describes the former; code changes and targeted test outcomes in this supplemental section describe the latter working tree.

### Three-dataset Studios 00/04/12 audit slice (current worktree)

Added `tests/e2e/test_three_dataset_studio_integrity_matrix.py`. Its parameterized cases each upload a different 60-row dataset and assert independently checked values and design-specific provenance:

- Binary balanced measurements: explicit stratified holdout, disjoint/full positional coverage, and close outcome-rate parity.
- Grouped site observations: no group overlap and complete partition coverage; a missing measurement is excluded from numerical statistics, with the mean/SD oracle based on nonmissing input values.
- Chronological measurements: an ordered temporal holdout with a two-observation embargo; omitted positions and chronological boundary are checked exactly.

Each case also verifies no-data EDA and rejected split behavior, target/exclusion scope, Studio 04 route counts and distribution mean/population standard deviation against Python `statistics`, Studio 12 report preview versus JSON export parity, XLSX appendix values against the sample-standard-deviation oracle, and non-leakage of excluded-column data in both JSON and XLSX report sample rows. The same client-visible session ID is then presented under a different authenticated tenant; that tenant must have no dataset, receives the unavailable EDA response, and cannot export the owner’s report. Added `tests/e2e/test_dataset_replacement_invalidates_cross_studio_evidence.py` to cover replacing dataset A with dataset B in the same authenticated session after Studio 04 and Studio 12 have cached results: old reports/caches must be invalidated, new EDA and report statistics must match dataset B, and JSON/XLSX exports must not contain either dataset's excluded payload values. This is focused API integration coverage across these data designs and workflows, not browser/UI automation: it checks API schema/preview contracts used by the UI, not rendering, accessibility, or every studio route.

Exact current-worktree checks (CPython 3.12.16; locally built interpreter with temporary external libraries and SQLite compatibility shim):

```bash
LD_LIBRARY_PATH=/tmp/py312deps/lib:/tmp/py312deps/lib64 \
PYTHONPATH=/tmp/py312shim:src \
/tmp/omniforge-cpython312/bin/python -m pytest -q \
  tests/e2e/test_three_dataset_studio_integrity_matrix.py --no-header
# 3 passed, 1 Starlette/httpx deprecation warning

LD_LIBRARY_PATH=/tmp/py312deps/lib:/tmp/py312deps/lib64 \
/tmp/omniforge-cpython312/bin/ruff check \
  tests/e2e/test_three_dataset_studio_integrity_matrix.py
# All checks passed

git diff --check
# exit 0
```

The focused pytest command was rerun after adding the second-tenant case and after pinning the frontend-consumed EDA fields; it passed with the same result. The combined cross-check passed: dataset-replacement invalidation, the three-dataset matrix, `test_retrospective_studio_scopes.py`, `test_studio12_report_scope.py`, `test_studio14_export_integrity.py`, and `test_bola_session_isolation.py` yielded **23 passed, 3 warnings** in 13.53 seconds. The warnings were the Starlette/httpx deprecation and two Pandas XLSX-reader default-engine notices. Exact combined command:

```bash
LD_LIBRARY_PATH=/tmp/py312deps/lib:/tmp/py312deps/lib64 \
PYTHONPATH=/tmp/py312shim:src \
/tmp/omniforge-cpython312/bin/python -m pytest -q \
  tests/e2e/test_dataset_replacement_invalidates_cross_studio_evidence.py \
  tests/e2e/test_three_dataset_studio_integrity_matrix.py \
  tests/e2e/test_retrospective_studio_scopes.py \
  tests/e2e/test_studio12_report_scope.py \
  tests/e2e/test_studio14_export_integrity.py \
  tests/unit/test_bola_session_isolation.py --no-header
```

The three parametrized invocations share one test implementation but each uses a distinct fixture, split design, session ID, tenant identity, and independent expected values. This slice adds evidence only for these paths and fixtures; the 00–14 integrity audit remains in progress and is not certification.
