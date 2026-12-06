# Advanced features: four-phase implementation and verification plan

Baseline: OmniForge `922c1f8` (after PR #40). Scope is the user's A/B/C list, not every proposal in the [historical research audit](RESEARCH_ADVANCED_FEATURES_AUDIT.md). Each phase ships in independently reviewable slices. A source match, demo, or dependency installation does not count as feature verification.

## Review of the starting point

- `eda.statistics` has Cohen's d and rank-based tests, but not the requested Cliff's delta, bias-corrected Hedges' g, or margin-based TOST/non-inferiority decision. `evaluation.paired_comparison` and `eda.diagnostics` have scoped resampling, not a general BCa/cluster interval or an exchangeability-aware comparison of arbitrary held-out ML metrics. DeLong is an asymptotic correlated-AUC method, not a permutation test; expose them separately.
- `causal.inference` already has S/T/X learners, DML, matching and DiD. The clustered DiD path is **partial A20**, not a general cluster-robust regression interface and not a wild-cluster bootstrap. Abadie–Imbens matching variance does not implement synthetic control. Estimation on a supplied design is not causal discovery.
- `automl.optimizer` has Bayesian search and adapters, not explicit, auditable resource schedules with rung promotion. `mlops.drift` has streaming alarms; these are not PELT segmentation or Bayesian run-length posterior inference. Existing PCA/SVD embeddings are not UMAP/PaCMAP or supervised SIR/SAVE. Verify each named forecasting/tail method separately from the existing tournament.
- `copilot.agent`, `copilot.memory`, `copilot.tools`, and `features.embeddings` provide a starting point for orchestration, state, and embeddings; they do not jointly constitute a bounded agent loop or a tenant-scoped, evaluated retrieval system. Schema checks in `data.validation`, the pipeline DAG/cache, signed artifacts, fairness evidence, and predictive-error monitoring likewise do not complete data contracts, cross-studio lineage, C2PA, bit-exact replay, or fairness drift. Review these existing building blocks before extending them.
- Baseline developer dependencies had neither the Hypothesis package nor a `mutmut` gate. Ordinary parameterized tests and statistical hypothesis tests do not satisfy C1/C2.

## Phase 1 — Statistical evidence and experiment foundations

| IDs | Delivery | Independent verification gate |
| --- | --- | --- |
| A6, A19 | **SDK and Studio 04:** Cliff's delta, exact-correction independent Hedges' g, paired/Welch fixed-horizon TOST and non-inferiority. The Workbench uses explicit independent groups or same-row pairs in the active study, with a cohort disclosure and no silent trimming. | Cross-pair count and direct gamma-ratio oracles, SciPy shifted-null tests and confidence intervals, ties/sign/scale properties, fail-closed inputs, decision and null-boundary calibration. |
| A10 | **SDK and Studio 04:** generic SDK bootstrap intervals; Workbench exposes BCa on independent same-row pairs and whole-cluster percentile resampling for the row-weighted mean of matched differences. | SciPy BCa with the same seed, independent sums/counts oracle for interleaved unequal clusters, no silent trimming, explicit resampling units and bounded work. |
| A7 | **SDK and Workbench:** Studio 04 compares binary ROC AUC for the native AutoML champion and the fixed L1 logistic baseline on one recorded test partition. Paired score swaps and DeLong are distinct analyses. The generic SDK supports other fixed score vectors and exchangeability units. | Match holdout row IDs and contents; choose the same positive class for both models; verify exact and seeded swaps and DeLong against independent tie and covariance references. Reject stale or unsupported evidence; never substitute in-sample scores. |
| A20 | **SDK and Studio 04:** one-way CR1 and null-restricted wild-cluster bootstrap-t for a prespecified OLS coefficient. The Workbench adds explicit model and cluster roles, limited resampling work, and cluster size and leverage diagnostics. | Independent CR1 covariance/interval references, explicit restricted and unrestricted refits, unequal clusters and few-cluster null simulations, and unavailable results for degenerate designs. |
| A8, A9, B6 | **SDK and Studio 04:** the SDK includes confidence sequences, SPRT with a declared likelihood, Beta–Binomial experiments, sticky A/B/n assignment, SRM, and pre-treatment-only CUPED. The Workbench adds owner-scoped registration and event recording, counts, SRM and complete-outcome Bayesian A/B snapshots. Studio 04 also exposes one pre-registered arm’s anytime-valid confidence sequence or simple-vs-simple SPRT, using a contiguous assignment-order prefix. The Experiment Lab also freezes a separate historical CUPED fit, requires a server-recorded covariate before assignment, and releases the adjusted analysis only after the registered enrollment and every outcome are complete. | Time-uniform simulation under predeclared monitoring/stopping rules, analytic posterior fixtures, SRM calibration, independent OLS/Welch and A/A CUPED references, and deliberate leakage and premature-release regressions; immutable unit assignment and experiment logs. |
| C1, C2 | **Implemented scoped C1/C2 tooling:** reproducible Hypothesis tests for effect sizes, AUC, sequential inference, resampling, keyed assignment, SRM and CUPED; an isolated, hash-locked `mutmut` gate for relevant pull requests, manual dispatch and a weekly run. The pinned patch panel requires 121 kills, including additional fixed-horizon CUPED, sequential monitoring, Bayesian A/B decisions, experiment receipt aggregation, offline archive recovery, and Workbench holdout and fixed-horizon cohort provenance, and separately checks two reviewed equivalents; the panel inventory also rejects silent deletion or substitution. Exhaustive mutation adjudication remains open. | Regenerate the developer lock and verify imports/package isolation; demonstrate specified non-equivalent sign, tie, df, resampling-order, assignment and provenance mutants are killed. Record survival, timeout and reviewed equivalence separately; verify pinned mutation patches before applying review decisions. |

See [Phase 1 contracts, Workbench deployment notes, and reproduction commands](PHASE1_EXPERIMENT_INFERENCE.md).

### Remaining Phase 1 work

- **Local C1/C2 progress — Workbench and recovery boundaries.** The reviewed panel now covers offline recovery: 13 pinned mutations test digest enforcement, UTC representation, outcome linkage, CUPED clocks and limits, sequential-plan constraints, and the structural-only defaults. Studio 04 AUC now has raw and prepared holdout provenance checks and reviewed Workbench mutants. The fixed-horizon comparison, bootstrap, and cluster-regression routes now check the active study and analyzed inputs before returning results. Experiment summary, SRM, and Bayesian reads now validate assignment/outcome provenance and use one committed view of the counts and registered horizon. The sequential and adjusted CUPED paths now reject malformed receipts within their report scopes; isolated recovery verifies equivalent reports for valid data and fail-closed reads on a damaged copy. Offline archive verification and staged restore now support opt-in primary receipt, CUPED pre-treatment provenance and sequential monitoring registration checks before cutover. They verify stored registration and receipt relationships without reading the assignment key, recomputing reports or authenticating the archive. The local rehearsal is separate from hosted checks and target cutover. Review any new equivalents and timeouts explicitly. The selected gate is not a whole-program mutation score; exhaustive mutation coverage remains outside the current verified panel.
- **Hosted verification — Phase 1 candidate passed.** [PR #41](https://github.com/hajianamir/OmniForge/pull/41) passed all 12 hosted checks at Phase 1 revision `43f9970`. The [final mutation workflow](https://github.com/hajianamir/OmniForge/actions/runs/47619934003) reported 121 required kills and two reviewed equivalents; its check annotation matched the independently reconstructed report digest. GitHub reported that the ZIP was uploaded, but it was not downloaded for inspection. This verification does not cover Phase 2 changes or target-environment cutover.
- **Operational rollout — Local tooling and rehearsal complete; target validation open.** Select and verify the actual SQLite storage, backup retention and encryption, protected digest inventory, assignment-key custody, deployment access policies, and recovery ownership. Run a target-environment restore and isolated Workbench validation, including wrong-key and cross-owner denial, then rehearse cutover and rollback and record recovery time and the latest recoverable point. Multi-replica or distributed ledgers remain separate from this single-owner local rollout.

## Phase 2 — Causal, temporal, and learning engines

| IDs | Delivery | Independent verification gate |
| --- | --- | --- |
| A1–A5 | PC/GES/NOTEARS/DAGMA with algorithm-specific graph assumptions; honest causal forest/GRF; cross-fitted R/DR learners; Synthetic Control and Synthetic DiD; mediation NDE/NIE and E-values. | CPDAG equivalence and acyclicity rather than unjustified edge directions; disjoint split/estimation rows; known heterogeneous effects with overlap failures; donor/pre-trend placebos; known mediation effects and sensitivity assumptions. Benchmark every named backend independently. |
| A11, A16, A17 | PELT and BOCPD; UMAP, PaCMAP, SIR/SAVE; GARCH, VECM, Johansen, and GPD-POT. | Exhaustive short-series segmentation and run-length recursion; train-only embeddings with held-out geometry; chronological forecasting, synthetic cointegration/volatility/tail references, residual and threshold diagnostics. |
| A18, B7, B9 | ASHA/Hyperband/BOHB over comparable fidelity resources; incremental estimators and active labeling/selection. | Rung and promotion oracles, early-stop and timeout handling, unchanged held-out splits; test-then-train ordering; replayable query policies with duplicate-label and leakage checks. |

See [Phase 2 SDK contracts and verification evidence](PHASE2_CAUSAL_TEMPORAL_LEARNING.md) for the supported inputs, installation routes, and reproduction commands.

## Phase 3 — Governed data and operational decisions

| IDs | Delivery | Independent verification gate |
| --- | --- | --- |
| B5, B10, B21, B22 | Versioned semantic metrics and enforceable data contracts; DuckDB/Polars pushdown; cross-studio lineage and incremental memoization. | Cross-engine parity for nulls, joins and time zones; explicit breaking/nonbreaking schema matrix; mutation-driven invalidation, no cross-tenant cache hits, deterministic evidence for source/query/version. |
| B12, B13, B14 | Contextual bandits and off-policy evaluation; replayable decision logs and what-if; predict-then-optimize and SDDP. | Require logged propensities and overlap; simulator regret/variance checks, deterministic decision reconstruction, small SDDP instances versus extensive-form solutions, feasibility and non-anticipativity. |
| B15, B16, B18, B19, B20 | DP and k-anonymity as distinct release mechanisms; SR 11-7 workflow; C2PA manifests; reproducibility/replay; fairness drift monitoring. | Privacy unit, bounded sensitivity and composition ledger; equivalence-class checks; separation of duties and immutable decisions; external C2PA verifier; bit-exact replay only on a pinned supported execution envelope with mismatch detection; delayed-label and small-group fairness alarm tests. |

### Phase 3 progress

- **B15 — privacy releases: SDK slice delivered and locally verified.** `omniforge.privacy`
  adds `epsilon`-DP Laplace and `(epsilon, delta)`-DP analytic Gaussian mechanisms over an
  explicit bounded-replacement privacy unit, a fail-closed sequential `PrivacyBudgetLedger`,
  and `k`-anonymity as a separate, non-DP generalization-and-suppression mechanism. See
  [Phase 3 privacy-release contracts](PHASE3_PRIVACY_RELEASES.md). Verified locally at
  CPython 3.12.12 with a live Redis: full suite **1923 passed, 10 skipped**, ruff and mypy
  clean, and the slice passes from the installed wheel. The slice's own commit passed all 13
  hosted checks (`quality-and-tests` on 3.12 and 3.13, both Redis lanes, optional backends,
  e2e, mutations, locks, installer, Docker, latency, skill staleness). **Still open for
  sign-off:** durable or distributed budget accounting and any advanced-composition
  accountant (neither is implemented), independent review of the sensitivity bounds,
  side-channel resistance, Workbench routes, deployment configuration, and all other
  B15-adjacent Phase 3 IDs. A green slice gate is not a Phase 3 sign-off.

- **B5/B21 + B22 + B10 — semantic metrics, cross-studio lineage, and enforceable
  contracts: SDK slice delivered and locally verified.** New `omniforge.semantics` package:

  * `semantics.metrics` — versioned `MetricVersion` definitions over a closed `AggregateKind`
    set, with the null policy *derived* from the aggregate instead of asserted by the caller.
    `definition_digest` (the text) and `schema_digest` (the column contract) are kept separate
    so a schema change is attributable to the schema, and `cache_key` folds both.
    `SemanticMetricRegistry` is idempotent on identical re-registration and raises
    `MetricVersionConflictError` when a version label would denote two definitions. Evidence
    fields are full SHA-256 digests; the blake2b-128 frame fingerprint is folded in with a
    domain-separated hash rather than truncated.
  * `semantics.engines` — real pandas/DuckDB/Polars execution over a restricted predicate
    grammar that is **parsed and re-emitted, never forwarded**: no parentheses, functions,
    `LIKE`, or subqueries, so a caller cannot smuggle SQL through a filter. Cross-engine
    semantics are fixed and tested (`count` counts rows; `count_non_null`/`count_distinct`
    skip nulls; all-null `sum` is `0.0`; all-null `mean`/`median` are `NaN`; all-null
    `min`/`max` are `None`). `assert_engine_parity` *asserts* agreement on values, group-key
    sets, and NaN-versus-value disagreement, and the guard is itself tested.
  * `semantics.lineage` — content-addressed DAG with cycle rejection and a single
    topological pass for **transitive** invalidation, plus an independent reachability oracle
    over randomly generated DAGs.
  * `semantics.contracts` — extends the existing `omniforge.data.validation.DataContract`
    rather than redefining it, and adds a **compatibility matrix as data**: every
    `SchemaChangeKind` x `ColumnRole` cell is declared, validated for completeness, and
    asserted cell-by-cell in tests. Verdicts are contract-relative, and "compatible" means
    structurally compatible only — it does not promise downstream metric values are
    unchanged.

  Verified locally at CPython 3.12.12 with a live Redis: full suite green, ruff and mypy
  clean; the metric engines were additionally cross-checked against a from-scratch pure-Python
  oracle that shares no code with the implementation. The slice was then re-verified in a
  reproduction of the CI lane (hash-locked deps: DuckDB present, Polars absent, pyarrow
  present) at **2189 passed, 24 skipped, 0 failed**, and all 13 hosted checks pass on
  `27c5f4c`. Two earlier hosted failures were a real regression in these tests, not noise:
  the oracle tests iterated a hard-coded `(pandas, duckdb, polars)` tuple against a lane that
  does not install Polars. They now derive the engine list from the installed environment,
  with a test asserting the probe itself so an absent-or-present backend cannot quietly
  change what was verified.
  **Still open for sign-off:** durable/distributed lineage storage, lineage for Workbench
  routes, automatic contract migration and backfills, budgeted pushdown cost accounting, and
  every other remaining Phase 3 ID (B12/B13/B14/B16/B18/B19/B20). A green slice gate is not a
  Phase 3 sign-off.

- **B14 — predict-then-optimize and SDDP: SDK slice delivered and locally verified.** New
  `omniforge.optimization.predict_then_optimize`. Two claims, kept apart. *Predict-then-optimize*
  solves a linear decision from predicted coefficients and, given per-coefficient half-widths,
  also solves the box-worst-case problem, reporting the **price of robustness** as a
  non-negative number. The box is distribution-free: the robust answer is a guarantee over
  everything inside the box and says nothing about anything outside it. Which side is pessimistic
  follows from the objective sign for an *objective* coefficient, but a right-hand-side
  coefficient's worst side is a modelling statement, so it is an explicit
  `pessimistic_direction` override (defaulting to "more is better", written down rather than
  guessed) -- with the consequence that an override can be optimistic, in which case the price
  of robustness goes *negative* and is reported as such instead of being clamped. *SDDP* runs
  forward/backward passes over a stage-wise independent scenario tree and reports a **valid
  lower bound** from the first-stage cut set together with a *sampled* upper-bound estimate and
  its standard error; the word "optimal" appears nowhere, and `gap` is clamped at zero precisely
  because the sampled mean can sit below the optimum by a sampling error, so it is a point
  estimate and not a proof. Four traps were caught by the oracle rather than by the tests:
  (i) a free `theta` makes the very first forward pass unbounded, so it needs a floor -- and the
  correct floor is the *box relaxation* of the remaining stages, because assuming `theta >= 0`
  silently breaks any problem whose costs are negative (a profit written as a cost);
  (ii) `scipy`'s `ineqlin.marginals` are `d(value)/d(b_ub)` while the link enters as
  `b(x) = b_ub - A_link x`, so the cut slope is `-A_link' pi` and the wrong sign produces an
  over-tight bound;
  (iii) without a link between stages the problem is statistically independent and SDDP's cut
  machinery is pointless, so `a_link` is a full matrix over the whole previous decision (not an
  identity on carried state) and its absence is a modelling statement asserted by a test that
  the extensive form changes;
  (iv) the extensive form and the planner were cross-checked on a capacity-limited problem where
  the recourse genuinely reacts to the noise -- an earlier demo where buying early was strictly
  cheaper in proportion made the recourse degenerate and would have passed while testing nothing.
  `solve_extensive_form` solves the deterministic equivalent as one LP and is the oracle.
  **Not claimed:** linear right-hand-side recourse only, stage-wise independent uncertainty, no
  integers (no SDDiP), no multistage optimality certificate, and no cut sharing that is valid
  when noise is correlated across stages. Verified locally: 75 slice tests, ruff and mypy clean,
  full suite at **2345 passed, 10 skipped**; all 13 hosted checks (both interpreter lanes, Redis
  integration, Docker registry persistence on amd64 and arm64, e2e, installer, lock verification,
  latency budget, optional backends, mutations, skill staleness) succeed on the code commit
  `f0e933b` and again on `f28cd98`; B12 and B13 ride the same commit and the same hosted run.

- **B13 — replayable decision logs: SDK slice delivered and locally verified.** New
  `omniforge.mlops.decision_log`. The log is an append-only hash chain in which each entry
  commits to its predecessor's digest, so an in-place edit, a reordering, **and an interior
  deletion** are each detected at an index with `ChainIntegrityError` -- a plain list of per-row
  hashes would miss the deletion, which is why the chain is linked rather than merely hashed.
  Replay digests the context *before* evaluating the rule, so an input mismatch
  (`ReplayMismatchError` at the input stage) is never reported as a rule mismatch.
  `what_if` compares two *model predictions* under a changed context and always sets
  `is_estimate=True`; it never compares an observed outcome with a predicted one, which would be
  a different and much stronger claim. `ReplayReport` reports chain status and replay counts as
  **separate** facts and `all_matched` requires both, with a test that breaks the chain while
  every rule still replays. `rebuild_policy` accepts either a `Policy` or a mapping, which was a
  real bug the tests caught. **Not claimed:** the chain detects edits within a log file, not
  wholesale replacement of the file (that needs append-only storage plus external anchoring),
  and replay is only as faithful as the recorded context digest. Verified locally: 27 slice
  tests, ruff and mypy clean.

- **B12 — off-policy bandit evaluation: SDK slice delivered and locally verified.** New
  `omniforge.mlops.bandits`. *Positivity* is enforced rather than assumed: rows with zero
  propensity are rejected (`PropensityError`) instead of being silently dropped, because
  dropping them changes the estimand. *Overlap* is reported, not hidden: the Kish effective
  sample size and the largest importance weight are returned with warnings below ESS 10 and
  above weight 50, and `OverlapInsufficientError` is raised under `min_effective_sample_size`.
  IPS, SNIPS, DM, and DR are each returned together with the `ASSUMPTIONS` that justify them.
  The asserted non-claims are the substance of the slice: a DM estimate built on a constant
  reward model **cannot** recover the truth, SNIPS is biased at small samples (a warning is
  raised), and DR cannot tell the caller which of its two assumptions holds. Standard errors are
  naive i.i.d. and the horizon is a single decision. Verified locally: 39 slice tests, ruff and
  mypy clean. A test-oracle trap worth recording: with `epsilon`-greedy exploration the mass is
  `epsilon/n` per arm, so the calibrated "large weight" case needed `epsilon = 0.03` over 3000
  rows to reach a weight of exactly 100.

- **B19 — reproducibility and replay: SDK slice delivered and locally verified.** New
  `omniforge.semantics.replay` module. The claim is deliberately narrow: a recorded run
  re-executes to the same result digest **iff** the replaying process presents the same
  `ExecutionEnvelope` (interpreter, implementation, platform, seed, and the installed versions
  of the numeric packages the result depends on). `replay` gates *before* it computes, raising
  `EnvelopeMismatchError` that names each diverging component, so an out-of-envelope replay
  cannot silently produce a plausible number. `ResultFingerprint` is a digest over an explicit
  canonical form rather than `repr()`: NaN/inf are spelled out (so `nan != nan` cannot hide a
  difference), `-0.0` is distinguished from `0.0`, mapping order is irrelevant, and bool/int/
  float never collide. Mismatches inside a matching envelope raise `ResultMismatchError` with
  located divergence paths, and a one-ulp difference is still a mismatch. **Not claimed:**
  thread-count or BLAS-vendor independence, cross-machine bit-exactness for transcendental
  functions, or that a matching envelope proves a computation is pure. Verified locally:
  ruff and mypy clean, 29 slice tests plus the full suite green. **Still open for sign-off:**
  durable run storage, Workbench replay routes, and envelope capture for GPU code paths.

- **B20 — fairness drift monitoring: SDK slice delivered and locally verified.** New
  `omniforge.evaluation.fairness_drift` module handling the three problems that separate
  monitoring from a one-off audit. *Delayed labels:* every window carries row-weighted label
  coverage, and a window below `min_label_coverage` is `PARTIAL` and is never assessed — its
  descriptive rates are still reported, but it can produce neither an alarm nor an `OK`.
  *Small groups:* groups below `min_group_size` appear in `suppressed_groups` rather than
  being dropped, and when too few groups are testable the result is `INSUFFICIENT_EVIDENCE`,
  never `OK` — "nothing to check" and "checked and clean" are different answers.
  *Multiple comparisons:* Benjamini–Hochberg q-values are computed across the whole family of
  tests (verified against a brute-force BH oracle over 200 random samples), and an alarm
  additionally requires `practical_threshold`, so a statistically detectable 0.4-point drift
  on 200k rows does not page anyone. Reference-mode compares every group against one anchor;
  history-mode compares each group with its own baseline. **Not claimed:** the label delay
  process is unknown, so full coverage does not imply labels are missing at random; an alarm
  is a signal to investigate, not evidence of harm; and the thresholds are recorded policy
  choices, not statistical constants. Verified locally: 31 slice tests, ruff and mypy clean.

- **B16 — SR 11-7 model risk workflow: SDK slice delivered and locally verified.** New
  `omniforge.mlops.model_risk` module implementing the workflow *and its controls*: it records
  who asserted what on which evidence and refuses careless assertions. *Separation of duties*
  is enforced on three invariants (validator != developer, approver != developer,
  approver != validator), and a validation cannot relabel the inventory's developer to
  manufacture independence. *Effective challenge* is enforced structurally: a finding, closure,
  rejection, or validation narrative must carry a substantive rationale after whitespace
  normalisation, so `"LGTM"` is rejected. *Findings block approval*: any open HIGH/CRITICAL
  finding, a rejected validation, or a never-validated model raises `OpenFindingError`; low and
  medium findings do not block but remain on the record. *Decisions are tamper-evident*: every
  entry commits to its predecessor's digest, and `verify()` reports the first broken link, so an
  in-place edit or a reordering is detected. *Review currency*: validations expire per tier via
  an injectable review-period function, and `stale_validations()` lists overdue models, most
  overdue first, with never-validated models always included. A new failing validation revokes
  a prior approval rather than letting it coast. **Not claimed:** the module does not judge
  conceptual soundness, performance, or data quality — those remain human sign-offs — and it
  does not authenticate principals, so it is an authorisation policy layer, not an identity
  system. The hash chain detects edits within a ledger file, not wholesale replacement of the
  file; that needs append-only storage plus external anchoring. Verified locally: 48 slice
  tests, ruff and mypy clean, and the full suite at **2173 passed, 10 skipped**.

- **B18 — C2PA-style content provenance: SDK slice delivered and locally verified.** New
  `omniforge.reporting.provenance` module producing a **C2PA-shaped** manifest, and explicit
  about not being a conforming C2PA implementation. Implemented: SHA-256 hard binding of the
  asset bytes, a canonical JSON claim covering actions (`c2pa.created`/`edited`/`converted`/
  `published`), assertions and the ingredient DAG, a detached HMAC-SHA256 signature over the
  claim bytes with a **C2PA-specific domain separation** (so a claim signature cannot be
  replayed as an artifact signature), and an **independent verifier** that reparses the claim,
  re-hashes the asset, and reports *every* failure code rather than stopping at the first —
  distinguishing hard-binding mismatch, claim-digest mismatch, claim malformation, signature
  invalidity, unsupported version, and missing or mismatched ingredients. **Not implemented
  and not claimed:** no COSE_Sign1, no X.509, no trust list, no SD-JWT/clustering, no
  timestamping authority, and no revocation. Because integrity rests on HMAC with a shared
  secret, a valid manifest proves the bytes are unmodified and that a holder of the workspace
  key produced the claim — it provides **no public verifiability and no authorship claim**.
  `signer_id` is an assertion, not an authenticated identity, which is asserted in a test.
  Verified locally: 30 slice tests, ruff and mypy clean.

## Phase 4 — Copilot, distributed work, and collaboration

| IDs | Delivery | Independent verification gate |
| --- | --- | --- |
| B1–B4 | Bounded multi-step tools, governed retrieval, copilot evaluation/cost/router, and grounded NL-to-analysis with provenance. | Test budget/step termination, offline behavior, adversarial retrieved content, tenant isolation, refusal/no-evidence responses, assertion-to-tool-result citations, replay and cost reconciliation. No permissions inherited from prompt or retrieved content. |
| B23–B25 | Ray/Dask scheduling, confined SQL notebook cells and CRDT collaboration, branching narratives and Tableau/LookML export. | Local/distributed parity, retry idempotency and cancellation; kernel isolation and read-only/query tests; concurrent convergence/revocation; report/export semantic parity and destination compatibility. |

### Phase 4 delivery notes

All seven Phase 4 slices are implemented and verified (451 new unit tests; full suite 2796 passed,
10 skipped, ruff and mypy clean on 262 files).

- **B1 — bounded agentic loop** (`copilot/agent_loop.py`). `AgentLoop` runs a `Planner` against any
  object exposing `invoke`/`list_tools`, under four independent budgets (steps, tool calls, wall
  clock, observation size). Every budget has a named `StopReason`, so a truncated answer is never
  reported as a complete one; `fail_on_budget_exceeded=True` raises instead, for batch callers. All
  exit paths append to a hash-chained `AgentTrace` that `verify()` can check. A planner that
  requests a tool outside the run's allow-list raises `ToolNotPermittedError` at `CRITICAL` severity
  — the signature of prompt injection, not of a model typo. `assert_no_prompt_permissions` makes the
  "permissions are never read out of text" property observable and therefore testable.
- **B2 — governed retrieval** (`copilot/retrieval.py`). BM25 over content-addressed chunks with a
  tenant/sensitivity filter applied *before* scoring, so an excluded document cannot influence the
  ranking of an included one. Re-ingesting a source replaces it rather than appending, and dedup keys
  include the governance fields; default clearance is `PUBLIC` (fail-closed). `is_instruction_shaped`
  flags retrieved text that reads like an instruction, and `SearchResult.no_evidence` lets a caller
  refuse instead of answering from an empty result set.
- **B3 — copilot ops** (`copilot/copilot_ops.py`). A cost ledger that reconciles against an invoiced
  total within a tolerance; a guardrail chain with input/output stages covering secrets, prompt
  injection, PII, and empty output; a router that refuses to price an unknown model unless told to,
  and refuses to exceed a reasoning budget; and an evaluator whose tool-selection accuracy is
  computed from per-case ground truth rather than inferred from a coarse pass/fail.
- **B4 — grounded NL-to-analysis** (`copilot/grounding.py`). Every number in a narrative is a
  `GroundedValue` carrying a content-addressed `Derivation`; placeholders are typed (`{query:key}`)
  and a kind mismatch is refused. The verifier asserts that every numeric token in the prose resolves
  to a registered value, so an unregistered number is an error rather than a rounding artefact. The
  module is explicit that provenance is not arithmetic: a faithfully cited *wrong* value passes, and a
  test pins that.
- **B23 — distributed execution** (`pipelines/execution.py`). `Executor` runs a `Plan` with
  idempotency keys derived from `(task spec, plan, partition)`, so a retried task succeeds once and a
  duplicate attempt is refused. `canonical_digest` normalises *before* JSON coercion, because
  `to_json_safe` maps NaN and ±inf to `None` and would otherwise make a failed computation hash
  identically to a missing one. `compare_with_local`/`require_parity` check distributed output against
  a local run; the backend is imported lazily so an absent Ray or Dask is a clean
  `BackendUnavailableError` rather than an import error.
- **B24 — confined notebooks and CRDT collaboration** (`pipelines/notebook.py`). Cells are validated
  against an allow-list of read-only statement kinds, with the *skeletonised* form checked so a hidden
  second statement or a keyword inside a string literal is distinguished from a real one. An in-memory
  DuckDB connection is **not** a sandbox — `read_csv_auto('/etc/passwd')` succeeds — so the
  filesystem- and network-reading table functions are blocked by name; that list is stated as an
  allow-list of one blocked set, not as a proof. The collaborative document is an RGA tree, not a
  sorted list: order is a depth-first walk with siblings in descending position order, so local
  editing and concurrent inserts converge. Convergence is tested across **every permutation** of a
  three-replica merge, not just one order.
- **B25 — branching narratives and BI export** (`reporting/narrative_export.py`). Branch resolution
  refuses ambiguity in both directions (two conditions holding, or none with no default) because a
  narrative that resolves differently on two runs cannot be cited. Exports consume one
  `SemanticTable`, so LookML and Tableau cannot disagree about what a measure means, and every export
  returns an `ExportReport` naming what the destination could not hold. The Tableau exporter emits CSV
  for `tableauhyperapi` conversion and says so — it does not produce a file with a `.hyper` extension
  that is merely CSV.

**Integration boundary.** The loop is wired into the agent, not left standalone: `OmniForgeCopilotAgent`
gained `allowed_tools` on `chat()` and a `run_governed()` entry point, and the allow-list is enforced
by a `_ScopedToolRegistry` at the single boundary every tool invocation crosses, so the advertised set
and the invocable set are the same set. `assert_no_prompt_permissions` runs before any planner sees
the message. This is the seam that turns four correct modules into four enforced properties.

## Per-slice release loop

1. Freeze the behavioral contract, assumptions, unsupported inputs, and production integration boundary. Record a baseline or show a regression fails on the pre-change implementation. Keep independent research, implementation, and oracle work separable.
2. Verify algorithm outputs against independent fixtures or implementations, then run properties, adversarial cases, and seeded calibration with predeclared tolerances. Add integration, permissions, packaging, and browser tests when that slice changes those surfaces. Run repository lint, typing and Python regression gates.
3. If a gate fails, reproduce it, diagnose code versus oracle versus environment, correct the cause, and rerun the previously failing case plus the relevant suite. Do not change a numerical threshold just to pass. Record tools, versions, seeds, and skips. Do not advance a slice whose acceptance gate is red.
4. Record supported claims only, including environments or dependencies not verified. For stochastic methods, report the operating assumptions and uncertainty rather than promising completely deterministic results on every platform.

## Phase 1 first slice: SDK contract

```python
from omniforge.evaluation import cliffs_delta, hedges_g, non_inferiority_test, tost_equivalence

ordinal_effect = cliffs_delta([3, 4, 4], [2, 4, 5])
standardized_effect = hedges_g([12, 14, 18, 24, 29], [11, 12, 17, 22, 28])
equivalence = tost_equivalence(
    [12, 14, 18, 24, 29], [11, 12, 17, 22, 28],
    design="paired", lower_margin=0, upper_margin=3,
)
non_inferiority = non_inferiority_test(
    [12, 14, 18, 24, 29], [11, 12, 17, 22, 28],
    design="paired", direction="higher", tolerated_loss=1,
)
```

All results orient the first sample minus the second. Cliff's delta counts tied cross-pairs as zero and works for numeric ordinal encodings. Hedges' g uses pooled sample standard deviation with the exact gamma-ratio correction (Hedges and Olkin, 1985); it is not a paired effect size. TOST uses the larger of the two one-sided p-values and the two-sided \(1-2\alpha\) interval (Schuirmann, 1987). Non-inferiority uses a one-sided bound and an explicitly chosen benefit/cost direction. Margins and direction should be specified before looking at results; neither testing naively across CV folds nor applying these tests after sequential peeking is supported. Pairing is by position: align identifiers before the call. Missing or degenerate input fails rather than silently returning a favorable decision. Statistical review still needs to justify independent units, t-model assumptions where applicable, and any multiplicity adjustment for the study.

### Verification of this slice

- On CPython 3.12.16, `python -m pytest -q tests/unit/test_mean_inference.py` passed 23 tests against the installed wheel. This includes 470 generated Hypothesis examples, 3,000 seeded paired-normal boundary trials, analytic gamma/Cauchy references and scaled data fixtures. The Cauchy reference caught a subtraction overflow that originally rounded a nonzero tail probability to zero; the regression passed after scaling before subtraction in that case.
- `python audit/verify_mean_inference.py` reproduced 400 comparisons against independent statsmodels TOST routines (200 Welch, 200 paired). It compares both component p-values, their maximum, and the equivalence decision. This oracle needs the existing forecasting extra, not a new runtime dependency.
- Installed-wheel regression comparison: baseline **1,237 passed**, candidate **1,260 passed**. Both skipped the same four checks (two require PyTorch, one live Redis, one a staged installer payload). The initial source-only baseline failed two package-sensitive tests because it lacked installed entry-point metadata and a subprocess could not resolve the relative import path. Both passed immediately when rerun on the baseline wheel, before the complete clean baseline rerun.
- Ruff, mypy (209 source files), dependency compatibility, and `git diff --check` passed. The repository's lock builder regenerated `locks/dev.lock` byte-for-byte. The developer lock was installed with hash checking; wheel metadata exposes Hypothesis only under the `dev` extra.
- The initial opt-in `mutmut` 3.10.0 pilot targeted `mean_inference.py`; the current configuration includes the additional Phase 1 statistical modules. An initial targeted run found two missing result-field assertions (alpha and tolerated loss). After adding those assertions and precision fixtures, a fresh run killed all 15 selected mutants. These covered tie counting, contrast direction, precision loss, pooling, the small-sample correction, both t designs, boundary arithmetic, result metadata and strict decision thresholds. This is not a module-wide score: the generator produced 495 candidates; the full campaign, equivalent-mutant adjudication and broader statistical scope remain open. The targeted gate now has its own CI workflow.

To explore an unscored, broader mutation campaign from a disposable Linux/Python 3.12 development environment, install the additional lock using the [Phase 1 verification instructions](PHASE1_EXPERIMENT_INFERENCE.md), then run:

```bash
python -m mutmut run --max-children 1
python -m mutmut results --all true
```

The full command can be slow. Use `python audit/check_phase1_mutations.py` to run the current targeted gate in isolation. These were the original mean-inference targets (IDs are specific to the tool version and source):

```text
cliffs_delta:18 cliffs_delta:25 hedges_g:2 hedges_g:9 hedges_g:47 hedges_g:70
_mean_contrast:66 _mean_contrast:92 _studentized_gap:2
tost_equivalence:65 tost_equivalence:80
non_inferiority_test:33 non_inferiority_test:40 non_inferiority_test:66 non_inferiority_test:80
```
