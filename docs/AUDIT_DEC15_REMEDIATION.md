# Audit verification and first remediation

Baseline main and submitted audit both identify 8dab3d9d8ec7d0be93ac7096a9042b4636104961.

## F-01 confirmed and repaired

The semantic DuckDB emitter interpolated quoted column names without escaping embedded quotes. A crafted aggregate column changed the generated SQL expression. Ordinary quoted aggregate and group column names also failed. Both execution and filtered-row-count connections allowed external access.

The SQL emitter now doubles embedded identifier quotes for aggregates, predicates, grouping, ordering and aliases. Both connections disable external access and automatic extension installation/loading. Existing names containing punctuation remain supported.

Four new regression cases fail on the baseline and pass on the candidate. The complete targeted semantic metric, lineage, contract and replay selection passes 176 tests. The cases cover SQL-shaped identifiers, legitimate embedded quotes, grouping, and effective connection settings on both connection paths.

## Remaining verification queue

The other submitted findings remain unverified in this batch. Their presence in the submitted report does not constitute confirmation by this review.

Next prioritize F-04 and F-19 authorization contracts, F-05 route permissions and F-06 tenant isolation. Verify principal-specific behavior and existing dependencies before changing permission boundaries or storage migration semantics.

Then verify F-02 policy evaluation, F-03 timestamp purging and F-09 structured logging against independent numerical and payload oracles.

F-07, F-08, F-10 through F-18, and F-20 through F-22 remain queued for reproduction and remediation. Preserve individual subfinding status, since each finding combines several behaviors. The additional static-inspection list also requires verification. Historical CI failures and whole-suite totals have not been rerun by this first batch.

Security and statistical fixes require negative controls, positive controls and public-entry-point regression tests. Full release qualification remains pending.

## F-04 HTTP scope and F-19 token issuance follow-up

Both HTTP Copilot routes now derive an explicit tool allow-list from the authenticated principal on every turn. Grants are evaluated anew for reused sessions. Denials at the scoped tool invocation boundary become authorization errors (HTTP 403). Unknown tool names are excluded by default. Existing argument-dependent promotion checks still apply inside registry tools. Six route/role tests exercise both REST and Studio 13 with viewer, admin and platform-admin credentials. The reported existing Copilot regression selection passes.

API keys now mint tokens with the same default-tenant administrator scope used by ordinary API-key authentication. Six cases previously returned success for platform-admin or foreign-tenant issuance. All now return 403. Same-tenant administrator issuance and authenticated platform-admin cross-tenant issuance still succeed. Both header and existing body-key paths enforce the scope. Multi-tenant test setup now uses a platform-admin JWT issued by the test signing authority.

This closes the tested HTTP allow-list wiring and static-key escalation subfindings. The additional F-04 provider, memory, loop and concurrency observations remain queued. F-05 route permission classification and F-06 registry storage/concurrency remain open. Full-suite and browser release qualification are still pending.

## F-05 Studio 08 and F-06 registry follow-up

Studio 08's four computation routes lacked explicit modeling permission checks. Each viewer probe reached schema validation or the handler on the baseline. All four now require model:train, matching REST forecasting, causal estimation and portfolio optimization. Positive modeling workflows continue to pass. The remaining alleged route omissions require per-route classification, including read-only profiling and owner-scoped cancellation.

F-06's blanket HTTP registry-isolation claim is contradicted by get_tenant_registry, which selects separate SQLite databases and artifact directories for non-default tenants. The existing HTTP multi-tenant regression selection passes. The standalone registry is a caller-selected store, so shared SDK instances still require an explicit application isolation contract.

The stage-transition and rollback methods previously read decision state before the write transaction. Both now acquire BEGIN IMMEDIATE before reading, then retain that connection through governance checks and updates. SQL trace regressions verify reservation precedes decision reads and the correct production version results. Supplied metrics now reject booleans, strings and nonfinite numbers before artifact creation. Existing model metadata and generated fairness metrics require separate validation review. Fairness override policy and serving/canary concurrency remain open.

Eight registry regressions fail on the baseline and pass after repair. The existing registry/fairness/tenant selection passed 28 tests. The Studio 08 selection passed 28 with one local Torch dependency skip. Four viewer route regressions fail before the change. Ruff, registry mypy and whitespace checks passed. These targeted runs overlap and are not a whole-suite release qualification.

## F-02 off-policy evaluation and F-03 CPCV timestamps

F-02 reproduced eight failures across SNIPS uncertainty, reordered action names, NaN propensity validation and feature-name width. Infinite propensities were already rejected by range checks. Policy probability matrices now align with the logged action names for IPS, SNIPS, DM and DR. Reward-model prediction columns retain the log's declared order. SNIPS uses centered ratio-estimator influence values and a sample-variance n/(n-1) correction, matching the ordinary mean standard error for equal weights and yielding zero for constant rewards. Propensities must be finite, and supplied feature names must match context width. All 49 bandit regression tests pass. This uncertainty calculation retains the documented independent-observation assumption.

F-03 reproduced six failures with one same-unit positive control. Datetime start/end arrays now normalize to integer nanoseconds and preserve integer precision in block extrema. Missing timestamps, reversed intervals and inconsistent timezone awareness are rejected. Datetime evaluation endpoints require a DatetimeIndex identifying interval starts. Earlier array-only datetime calls could silently substitute endpoints for starts, so they now require explicit start identities. Unrepresentable nanosecond timestamps raise a typed evaluation error. Mixed-unit fixtures agree with an independent timestamp interval oracle, and adjacent nanoseconds retain distinct positions. The new and residual-contract selection passed 24 tests, and five existing purging tests passed separately. Ruff, targeted mypy and whitespace checks passed.

Standalone simulation action naming, extreme importance-weight overflow and wider statistical calibration remain outside these regression cases. Full release verification remains pending.
