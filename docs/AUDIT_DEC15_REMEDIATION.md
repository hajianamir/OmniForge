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
