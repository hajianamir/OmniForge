# Phase 1: inference SDK and Workbench experimentation

This delivery adds statistical primitives to `omniforge.evaluation` and a local experimentation SDK to `omniforge.experiments`. Studio 04 exposes a subset of the experimentation SDK through new Workbench endpoints. Select the method from the study design, not from which method gives the best result.

## Held-out comparisons and intervals

```python
from sklearn.metrics import roc_auc_score
from omniforge.evaluation import delong_auc_test, paired_permutation_test

# Align by observation ID before calling. If passing pandas objects, all
# inputs must have the same unique index in the same order.
swap = paired_permutation_test(y, model_a, model_b, metric=roc_auc_score, seed=173)
delong = delong_auc_test(y, model_a, model_b)
```

| Method | Unit and interpretation | Limitation |
| --- | --- | --- |
| `paired_permutation_test` | Swap both models' predictions inside independent rows or complete clusters. Exact enumeration below a cap, seeded plus-one Monte Carlo p-value above it. | Requires exchangeability under joint model-label swaps, a stronger null than equality of metric values. The scorer must be deterministic and defined under relabeling. A model-loss improvement is normally `alternative="less"`. |
| `delong_auc_test` | Two correlated AUCs under an iid binary holdout, with half credit for ties and a separate asymptotic variance/test. | Not randomization inference. Rejects undefined variance or a one-class/undersized holdout. Does not estimate retraining variability or adjust for model selection on the holdout. |
| `bca_interval` | Row bootstrap plus delete-one-row jackknife. Rows may contain matched columns. | IID row design; no automatic extension to clustered or serial data. Fails if the statistic is undefined, the adjustment is singular or the requested tail is unresolved. Generic callbacks cost one evaluation per draw and per omitted row. |
| `cluster_bootstrap_interval` | Percentile interval; resample entire clusters, including their repeated rows in repeated draws. | Unequal sizes may yield different row counts each draw. A row mean stays row-weighted. The technical cluster minimum is not a guarantee of useful coverage. |
| `cluster_robust_ols` | One-way CR1 with cluster degrees of freedom and a fixed full-rank design. | Specify the intercept yourself; only one clustering dimension and a scalar coefficient contrast. Cluster count and leverage still matter. |
| `wild_cluster_bootstrap_test` | Null-restricted Rademacher bootstrap-t, refit/re-studentize under each cluster-wide draw, and compute the exact conditional spread of null coefficient draws. | The reported interval is the CR1 interval, not inverted from the bootstrap. Enumerating signs does not give universal finite-cluster validity. Six clusters is a technical entry threshold, not a reliability threshold. |

All differences are first-model minus second-model and all resampling APIs use a local RNG. Inputs are not silently trimmed, reshaped from matrices into scores, or reordered. Effect sizes and equivalence are described in the [Phase 1 plan](ADVANCED_FEATURES_IMPLEMENTATION_PLAN.md).

## Studio 04 held-out ROC AUC comparison (A7)

Run **OmniForge Native AutoML** in Studio 06 for a binary outcome, then open **Studio 04 → Held-out model comparison · ROC AUC**. The first model is the champion selected on development validation data and refit on development rows. The second model is the pre-specified L1 logistic baseline fit on the same development population, **not** whichever baseline won on the test partition. This AUC comparison is distinct from AutoML’s plotted primary-metric lift.

Both probability vectors identify the same positive class (the second class in the champion’s fitted class order, shown in the panel) and come from the same untouched test rows of that run. The Workbench accepts the native internal random/stratified test partition, or an audited random/stratified Split Lock for the same outcome with disjoint development and test row IDs. It requires 4–10,000 test rows, at least two observations of each class, and probability outputs for both models. Grouped/chronological splits, unsupported backends, non-binary tasks, missing score evidence and failed provenance checks are unavailable; the route does not score the active dataset, use validation predictions, accept client-provided vectors, or construct a new fallback holdout. As with any holdout, operators must not repeatedly tune models or the analysis on the reserved outcomes.

- **Paired score-swap randomization:** exchanges the two models’ scores within an independent held-out row. The null requires exchangeability under those swaps, which is stronger than equal population AUC. The statistic is the first AUC minus the second. The API compares the integer pair-win score (two points for a win, one for a tie), so floating-point differences cannot split mathematically tied statistics. At up to 10 rows it enumerates all `2^rows` swaps. Otherwise it uses the chosen draw count, local seed and the plus-one p-value. Both one-sided and two-sided alternatives are available.
- **DeLong:** compares the two correlated ROC AUCs asymptotically using their paired placement covariance and reports a two-sided z test and an unclipped Wald interval. Zero contrast variance makes the analysis unavailable. A small test partition can still give imprecise asymptotic inference. This method does not assume the scores are exchangeable.

Neither method estimates retraining variability, corrects for repeated model selection on the test set, or establishes practical importance. Statistical references: [DeLong, DeLong and Clarke-Pearson (1988)](https://pubmed.ncbi.nlm.nih.gov/3203132/); [Phipson and Smyth (2010)](https://doi.org/10.2202/1544-6115.1585).

`GET /api/workbench/s04/heldout-auc` returns scoped availability and, if available, an opaque `evidence_id`, model names and sample disclosure. `POST` with that ID, `confirmed_design: true`, and one of the following `analysis` objects returns aggregate inference only:

```json
{"method":"delong","confidence":0.95}
```

```json
{"method":"paired_swap","alternative":"two-sided","draws":999,"seed":42}
```

Confidence is strictly between 0 and 1. For swaps, draws are 100–5,000 and the seed is an unsigned 32-bit integer; the API discloses when it enumerated all swaps instead. Before sorting the simulated scores it checks `2 × permutations × rows × ceil(log2(rows)) ≤ 160,000,000`. It does not trim the test partition to fit. Both requests are read-authorized, owner-scoped and no-store; cookie-authenticated POSTs still require CSRF. A study, split, target, exclusion or model change invalidates the evidence, including an in-flight analysis. The binding also fingerprints the raw predictor and outcome cells for the scored row IDs at publication, separately from the prepared holdout used by the models. Both are checked before calculation and again before releasing a result. An edit to a scored source cell invalidates evidence even when prepared inputs have not changed; a cell outside the scored rows or used columns is not part of this digest. Missing or ambiguous source row identities make the holdout unavailable. Row IDs, fingerprints and scores are not returned. The runtime AUC evidence object is not saved in a project archive; existing dataset and model artifacts are unchanged. After restoring a project, run eligible native AutoML again to capture fresh evidence.

## Monitoring and Bayesian A/B

- `bernoulli_confidence_sequence(successes, trials, alpha=...)` inverts a Beta-mixture likelihood ratio for one unchanged Bernoulli rate. It can be checked at every prefix of the **same** stream, but does not automatically distribute error across arms, metrics or restarted streams.
- `bernoulli_sprt` takes a chronological stream and stops at the first conservative likelihood-ratio boundary for two pre-specified simple probabilities. Ending without a crossing is inconclusive, not evidence for the null. Do not reset the test after a peek.
- `bayesian_ab_test` returns two Beta posteriors, marginal credible bounds, the probabilities of beating the other arm by a practical margin, and expected regret for each choice. The inputs are independent Bernoulli-arm counts. Priors and a practical margin must be chosen independently of the observed outcomes. Posterior probability is not a frequentist p-value or a decision policy.

## Local A/B/n ledger and quality controls

```python
from datetime import UTC, datetime
from omniforge.experiments import ExperimentDesign, ExperimentLedger

plan = ExperimentDesign("checkout-2026-v1", (("control", 2), ("a", 1), ("b", 1)))
ledger = ExperimentLedger(protected_db_path, plan, key=deployment_assignment_key)
assignment = ledger.assign(unit_id, assigned_at=datetime.now(UTC))
# When the observed primary outcome arrives:
ledger.record_outcome(unit_id, primary_outcome, observed_at=outcome_time)
print(ledger.summary())  # assigned, observed, and successes are separate
```

Use a protected deployment key of at least 32 bytes and a stable ID for each eligible experimental unit. Do not rotate the key or change allocation weights under a live experiment ID. One binary primary outcome is supported per assignment, with identical retries but no overwrite. The SDK does not persist raw unit IDs or keys; unit tokens are keyed and experiment-scoped. An operator with direct database privileges can still tamper with the file; this ledger is not a signed audit chain.

`ledger.srm()` uses **assigned** counts, not only units with outcomes. It needs the preregistered weights and sufficient expected counts, and is a fixed-horizon diagnostic. `fit_cuped` fits one common historical slope on disjoint reference IDs, then `adjust` requires strictly pre-assignment covariates and an earlier reference close. Detailed measurement provenance and valid randomization are operator responsibilities; timestamps alone cannot prove causality. Missing outcomes are not zero, and analyzing only observed outcomes can still bias the study.

## Studio 04 Experiment Lab

Open **Studio 04 → Experiment Lab · A/B/n**. No dataset upload is required. Register a lowercase experiment ID and two to ten named arms with positive integer weights. Registration fixes both the weights and their order. For each eligible experimental unit, use an opaque random UUID v4 and retain it in your own enrollment system so retries use the same reference. Assign the unit before recording its primary outcome. Assignments are sticky; repeating the same outcome returns the original event, and changing it is rejected. The Workbench does not store or return the original references.

The count table distinguishes assigned units, recorded outcomes, successes, and units still awaiting an outcome. Counts, receipt checks, and the optional registered CUPED horizon come from one committed SQLite read. Each counted outcome must link to an earlier assignment for the same unit and experiment, agree with its arm, and not predate it. Receipt timestamps must use the ledger’s canonical UTC representation with six fractional digits and a valid calendar date. Receipts in undeclared arms or enrollment beyond a CUPED target make summary and Bayesian reports unavailable (`503`, `Cache-Control: no-store`); no partial aggregates are returned. The sample-ratio mismatch diagnostic uses assigned counts and is withheld until every arm has at least five expected assignments. Interpret its p-value at a fixed horizon, not as a sequential alert. The Bayesian comparison runs only for exactly two arms, each with at least one assignment and no missing outcomes at the time of the snapshot. A Bayesian result describes the denominators captured by that read, even if a later assignment is committed during computation. It uses independent Beta(1,1) priors. Choose the margin before looking at outcomes; do not treat the result as a stopping recommendation. Workbench supports either optional sequential monitoring or fixed-horizon CUPED, but not both on the same experiment. A separate Studio 04 card compares continuous measurements from the active study.

| Endpoint under `/api/workbench/s04/experiments` | Permission | Request or result |
| --- | --- | --- |
| `GET /` (no trailing slash required) | `data:read` | List the caller's designs, with `limit` (1–100, default 25) and optional exclusive `after` ID. |
| `POST /` | `data:write` | Register `experiment_id`, ordered `allocations` (`arm`, `weight`), and optionally either `monitoring` or `cuped`. Identical retries return the same design. |
| `GET /{experiment_id}` | `data:read` | Design, arm counts and SRM availability. |
| `POST /{experiment_id}/assignment` | `data:write` | `unit_ref`; returns the original assignment on a retry. |
| `POST /{experiment_id}/outcome` | `data:write` | `unit_ref` and binary integer `value`. A differing retry or missing assignment returns 409. |
| `POST /{experiment_id}/bayesian` | `data:read` | `practical_margin` (default 0), `credibility` (default 0.95); returns a posterior snapshot with its arm denominators. |
| `GET /{experiment_id}/monitoring` | `data:read` | Registered single-arm analysis and assignment-prefix state, or `{"method":"not_configured"}`. |
| `POST /{experiment_id}/cuped/covariate` | `data:write` | `unit_ref` and finite numeric `value`; returns only the server’s `captured_at`. A timestamp override is not accepted. |
| `GET /{experiment_id}/cuped` | `data:read` | Frozen historical fit, enrollment/completion state and an aggregate adjusted contrast when available, or `{"status":"not_configured"}`. |

Ownership is the authenticated `(tenant_id, subject)`, not a scratch Workbench session. A shared API key or the local bootstrap identity is a shared owner, not a way to distinguish individuals. Cookie-authenticated POSTs require the existing CSRF header. The per-owner SQLite ledgers live below the configured workspace directory. Keep that directory on a protected, persistent volume and back it up with standard SQLite-safe tooling. Production requires `OMNIFORGE_EXPERIMENT_ASSIGNMENT_KEY` (at least 32 bytes, generated with high entropy); local development can persist a generated key in the configured key directory. Keep the same key when restoring the volume. Changing the key does not reassign existing participants: the ledger rejects incompatible attempts. The ledger is not a distributed store, a signed audit trail, or a substitute for eligibility, consent, retention and access policies.


### Local experiment ledger backup and recovery

Run `scripts/experiment_ledger_recovery.py` from the OmniForge checkout with Python 3.12 or newer. It uses only the standard library and **is an operator tool, not a Workbench endpoint**. Run it as the account that owns the ledger. Use a supported local POSIX filesystem and canonical paths (no symbolic links). The immediate directories must already exist, be owned by that account, and have mode `0700`. `backup` and `restore` require a **new** destination with no existing file or SQLite sidecars. `verify` only takes the standalone archive path and does not create a destination.

```sh
# Snapshot one owner's ledger into a private, independently protected archive.
python scripts/experiment_ledger_recovery.py backup \
  "$WORKSPACE/workbench_experiments/$OWNER_DIR/ledger.sqlite3" \
  "$PRIVATE_ARCHIVE/ledger-2026-11-27.sqlite3"

# Inspect the archive on the trusted backup host. Record the printed SHA-256
# separately in protected backup inventory; keep the archive offline.
python scripts/experiment_ledger_recovery.py verify \
  "$PRIVATE_ARCHIVE/ledger-2026-11-27.sqlite3" --check-receipts

# After transfer or a storage interval, compare against the separately recorded
# digest, not a digest recomputed from the received copy.
python scripts/experiment_ledger_recovery.py verify \
  "$PRIVATE_ARCHIVE/ledger-2026-11-27.sqlite3" --expected-sha256 "$RECORDED_SHA256" --check-receipts

# Restore into a prepared, isolated workspace. Keep its service stopped.
python scripts/experiment_ledger_recovery.py restore \
  "$PRIVATE_ARCHIVE/ledger-2026-11-27.sqlite3" \
  "$OFFLINE_WORKSPACE/workbench_experiments/$OWNER_DIR/ledger.sqlite3" \
  --expected-sha256 "$RECORDED_SHA256" --check-receipts
```

Generate `$OWNER_DIR` by identifying the original owner's existing directory under `workbench_experiments`; preserve that exact relative path. Do not substitute a different owner or reuse the production destination for a rehearsal. The snapshot uses SQLite's [online backup API](https://www.sqlite.org/c3ref/backup_finish.html) with a read-only source. It includes committed state even when a live ledger has WAL content that has not yet been checkpointed; copying just the active `.sqlite3` file is not an equivalent backup. If locks or sustained writes prevent a timely copy, pause writes and retry. Do not enable WAL for this utility; use a supported, patched SQLite build for the deployment. `--timeout-seconds` bounds SQLite backup retries, not the cost of the subsequent integrity checks.

The tool checks the ledger schema, SQLite `integrity_check`, and foreign keys before publishing a standalone mode-`0600` file. Publication uses an exclusive filesystem name and never replaces an existing ledger. If it reports that a file was published but final durability could not be confirmed, inspect that destination rather than assuming no output exists. `verify` checks the same structure without copying and reports a SHA-256 of the exact archive bytes. Verification and restore reject WAL-mode archives, SQLite sidecars, and a changed or replaced input detected during inspection. With `--expected-sha256`, restore checks the bytes while holding a read transaction and publishes nothing on a mismatch. The digest identifies the **input archive**, not the byte encoding of the restored copy. The argument is optional for existing workflows, but use a separately recorded digest for cutover. Keep the snapshot offline: the read lock coordinates with SQLite writers, not arbitrary writers on the filesystem. SQLite checks and an unkeyed digest do **not** authenticate the file, validate the assignment key, or prove that it is the intended owner’s latest snapshot. Manage retention, authenticated inventory, encryption and transport separately.

`--check-receipts` is opt-in for `verify` and `restore`; use it in the cutover rehearsal for current Workbench archives. It checks each experiment's catalog allocation against its ordered design fingerprint and scans all assignment and outcome receipts, including receipts outside any reporting prefix or horizon. It checks canonical UTC timestamps and unit-token format, uniqueness, registered arms, and a matching earlier assignment sequence and nondecreasing timestamp for every binary outcome. Assignments without outcomes are valid. `verify` checks the pinned archive; `restore` checks the private staged copy before publication. If a check fails, leave the service stopped and investigate a trusted source; do not bypass the check to publish a known-inconsistent archive. Structural-only behavior remains the default for legacy workflows, including archives missing a registered allocation catalog entry.

For experiments configured with CUPED, the check also validates the stored plan and horizon, the declared number of distinct historical tokens, and each finite, bounded covariate receipt. Historical tokens must be disjoint from the captured cohort. Every assignment must have a same-unit capture at or after registration and strictly before assignment. Unused captures and partially enrolled cohorts are valid within the writer's limits. Pre-CUPED archives may omit all three CUPED tables; partially present CUPED tables are considered inconsistent.

For sequential monitoring, the check validates that the registered arm belongs to the experiment, that one unambiguous plan defines a supported method with valid limits and probabilities, and that the same experiment does not also register fixed-horizon CUPED. A monitoring trial cap is not an enrollment cap: extra assignments and gaps in observed outcomes are still valid archive records. Legacy archives may omit the monitoring table.

The receipt check does not read an assignment key, validate keyed routing or the historical HMAC, refit CUPED from historical measurements (which are not persisted), or run reports. It cannot establish that monitoring assumptions or protocol were followed. The ordered fingerprint and archive digest are both unkeyed; even when both match, this does not establish authenticity. Retain separate protected evidence and perform the keyed isolated replay below. Receipt checks scan the archive and are not covered by the SQLite transfer timeout.

Keep the **original assignment key** in a separate secret store; it is neither needed by nor copied into the archive. Record the key version and owner identity alongside the recovery procedure, not in the snapshot. Before any cutover, start an isolated Workbench with the restored workspace and original key. Compare saved designs and aggregate reports, replay known unit assignments and outcomes without changes, and test that another owner cannot read them. A wrong key must fail closed; generating a new key is not recovery. Keep both the original ledger and archive until the isolated rehearsal passes. This tool snapshots one ledger at a time; it does not provide a multi-owner point-in-time backup, automatic failover, distributed storage, service cutover, or production RPO/RTO guarantees.


### Pre-registered sequential monitoring

In the registration form, choose **Anytime-valid confidence sequence** or **Sequential probability ratio test (SPRT)**, then choose one arm, your error budget, and the maximum number of monitored assignments in that arm. A registration with no monitoring cannot be amended to add it, even before the first assignment. The API equivalent adds one of the following objects under `monitoring` in the registration body:

```json
{"method":"confidence_sequence","arm":"control","max_trials":1000,"alpha":0.05}
```

```json
{"method":"sprt","arm":"control","max_trials":1000,"alpha":0.05,"beta":0.2,"null_probability":0.1,"alternative_probability":0.15}
```

The cap is 1–100,000, alpha and beta are 0.001–0.5, and SPRT success probabilities must be distinct and between 0.000001 and 0.999999. Interpret a confidence sequence as an interval on the **chosen arm’s rate**, not as a treatment-effect interval or a fixed-horizon SRM test. For SPRT, crossing a boundary supplies evidence against one pre-specified **simple** probability; no crossing at the cap is inconclusive. The report shows both the currently available prefix and the number of trials that contributed to the first SPRT boundary crossing. Later outcomes cannot reverse that crossing.

**Load sequential snapshot** uses a committed SQLite read snapshot and orders units by assignment within the monitored arm. If a unit’s outcome is missing, later outcomes are not used until the gap closes. A stored outcome that is nonbinary, mismatched, or chronologically invalid is not a missing outcome: the endpoint returns `503` with no prefix or result. The same checks apply to the receipt at a gap. Receipts beyond the first gap, beyond the registered cap, or in other arms are not used or validated by this bounded prefix read. A permanent gap can permanently limit the prefix; do not impute missing outcomes or restart/switch a plan after looking at the data. Anytime-valid statements require eligible units with an unchanged, independent Bernoulli rate and a fixed outcome definition. Registration and replay alone do not establish those assumptions, control error across multiple designs, or justify operational stopping decisions.


### Pre-registered fixed-horizon CUPED (A8 / A9 / B6)

Choose **Register a CUPED adjustment** for a new two-arm experiment. Supply one covariate name, a time-zone-qualified historical cutoff, 3–2,000 complete historical pairs (`unit_ref,covariate,outcome`), a fixed target of 4–10,000 total assignments, and a confidence level strictly between 0.5 and 1 (default 0.95). The API puts these fields under `cuped`: `covariate_name`, `closed_at` (ISO timestamp with seconds and optional fractional seconds), `historical` (array of pair objects), `target_assignments`, `confidence`, and `confirmed_history: true`. Historical outcomes must be binary integers, and covariates must be finite within ±1,000,000. A constant historical covariate is rejected. The ordered arms, fitted slope and center, historical cutoff, confidence and target are immutable.

Use the same outcome definition and covariate scale in a separate historical cohort. Both measurements must already exist by its stated close. Use one stable opaque UUID v4 per eligible independent unit across both cohorts. The ledger checks duplicate references, disjointness by those references, and that the cutoff precedes registration. The cutoff and measurement provenance are operator attestations: the server does not verify external measurement times, real-world identities, or that two different UUIDs refer to different people. The stored history has keyed tokens and a fit/input commitment, not raw historical pairs. Protect the ledger: it does store the numeric experimental covariates and binary outcomes, and fit aggregates may still be sensitive.

For each experimental unit, record the measured covariate before requesting its assignment. The server records receipt with its own clock in the write transaction; assignment is refused unless that receipt strictly precedes it. A same-value retry returns the original receipt, including after assignment; a different value is refused. New enrollment closes at the fixed target, and existing assignments remain retryable. Pre-logged covariates do not themselves allocate or reserve slots; at most `max(100, 2 × target_assignments)` values may be pre-logged. Do not select units based on revealed arms, recycle IDs, or stop after looking at early outcomes. Individual outcome receipts remain visible to their recorder; the UI is not a blinding system.

The report waits for **every** outcome at the fixed horizon. The adjusted-report read validates the event counts and their assignment links even before the horizon is complete, within the same SQLite snapshot used to load the plan and completed cohort. A malformed receipt returns `503` rather than waiting or releasing an adjustment. The final cohort also requires canonical pre-assignment covariate clocks. Until then, the summary withholds arm success totals and the SRM p-value, and the raw Bayesian comparison is unavailable. There is no complete-case fallback, imputation, or horizon extension. After completion, the report gives first-minus-second raw and adjusted differences, and an approximate two-sided Welch interval and p-value for the adjusted contrast, conditional on one slope fitted only to the independent historical cohort. Each adjusted value is `Y − slope × (X − historical center)`. The interval is not clipped, and adjustment is not guaranteed to reduce variance. A group with fewer than two units or an unrepresentable/degenerate contrast yields an explicit unavailable status, not a zero effect or a p-value. The optional raw Bayesian result remains separate and uses its existing contrast convention. For the underlying adjustment see [Deng et al. (2013)](https://doi.org/10.1145/2433396.2433413).


## Studio 04 fixed-horizon comparisons (A6 / A19 / A10)

Open **Studio 04 → Effect sizes and fixed-horizon comparisons** after loading the study. For independent groups, choose one numeric measurement column, one group column, and two distinct exact labels. Text, integer, and Boolean group columns are supported. Rows in other groups are counted but excluded from the contrast. For a paired comparison, put both measurements for a unit on the same row and choose the two columns in order. The service neither sorts nor joins separate lists of measurements to create pairs.

| Method | Layout and reported evidence |
| --- | --- |
| Cliff’s delta | Independent groups only. Reports the probability of a greater first measurement minus the probability of a smaller one across cross-pairs, giving ties zero weight. No p-value. |
| Hedges’ g | Independent groups only. Divides the ordered mean difference by pooled within-group variability and applies the exact small-sample correction. It is undefined for zero pooled variability. No p-value. |
| Equivalence (TOST) | Paired differences or independent groups with Welch’s approximation, two pre-specified margins, and a `1 − 2α` interval. Both one-sided nulls must be rejected. Failure to establish equivalence does not establish a difference. |
| Non-inferiority | Paired or independent means with a non-negative tolerated loss and explicit direction. The null boundary is `−loss` if higher is better and `+loss` if lower is better. Reports the corresponding one-sided confidence bound. Non-inferiority is not equivalence or superiority. |
| BCa bootstrap | Independent same-row matched pairs only. Resamples intact pairs and uses a delete-one-pair jackknife for the bias-corrected and accelerated interval of the mean paired difference. |
| Whole-cluster bootstrap | Same-row matched pairs grouped into independent clusters. Samples as many clusters as observed, with replacement, retaining all rows in each selected cluster. Reports a percentile interval for the mean paired difference, weighted by row count, not by equally weighted cluster means. |

All results use **first minus second**. The analysis works on active rows rather than a train/test partition. It respects Workbench column scope, declines missing or nonfinite participating measurements, and never automatically subsamples (active-study limit: 250,000 rows). Confirm the half-widths or asymmetric margins, direction, and alpha before inspecting outcomes. The confirmation is an acknowledgement, not a server-side pre-registration or evidence of independence. Unless you select whole-cluster bootstrap, each row must represent an independent unit or matched pair. None of these methods is for repeated monitoring or choosing settings after seeing outcomes.

The read-authorized JSON endpoint is `POST /api/workbench/s04/mean-comparison`. It uses the current scoped Workbench session, follows cookie CSRF rules, does not update cached hypotheses or workspace state, and returns aggregate results and sample counts, not raw measurements or membership labels. Before returning a result, it verifies that the active study, eligible columns, ordered row identities, participating measurements, and membership labels still match the captured design. All group labels are checked, including the labels for rows counted outside the comparison; measurement edits confined to those outside groups do not invalidate the contrast. A stale request returns `409` with `Cache-Control: no-store` and no result. Example:

```json
{
  "sample": {"design":"independent", "outcome_column":"latency", "group_column":"cohort", "first_group":"candidate", "second_group":"reference"},
  "analysis": {"method":"non_inferiority", "alpha":0.05, "direction":"lower", "tolerated_loss":3},
  "confirmed_design": true
}
```

The paired shape is `{"design":"paired", "first_column":"after", "second_column":"before"}`. The `equivalence` method takes `alpha`, `lower_margin`, and `upper_margin`; `cliffs_delta` and `hedges_g` take only the method name.

### Bootstrap intervals (A10)

Select **Matched pairs on the same row**, then choose the bootstrap method. Both methods estimate the ordinary mean of **first minus second**, in the original measurement units, and report a two-sided fixed-horizon confidence interval, not a p-value or equivalence decision. The cluster label must be distinct from both measurements, available in the active analysis scope, and complete. Use homogeneous text, integer or Boolean labels. Labels are exact: repeated labels put rows in the same cluster. A minimum of six observed clusters is a technical guard, not a statement about coverage. Neither method can prove independence or fix temporal dependence.

For the paired request shape above, send one of these `analysis` objects and set `confirmed_design` to `true`:

```json
{"method":"bca","confidence":0.95,"draws":999,"seed":42}
```

```json
{"method":"cluster_percentile","cluster_column":"site","confidence":0.95,"draws":999,"seed":42}
```

Confidence is strictly between 0 and 1; draws must be an integer from 100 to 5,000 and seed an integer from 0 to 4,294,967,295. The result reports the resampling unit and count, actual draws, seed, estimate and endpoints, and the quantile levels used. BCa also reports bias correction and acceleration. Repeating the request on the same ordered data and software versions with the same seed reproduces the draws. Degenerate intervals and quantiles beyond Monte Carlo resolution return 422 instead of misleading endpoints.

Both Workbench methods have a 10,000 active-row cap and a separate 12 million resampled-row work budget. For BCa, the budget includes `rows × draws + rows × (rows − 1)` for the bootstrap and generic delete-one jackknife. The whole-cluster estimate uses `largest cluster size × cluster count × draws`, the worst case even if some clusters are much smaller. Requests above either limit are rejected before resampling. These limits do not replace the 250,000-row cap for the other comparisons. For custom statistics or larger offline runs, use the general-purpose SDK with an appropriate resampling design.

## Studio 04 cluster-robust regression (A20)

Open **Studio 04 → Cluster-robust regression** after loading an active study. Select a numeric outcome, one to twelve numeric predictors, a predictor coefficient to test, and a distinct cluster membership column. Confirm whether the model includes an intercept, the null coefficient value, and the confidence level. This is fixed-horizon analysis of all active analysis rows, not prediction on a train/test split. It does not encode, impute, select variables, infer a causal effect, or trim missing observations. Cluster labels must be complete homogeneous text, integer or Boolean values; the Workbench does not infer dependence from a label. Use independent clusters with possible arbitrary dependence inside each, and justify the model before reviewing results.

| Method | Reported evidence |
| --- | --- |
| **CR1 · cluster-robust OLS** | The selected coefficient, CR1 standard error, a two-sided test of the chosen null with `t(G − 1)`, and a CR1 interval. Two clusters is the technical minimum. |
| **Restricted wild-cluster bootstrap** | Fits the chosen coefficient under the null, applies one Rademacher sign per whole cluster, refits/re-studentizes the contrast with CR1, and reports a separate two-sided bootstrap p-value and the conditional standard deviation of the null coefficient draws. Its reported interval is still CR1; it is not inverted from the bootstrap. Requires at least six clusters. Enumerating sign draws removes Monte Carlo error, not finite-cluster approximation error. |

Both methods disclose cluster size bounds and the largest cluster’s share of rows. Design leverage share is each cluster’s share of the trace of the OLS hat matrix. Coefficient partial leverage measures its share of the squared predictor after projecting out the other design columns. The **leverage-based effective cluster count** is the inverse sum of squared partial-leverage shares; it is descriptive, not a replacement for `G − 1` degrees of freedom. The result flags fewer than 30 clusters. Neither a cluster count above that threshold nor a small p-value makes a concentrated or unrepresentative design reliable. See [MacKinnon, Nielsen and Webb on cluster leverage](https://arxiv.org/abs/2205.03288).

Example `POST /api/workbench/s04/cluster-regression`:

```json
{
  "outcome_column": "recovery", "predictors": ["baseline", "exposure"],
  "cluster_column": "site", "coefficient_column": "exposure", "include_intercept": true,
  "null_value": 0.4, "confidence": 0.95, "confirmed_design": true,
  "analysis": {"method":"wild_cluster","draws":999,"seed":42}
}
```

Use `{"method":"cr1"}` to request CR1 alone. The wild method enumerates all signs at six to ten clusters; above ten it uses 100–5,000 requested draws, an unsigned 32-bit seed, and the plus-one p-value. The Workbench accepts at most 20,000 active rows and limits `actual draws × rows × (2 × design columns + 8)` to 60 million, counting the intercept when present. Requests above a cap, rank-deficient or effectively exact fits, and invalid designs fail rather than silently reducing the sample or replacing the method. The endpoint is owner-scoped, read-authorized, no-store and non-persistent; cookie-authenticated POSTs require CSRF. Before returning CR1 or wild-cluster results and diagnostics, it checks the active study scope, ordered row identities, outcome, all predictors, and cluster membership. A change to those inputs while the fit runs returns `409` with `Cache-Control: no-store` and no result; an edit confined to an unused cell does not invalidate the fit.

## Verification commands

```bash
python -m pytest -q tests/e2e/test_workbench_cluster_regression.py tests/unit/test_auc_evidence.py tests/e2e/test_workbench_heldout_auc.py tests/unit/test_mean_inference.py tests/unit/test_resampling_inference.py tests/unit/test_experiment_inference.py tests/e2e/test_workbench_experiments.py tests/e2e/test_workbench_mean_comparison.py
python audit/verify_mean_inference.py
python audit/verify_phase1_experiments.py
```

Independent checks use direct pair enumeration for swaps and DeLong tie kernels, explicit restricted/unrestricted OLS refits, statsmodels CR1 and TOST, SciPy BCa, rational stopping-path propagation, closed-form and finite beta-binomial sums, and a controlled few-cluster null diagnostic. SDK data validation and the transactional ledger are tested with deliberate misalignment, missing outcomes, concurrent retries, and reopening the database. No test claims universality beyond its design.

### Verification evidence for the SDK slice

- The full locked Python suite on the final installed wheel passed **1,291 tests**, compared to 1,260 after the first Phase 1 slice. Both had the same four environmental skips (two PyTorch, live Redis, and a staged installer). Ruff, mypy across 218 source files, dependency compatibility, and `git diff --check` passed.
- The final installed wheel passed all **54 focused tests** across mean inference, resampling, and experimentation. Rational stopping paths exercise both SPRT boundaries. Four Bernoulli confidence-sequence scenarios propagate survival probability across every prefix through 61 observations. SDK tests also verify the wild bootstrap's exact null coefficient spread against explicit enumeration, and include a seeded CUPED A/A variance-reduction check.
- The installed-wheel audit matched **400 statsmodels TOST**, **120 statsmodels CR1**, **40 SciPy BCa**, and **80 finite beta-binomial** reference cases. A separate diagnostic with eight unequal correlated clusters gave **28/240** false rejections at nominal 0.10 (predeclared 99.9% binomial reference: 10–40). That diagnostic is not a general coverage guarantee.
- A valid asymmetric Beta posterior initially failed adaptive integration near a quantile endpoint. Quadratic endpoint damping and numerically separated breakpoints fixed that failure; the exact and finite-sum checks were then rerun. An initial mutation pass exposed missing assertions for the DeLong confidence bound and cluster-bootstrap quantile level. The assertions now compare the bounds with independent references, and the final isolated gate killed all **30 selected mutants**. This SDK evidence is for the 30 selected mutations only, not an exhaustive mutation score.

### Verification evidence for the Studio 04 slice

- **61 focused Python tests** passed, including real FastAPI auth and role gates, cross-subject and cross-tenant denials, cookie CSRF, persistence with a fresh app, immutable retries under concurrent requests, prior-SDK ledger migration, and fail-closed behavior for a changed key or damaged database.
- **68 Chromium workflows** passed against the installed wheel. The new workflow registers a design without an uploaded dataset, assigns and records a unit, compares complete two-arm data, and reopens the ledger after a page reload. A repeat production SPA build matched the installed assets byte for byte.
- The same **640 independent statistical reference cases** were rerun against the installed wheel. Ruff, mypy across 219 source files, dependency compatibility, and whitespace checks passed.
- The full Python suite on the installed wheel passed **1,298 tests**, seven more than the verified SDK baseline. The same four environmental skips remained (two PyTorch, live Redis, staged installer), with 175 warnings. The tested wheel SHA-256 was `7223b39041b32b13e7f949e527804a0c04ae9b5e7650f86e1599ce32cd50b15f`.

### Targeted mutation gate (C2)

On Linux/Python 3.12, install the optional developer lock together with the normal CI locks. The mutation tooling is not a runtime dependency or an installer tier.

```bash
python -m pip install --require-hashes -r requirements.lock -r requirements-build.lock -r locks/dev.lock -r audit/phase1-mutation.lock
PYTHONPATH=src python -m pytest -q tests/unit/test_phase1_mutation_gate.py
python audit/check_phase1_mutations.py --report phase1-mutations.json
# With uv: regenerate or verify the separate lock against the normal CI pins.
python scripts/build_locks.py --check --only mutation,dev
```

The workflow is configured for relevant pull requests targeting `main`, manual dispatch, and Mondays at 07:25 UTC. It runs only explicitly selected unit test files and publishes a versioned JSON artifact. Report v3 preserves raw statuses for required kills in `targets`. `reviews` now records the decision, verdict, and expected/observed patch fingerprints for **every** target, including the original 30 statistical targets. The fingerprint format, `mutmut-function-context-v1`, hashes the source path, function-relative hunk offsets, context and edits; it excludes the tool’s status header. The review manifest is `audit/phase1-mutation-review.json`. An independent inventory hash binds the selected IDs and their decisions so a deleted or substituted manifest row cannot silently narrow the campaign.

The gate requires every non-equivalent target to be killed **and** its generated patch to match the reviewed fingerprint. An approved equivalent must still run and survive, and its patch and source-scope fingerprints must match. Equivalents are reported separately and never count as kills. Survival on a required mutant, timeout, missing results, patch drift, a contradiction of an equivalence review, and tooling failure are distinct non-passing outcomes. If an ID or patch changes, inspect `mutmut show <id>` in an isolated run and re-check the rationale against the supported contracts before updating the manifest. An intentional addition, removal or decision change also requires explicit review of the inventory hash. Do not swap in unreviewed IDs just to make the gate pass. The gate covers a reviewed set; it does not publish an overall mutation score.

Hosted runs publish a short mutation job summary and a file-anchored check annotation titled **Phase 1 mutation evidence**. They include the gate verdict, required kill and equivalent counts, the panel inventory fingerprint, and the SHA-256 of the exact JSON report bytes. This lets reviewers read the outcome even where artifact downloads are blocked. The annotation is also available via the check-run annotations API; the Actions job's `check_run_url` identifies the check run. The JSON digest is for `phase1-mutations.json`, not GitHub's enclosing ZIP. Use the full `phase1-mutations` artifact to inspect individual patch fingerprints or campaign diagnostics. A failed or incomplete campaign does not get a passing annotation. If evidence cannot be appended to the job summary, the workflow step fails and still preserves the JSON report when it was written.

The reviewed panel includes **121 required kills** and **2 reviewed equivalents**. Thirteen required mutants exercise the checkout-only recovery script: expected archive checksums, canonical UTC receipts, outcome linkage, CUPED clocks and caps, sequential monitoring plan constraints, and opt-in verification and restore. Mutmut copies only the operator script alongside the SDK for this campaign; it does not add it to the installed wheel. The standalone `python -I -S` CLI tests run in the normal suite rather than under mutation instrumentation, which relies on third-party trampoline code.

**Initial C2 verification (30-target gate):** the workflow's hash-checked pip install succeeded in a fresh environment, and all **30 selected mutants** were killed. In a disposable copy, replacing the resampling tests with a call that did not check the cluster-bootstrap result made the selected quantile mutant survive; the real gate reported `survived` and exited 1. Both JSON reports were checked independently. The full set of **73 focused Python tests**, **68 packaged Chromium workflows**, **16 live workflows with CI's two-worker selection**, and **640 independent numerical reference cases** passed. The live Redis rate-limiter checks passed separately (**13 tests**), and the mutation lock and tooling are absent from the runtime wheel. Both changed workflow definitions passed `actionlint`; this is local verification, not a scheduled GitHub-hosted run.

The final installed-wheel Python regression passed **1,310 tests** (12 more than the Studio 04 baseline), with four environmental skips and 175 warnings. The Redis skip was covered separately against a live Redis 7.4.2 server; the other skips require PyTorch (two tests) or a staged installer payload. Tested wheel SHA-256: `6b5a4162cbd7e256a1a5a18095def470d4da1d126cacd78ced89477193aeed86`.

### Verification evidence for the sequential monitoring slice

- **88 focused Python tests** passed. The new tests include a mathematical oracle for the confidence sequence, an exact simple-probability SPRT oracle, 45 generated assignment-prefix cases, owner isolation, concurrent preregistration conflicts, legacy-DB read compatibility, and fail-closed malformed-plan handling. In a disposable copy that skipped missing outcomes, both the generated-prefix test and the authenticated API check failed as intended.
- **70 Chromium workflows** passed on the final installed wheel, including both sequential registration and replay workflows. The report now displays SPRT probabilities without rounding them into potentially indistinguishable values. The first packaging check caught stale hashed assets from an earlier incremental build; a clean-tree wheel rebuild and repeat SPA build proved byte-for-byte asset parity.
- The **640 independent statistical reference cases** and **30 selected mutations** passed again. A separate 100,003-observation storage exercise used exactly the registered 100,000 observations. Ruff, mypy (220 source files), dependency compatibility, installed SDK resources, and whitespace checks passed.
- The final installed-wheel regression passed **1,326 tests** with live Redis, three environmental skips (two PyTorch tests and a staged installer check), and 175 warnings. This adds 15 new tests and verifies the previously skipped live Redis test in the full run. Tested wheel SHA-256: `aae2ed9f5a7847dc375de773b94460af1184828caea143962560d145d2c450e4`.

### Verification evidence for the fixed-horizon comparisons slice

- **40 focused Python tests** passed on the installed wheel, including 17 new workbench cases. Independent checks covered both TOST component p-values and confidence intervals, direction-specific non-inferiority bounds, exact-gamma Hedges’ g and pair-enumerated Cliff’s delta. Integration cases exercised authenticated scope, CSRF, exclusions, read-only state, nonfinite and missing values, and exact 64-bit integer ordering. A deliberately reversed Cliff’s delta at the API boundary was caught by the test.
- **71 Chromium workflows** passed on the installed wheel, including the new Studio 04 comparison and stale-result regression. The **19-workflow** live CI selection also passed with two workers. The initial browser check located a select by combined label text; the retest used its exact accessible combobox name. A repeat SPA build matched the wheel assets byte for byte.
- The **640 independent statistical reference cases** and **30 selected mutants** passed again. A capacity probe analyzed 250,000 active rows exactly and rejected 250,001 before analysis. Ruff, mypy (221 source files), dependency compatibility, CI workflow lint, installed SDK resources, and diff checks passed.
- The final installed-wheel regression passed **1,343 tests** with live Redis, 17 more than the sequential-monitoring slice. The same three environmental skips remained (two PyTorch tests and a staged installer check), with 175 warnings. Tested wheel SHA-256: `23d81af7bc9c20e6925ad2269f65796e1eb8fb13eb5d2890d8469f209eb26d1c`.

### Verification evidence for the bootstrap interval slice (A10)

- **110 focused Python tests** passed on the installed wheel, including 17 new A10 cases. The authenticated API matched SciPy's seeded BCa endpoints and an independent seeded whole-cluster sums/counts calculation with interleaved, unequal clusters. The tests cover large integers, missing or restricted labels, degeneration, Monte Carlo resolution, and budget boundaries. Both new methods failed on the previous wheel as expected. A disposable change that incorrectly gave each cluster equal weight failed the interval oracle. An additional 80 seeded Workbench probes (40 of each interval) matched the independent references.
- Capacity checks with 999 BCa draws accepted 3,000 rows and rejected 3,001 on the work limit, including the jackknife. Whole-cluster bootstrap accepted 10,000 singleton clusters at 1,200 draws and rejected 1,201 draws at the same size; 10,001 active rows were rejected even at 100 draws. No request silently reduced its rows or draws.
- **72 Chromium workflows**, including the new bootstrap workflow, passed against the installed wheel. The **20-workflow** live CI selection also passed with two workers. A repeat production build matched the installed assets byte for byte.
- The existing **640 independent statistical reference cases** and **30 selected mutations** passed again. Repository Ruff, mypy (221 source files), dependency compatibility, installed SDK resources, workflow lint, and diff checks passed.
- The full installed-wheel suite passed **1,360 tests** with Redis 7.4.2 live, three environmental skips (two PyTorch checks and one staged installer check), and 177 warnings. Tested wheel SHA-256: `ab5c543a2606cc80943fa14222bd176542e598a638c3f54c29ea45c902b5b25d`. GitHub-hosted verification and rollout were not run.


### Verification evidence for the held-out model comparison slice (A7)

- **92 focused Python tests** passed against the installed wheel, including 30 new A7 tests. Real training exercised the native internal split, audited stratified Split Lock, and rejection of a chronological test partition. Additional tests checked class-column alignment, split provenance, ownership, CSRF, data and model changes, an in-flight result, no archive persistence, and opt-in evidence capture. An asynchronous training probe published only aggregate API evidence to the owning session.
- **100 additional Workbench reference cases** matched: 25 exact swap enumerations, 25 seeded plus-one Monte Carlo tests, and 50 DeLong placement-covariance checks. The swap oracle used direct pair counts and cross-checked point AUCs against scikit-learn. Disposable changes to use the wrong class probability column or skip the holdout-content check each failed the corresponding test.
- The work-limit probe used all 10,000 rows and all 571 allowed draws; 572 draws were refused at that size, and a 10,001-row holdout was refused before scoring.
- **73 Chromium workflows** and the **21-workflow** two-worker live CI selection passed. The new workflow trained a real model, ran both analyses, and removed the result after a predictor exclusion. The initial browser locator assumed the panel closed on studio navigation; the corrected test verifies that the live panel stays open and refreshes its evidence. Repeated SPA builds matched the packaged assets byte for byte.
- The **640 existing independent statistical reference cases** and **30 selected mutations** passed on the release source/install. Ruff, mypy (223 source files), dependency compatibility, installed SDK resources, OpenAPI, workflow lint, and diff checks passed.
- The full installed-wheel regression passed **1,390 tests** with Redis 7.4.2 live, three environmental skips (two PyTorch checks and one staged installer check), and 180 warnings. Tested wheel SHA-256: `72b153ca7510fd7f9978d16cd90e15d314eb27596f73b2b8456ca704ae870ee4`. GitHub-hosted verification and deployment were not run.

### Verification evidence for the cluster regression slice (A20)

- **101 focused Python tests** passed on the installed wheel; 33 were new A20 cases. Independent references used statsmodels CR1, explicit hat diagonals and partialling-out for leverage, and restricted/unrestricted OLS refits for both exact and seeded Monte Carlo wild inference. The tests exercised both coefficient positions, intercept choices, nonzero nulls, confidentiality, CSRF, excluded columns, degeneracy, and rejection of in-flight results after a study change. The initial mixed-label fixture needed object dtype to represent its deliberately heterogeneous data under pandas; the corrected suite passed.
- **48 additional Workbench reference cases** matched (24 CR1 with leverage, 12 exact wild-cluster, 12 Monte Carlo wild-cluster). Deliberately using unrestricted residuals broke the wild-test oracles; using the wrong QR column broke the leverage oracles. A capacity probe used all 20,000 rows and 214 draws and refused 215 draws at that design size. A 20,001-row study was refused before fitting.
- **74 Chromium workflows** and the **22-workflow** two-worker live CI selection passed against the release wheel. The new workflow distinguishes the two p-values, retains CR1 interval labeling, and clears a stale result when a predictor is excluded. Repeated SPA builds matched packaged assets byte for byte.
- The existing **640 independent reference cases** and **30 selected mutants** passed again. Ruff, mypy (225 source files), dependency compatibility, installed SDK resources, OpenAPI, workflow lint, and diff checks passed.
- The full installed-wheel regression passed **1,423 tests** with Redis 7.4.2 live, three environmental skips (two PyTorch checks and one staged installer check), and 180 warnings. Tested wheel SHA-256: `c61f561104e471b4382b382adc148d72b1ca87c5ad6ced201bb1b4a8c4363f92`. GitHub-hosted verification and deployment were not run.

### Verification evidence for fixed-horizon CUPED (A8 / A9 / B6)

- The installed-wheel focused suite passed **95 tests**, including **34 new** API and ledger tests. Sixty generated cases independently checked the historical slope with an OLS solve and the adjusted Welch results with SciPy, including affine covariate encodings and reversed contrast order. Ledger checks exercised racing registrations and assignments, equal and regressing server-clock times, transactional rollback, legacy designs, restart persistence, CSRF and owner/scope isolation, and corruption rejection. Disposable controls caught an inverted adjustment slope, accepting equal measurement and assignment timestamps, and exposing success totals before the horizon.
- The independent probe `python audit/verify_workbench_cuped.py --ledger-cap`, run against the installed wheel, checked **400** null trials (19 intervals missed zero, adjusted/raw empirical contrast variance ratio **0.5331** for this simulated data). It also verified a 2,000-pair historical fit and a complete 10,000-unit ledger: 9,999 outcomes did not release inference, and the 10,001st assignment was refused. The existing **640 independent statistical reference cases** and **30 selected mutations** also passed; the latter are not an exhaustive mutation score.
- The rebuilt SPA in the installed wheel matched a separate frontend build. All **75 packaged Chromium workflows**, including **23** with the live CI test selection, passed. The CUPED browser workflow checks the registration form, assignment rejection before capture, receipt order and immutability, incomplete-outcome withholding, and clearing/reloading a saved analysis. Ruff, mypy, installed OpenAPI and packaging checks, and workflow lint passed. These are local results, not a hosted CI or deployment verification.
- The first whole-program run found the repository's typed-error rule in the new cutoff validator. After the fix, a fresh wheel (`884974ca87f5fa0b3e63b94a40ee98843aa42c8cdf5d97428f0632d55c678e7e`) passed the complete Python suite with live Redis: **1,457 passed, 3 environment skips** (two missing optional PyTorch checks and the unstaged installer payload), 180 warnings. The focused, numerical, browser, and mutation checks were repeated on the corrected release.

### Verification evidence for the expanded statistical property and mutation gate (C1 / C2)

- Four seeded Hypothesis properties run **170 generated cases**: SciPy BCa and affine-unit checks, an independent count-weighted cluster bootstrap replay, a separately encoded HMAC assignment oracle, and SciPy Pearson SRM under reordered labels and scaled counts. Fixed cases force the otherwise extremely rare HMAC rejection boundary, probe exact allocation cutpoints, and verify complete clusters are delivered in original within-cluster record order to an order-sensitive statistic. CUPED provenance and numerical properties also participate in the mutation gate.
- The first wider run exposed a surviving mutation that removed stable cluster ordering; the exact ordered-row oracle kills it. The first combined gate also reported two timeouts. Explicit TOST and DeLong failure examples now exercise those changes without relying on Hypothesis shrinking, and the worker timeout floor includes test startup overhead. Real negative controls produced a surviving order mutation and a timed-out routing mutation in disposable isolated runs; both exited 1 and retained distinct statuses in their JSON artifacts.
- The final reviewed panel required **45 kills** and confirmed **2 equivalents** separately: removing `int.from_bytes`’ explicit big-endian argument on Python 3.12+, and removing `strict=True` from the SRM zip over two vectors built from the same immutable arm list. The required panel includes the original 30 and 15 new row-order, tie, assignment, SRM and CUPED changes. The equivalent classifications are pinned to the reviewed patch and source, not inferred from survival. The local result is not an exhaustive mutation score.
- The dependency-only CI rehearsal passed after fixing the workflow’s preflight import path. Hash-checked installation resolved all 117 locked packages, the 24 gate self-tests passed, and the isolated mutation campaign produced byte-identical JSON reports with and without an installed SDK. Both workflow lint and lock-regeneration checks passed.
- The installed wheel (`c884cf98d256da3a843f7fac9e1b3b1cc87550477e34cf44c261b76a243863a3`) passed **1,484 Python tests** with live Redis, **3 environment skips** (two optional PyTorch cases and one unstaged installer check), and 180 warnings. The **106 focused tests**, **640 existing numerical references**, and **400 CUPED null trials** passed. All **75 packaged Chromium workflows**, including the **23** selected by CI, passed on the byte-identical runtime payload. The wheel contains neither the mutation tool nor its review and test files. Ruff, mypy, installed SDK resources, and whitespace checks passed. No hosted workflow or deployment was run.

### Patch-bound statistical and fixed-horizon CUPED panel (C1 / C2 follow-up)

- The panel now requires **55 kills** and separately adjudicates the same **2 equivalents**. Ten new CUPED mutations cover independent cohort validation, eligibility of binary integer outcomes, the inclusive historical row cap, raw-contrast direction, Welch interval scaling and endpoints, and the two-sided p-value multiplier.
- The cohort counterexamples keep both arms large enough to estimate even when a bad row is silently dropped. This prevents a downstream sample-size error from appearing to prove that cohort validation held. The numerical oracle fits OLS independently, calls SciPy’s Welch test, and checks the raw contrast, adjusted contrast, degrees of freedom, interval and p-value; an explicit reproducible case detects numerical mutations without relying on shrinking.
- In the dependency-only environment, all **30 gate self-tests** passed, and the real campaign recorded **55/55 required kills** and **2/2 reviewed equivalents**, with all 57 observed patch hashes matching their reviews. In a disposable negative run, removing the historical Boolean counterexample let its CUPED mutant survive, while replacing one original target’s expected digest with a wrong hash rejected its reported kill. Report v3 distinguished both reasons and the gate exited 1.
- The installed wheel’s **263 archive members** were byte-for-byte identical to the preceding release. The **175 focused tests**, **640 independent numerical reference comparisons**, **400 CUPED null trials** and **10,000-unit cap rehearsal** passed, along with **75 packaged Chromium workflows**, including **23** rerun using the live CI selection. The complete installed-wheel suite passed **1,513 Python tests** with live Redis, **3 environment skips** (two optional PyTorch checks and one unstaged Windows installer check), and 180 warnings. Hosted CI and deployment were not exercised.

### Sequential monitoring and ledger-prefix mutation panel (C1 / C2 follow-up)

- The selected panel now requires **68 kills** and separately checks the same **2 reviewed equivalents**. The 13 additions target inclusive SPRT crossings, returned terminal decisions, the signed likelihood contribution of failures, exact registration bounds, strict trial-limit types, and missing/accepting/capped ledger-prefix states.
- An exact rational likelihood-product oracle checks **100 seeded streams** in both hypothesis directions, plus fixed cases. Two exact-boundary tests supply an iterator that fails if consumed once more. A separate in-memory availability model checks **36 generated ledger schedules** and a fixed counterexample against SQLite at each committed step: assignment time runs backward, receipt order is permuted, and a second arm and experiment share the database. Checks cover a committed zero, a gap before a later receipt, and outcomes beyond the cap.
- The dependency-only rehearsal passed **48 gate and sequential test cases** and recorded **68/68 required kills** and **2/2 reviewed equivalents**; the previous 57 review records were unchanged. A separate check hashed all 13 new raw diffs. Five disposable regressions were rejected: skipping gaps with an inner join, reading assignments in reverse, extending the registered cap, reading the wrong arm, and consuming outcomes after the first SPRT crossing.
- The rebuilt wheel’s **263 runtime archive members** were byte-identical to the prior release. The **193 focused Python tests**, **640 independent numerical comparisons**, **400 CUPED null trials**, and the **10,000-unit CUPED cap rehearsal** all passed. All **75 packaged Chromium workflows** passed, including a separate rerun of the **23 selected by CI**. The complete installed-wheel suite passed **1,531 tests** with live Redis and the same **3 environment skips** (two optional PyTorch checks and the unstaged Windows installer). Hosted CI and deployment were not run.

### Verification evidence for local experiment ledger recovery

- The focused installed-wheel suite passed **74 tests**, including **18 new** recovery tests. A live WAL test held an uncommitted transaction open while the backup captured an earlier committed outcome. Additional tests refused invalid databases, foreign-key faults, ambiguous destination state, symlinks, and unsafe directory modes; they verified lock deadlines, publication races, and the diagnostic for a durability failure after publication.
- An isolated Workbench reopened a restored ledger with the original owner and assignment key. CUPED and sequential state matched the source, existing assignments replayed unchanged, completing a CUPED outcome modified only the restored copy, and a wrong key did not write to it. Different owners and tenants could not open the restored experiments. No production keys or data were used.
- A separate CLI probe round-tripped a database over 14 MB with 8 KiB pages, checked all 1,800 synthetic payloads and 24 ledger events, verified `0600` output permissions and a no-clobber restore retry, and compared the original database bytes before and after. Three disposable regressions demonstrated that the tests caught replacing the backup API with a raw file copy, non-exclusive publication, and skipping the final directory sync.
- The rebuilt wheel (`0a34e72cada3ac0b71c32d2470d07b9dfda4ae74e5400f314fb49e1dfd337080`) passed **1,502 Python tests** with live Redis, **3 environment skips**, and 180 warnings. All **75** packaged Chromium workflows and the **23** live CI-selected workflows passed. The **640** existing reference comparisons, **400** CUPED null trials, and **45 required mutation kills / 2 reviewed equivalents** passed. All 18 recovery checks also passed using a separate SQLite 3.51.1 binding; that compatibility probe is not a production SQLite version recommendation. The runtime wheel payload was identical to the prior release; the operator tool remains checkout-only. Ruff, mypy and whitespace checks passed. These are local results; production storage and hosted operations were not exercised.

### Read-only archive verification and checksum-gated restore

- The recovery suite exercises exact byte receipts, malformed or mismatched digests, valid digests for invalid SQLite structures, path replacement and sidecar creation during checks, and locking against a separate SQLite writer process. The first run showed that a read-only SQLite connection could still create WAL sidecars while rejecting a WAL-mode file. The tool now checks the header before opening SQLite; verify and restore reject such inputs without creating files in the archive directory.
- Five disposable regressions demonstrated that the tests reject bypassing the digest, omitting structural verification, dropping the read lock, skipping the post-read check, and opening WAL inputs before looking at the header. All **39 recovery tests** passed on SQLite **3.40.1** and the alternate **3.51.1** binding. An isolated CLI rehearsal matched `sha256sum` on a snapshot larger than **14 MB**, recovered **1,800 synthetic payloads and 48 ledger events**, and refused to publish a modified archive that still passed SQLite integrity checks.
- The **214 focused Python tests**, **640 statistical reference comparisons**, **400 CUPED null trials**, and **10,000-unit cap rehearsal** passed. The selected mutation report was byte-for-byte identical to the prior **68 required kills / 2 reviewed equivalents** result. All **75 packaged Chromium workflows**, including the **23 live CI-selected workflows**, passed against an identical wheel payload; the checkout-only recovery tool is not part of the runtime wheel.
- The final whole-program run passed **1,552 Python tests** with live Redis, **3 environment skips** (two optional PyTorch checks and one unstaged Windows installer check), and 180 warnings. No hosted CI, production storage, retention policy, or cutover was exercised.


### Bayesian A/B exact decision-region verification

- An exact rational polynomial oracle evaluates both practical win regions, the probability inside the margin, both regrets, and signed expected lift for **64 seeded posterior cases** and four fixed asymmetric cases. It integrates the layer-cake relation `P(X < t < Y)` for regret rather than using the SDK’s truncated-moment formula, and evaluates the posterior CDF at both reported marginal limits. Fixed fault-injection cases verify that either overlapping win mass or an inconsistent regret difference independently fails closed.
- The selected panel adds 11 patch-bound changes covering posterior updating, equal-tail coverage, decision thresholds, raw regret, margin validation, lift orientation, and numerical consistency. This does not change the inference runtime or its statistical assumptions.
- The dependency-only run passed **43 gate and Bayesian test cases**, and the real campaign recorded **79/79 required kills** and **2/2 reviewed equivalents**. All 70 prior review outcomes and fingerprints were unchanged. Four disposable regressions were rejected: ignoring the margin, shifting one credible-interval tail, changing the regret weight, and letting either of two independently invalid numerical results through.
- A separate installed-wheel probe matched **65 closed-form Jeffreys-versus-uniform cases** and passed **512 wide-domain invariant checks** across noninteger priors and large counts. These diagnostics are not an exact quadrature guarantee at every supported parameter value. The **226 focused tests**, **640 existing numerical comparisons**, **400 CUPED null trials**, and **10,000-unit cap rehearsal** also passed. All **75 packaged Chromium workflows** passed, including a rerun of the **23 CI-selected workflows**. The wheel's 263 archive members were byte-identical to the preceding release.
- The final installed-wheel regression passed **1,564 Python tests** with live Redis, **3 environment skips** (two optional PyTorch checks and the unstaged Windows installer), and 180 warnings. Hosted CI and production cutover were not exercised.


### Workbench holdout provenance verification

- Studio 04 now binds the raw scored source cohort separately from the prepared model-input cohort. It selects source cells in the actual scoring order (including a valid row at active position zero) and rejects untraceable or ambiguous rows. Rechecking the binding on both sides of calculation prevents a stale response even when only the underlying source changed and the prepared test data still looks current.
- The gate adds eight patch-reviewed Workbench variants covering audited split eligibility, source-row identity, score/holdout alignment, active model replacement, and both cohort fingerprints. A unit oracle independently counts concordant and tied score pairs, and HTTP checks require a no-store conflict without a result body for a source edit before or during calculation.
- The old runtime returned HTTP 200 in both raw-edit regression cases. The corrected runtime returned 409 with no numerical result. A separate concurrent-request rehearsal reproduced this for DeLong and paired swaps while a writer changed the raw cohort under the study lock. Three deliberate regressions were rejected: omitting the post-calculation check, ignoring an obsolete request ID, and accepting duplicates across the split.
- The dependency-only rehearsal passed **50 gate and Workbench unit cases** and recorded **87/87 required kills** and **2/2 reviewed equivalents**. All 81 previous report records were unchanged; the eight new raw patch hashes matched independently. **276 focused Python tests**, **640 independent numerical references**, **400 CUPED null trials**, and the **10,000-unit cap rehearsal** passed. The installed wheel passed **75 packaged Chromium workflows**, including a separate rerun of the **23 CI-selected workflows**.
- The final rebuilt wheel (`fc7e37694d8b055cc1e76da699bed73bdced1e0186aafa059bb9820ee9869199`) passed **1,584 Python tests** with live Redis, **3 environment skips** (two optional PyTorch checks and the unstaged Windows installer), and 180 warnings. Only the AUC API module and wheel integrity record differed from the prior wheel. Hosted CI and production rollout were not run.

### Fixed-horizon and cluster-regression cohort publication verification

- The original mean-comparison and cluster-regression routes returned HTTP 200 in **19 stale-result reproductions**. The new checks cover Cliff’s delta, Hedges’ g, TOST, non-inferiority, paired BCa, whole-cluster percentile, CR1, and restricted wild-cluster bootstrap. The authenticated API tests distinguish in-place edits from replacement of the study and verify that a separate writer can acquire the study lock during resampling; the calculations do not hold that lock. Changed inputs reject publication without a result. Unused cells and measurements outside the selected groups do not invalidate an otherwise unchanged calculation. A separate negative control removed the exact ordered-index check: both the unit test and authenticated API test caught stale publication when an object-typed row ID changed from an integer to the same text, a case that pandas’ row hash alone cannot distinguish.
- The guard was exercised at the Workbench limits: **250,000** rows for group comparisons, **20,000** rows with all **13** numeric regression columns, and **10,000** matched rows for bootstrap. A change to the final participating row was detected in each case. Measurements and membership vectors are checked within the process and do not create a durable or cross-worker study snapshot.
- The corrected gate preflight passed **60 tests**. The isolated, hash-locked campaign recorded **95/95 required kills** and **2/2 reviewed equivalents**. The eight new patches exercise membership and row-mask capture, scope, row-count and ordered row-identity conflicts, and rejection of a mismatched or invalid cohort. The eight raw patch hashes matched independently and all **89** prior report records were unchanged.
- On the installed wheel, **377 focused Python tests**, **640 independent numerical reference cases**, the **240-trial wild-cluster null diagnostic** (28 rejections within the reference range of 10–40), and the **400-trial CUPED diagnostic and 10,000-unit cap rehearsal** passed. All **75 packaged Chromium workflows** passed, plus a separate rerun of the **23 CI-selected workflows**. No frontend payload changed.
- The final rebuilt wheel (`e82c68b1e9bd9318345d274d79774015060f962e7b38138bf1612e7bc52fdbb6`) passed the full local Python suite with live Redis: **1,618 passed, 3 environment skips** (two optional PyTorch cases and the unstaged Windows installer), 180 warnings. Only the three fixed-horizon Studio 04 API modules and wheel integrity record differed from the preceding wheel. The final mutation inventory and patches were also verified separately against the same runtime. Ruff, mypy, and `actionlint` passed. GitHub-hosted CI and production restore or deployment were not run.

### Experiment receipt and report publication verification

- The old summary returned HTTP 200 for swapped-arm outcomes, an orphaned outcome, an outcome whose stored time preceded assignment, and an undeclared arm. The new summary and Bayesian paths withheld aggregates in all four fixtures. Swapping both outcome arms preserved the apparent arm sizes, so comparing denominators alone did not catch the error. A second verification pass detected malformed time strings, impossible dates, `24:00`, and year zero that a simple lexical comparison could miss; the final query retains full microsecond precision and accepts the supported UTC calendar boundaries.
- An independent unit-level oracle checked **36 generated event schedules**, with other experiments in the same owner ledger and retries kept separate. A WAL writer committed an outcome between the reader’s plan and count queries; the in-flight read stayed on its original committed view. A live Bayesian request kept its analyzed denominators when a later assignment committed during calculation, while a subsequent request correctly rejected the newly incomplete cohort.
- **Seven deliberate negative controls** removed receipt predicates or the shared read transaction and were rejected. The alternate SQLite **3.51.1** binding passed **103 receipt, Workbench, and recovery tests**. A separate SQLite **3.40.1** rehearsal matched the exact aggregates for **100,000 assignments and 90,000 outcomes**, used the indexed receipt join, and detected a damaged final receipt. This is a read-time consistency check, not authentication of a privileged database edit or a replacement for offline restore verification.
- The isolated preflight passed **54 cases**. The hash-locked gate killed **101/101 required mutants** and confirmed **2/2 reviewed equivalents**. All **97** earlier result records were unchanged, and the six new raw patch hashes matched independently.
- The final installed wheel passed **402 focused tests**, **640 independent numerical references**, and the wild-cluster and CUPED simulations and cap checks. A browser test in the unchanged AutoML workflow timed out on the first pass. It passed on its own, then all **75 packaged Chromium workflows** and a separate run of the **23 CI-selected workflows** passed without changing code or timeouts.
- The final rebuilt wheel (`b199860264952be04603e3ab778ccdc8e56d036a0cd0010ea848c93186ec34d8`) passed the full local Python suite with live Redis: **1,643 passed, 3 environment skips** (two optional PyTorch checks and an unstaged Windows installer), 623 warnings. The 443 warnings above the previous run were emitted by scikit-learn's thread-configuration warning in the unchanged REST runtime-seed tests. The isolated suite rerun passed all eight tests on both wheels with seven warnings each and did not reproduce the burst. Only the three experiment modules and wheel integrity record differed from the prior wheel. Ruff, mypy, workflow lint, and whitespace checks passed. GitHub-hosted CI and production rollout were not run.

### Sequential and adjusted CUPED receipt publication verification

- The previous implementation failed **12 unit reproductions** and returned HTTP 200 in **three authenticated report reproductions**. The new sequential reader distinguishes a missing receipt from a stored invalid one, preserves committed zeros, and validates the assignment and outcome clocks, arm, and append order only in the monitored scope up to the first gap or cap. A CUPED reader checks the ledger counts and receipt links even while it is waiting; it does not use or release covariate values until completion. Complete CUPED rows additionally require canonical covariate clocks.
- Isolated recovery still reproduced the healthy monitoring and CUPED responses, preserved keyed assignment replay, and completed the pending cohort. The same reports withheld evidence after deliberate logical damage to the isolated restored copy; the original remained unchanged. Five disposable changes that skipped arm, sequence, clock, absent-receipt distinction, or partial CUPED validation were all caught.
- **141 receipt, monitoring, CUPED, and recovery tests** passed on both SQLite **3.40.1** and alternate **3.51.1**. A separate **100,000-trial** rehearsal accepted the healthy bounded prefix despite a damaged post-cap outcome, then rejected damage to the final in-cap outcome. The packaged browser passed all **75 Chromium workflows** and a separate run of the **23 CI-selected workflows**.
- The mutation preflight passed **69 cases**. The pinned campaign killed **108/108 required mutants** and confirmed **2/2 reviewed equivalents**. Three existing prefix decisions were re-reviewed and repinned at their new offsets after receipt validation was added; 100 prior report records were unchanged and the seven added mutations were killed. The separately checked raw patch hashes matched. The final wheel also passed **419 focused tests**, **640 numerical references**, and the independent wild-cluster and CUPED checks.
- The final installed wheel (`e2bcdbbb75f051302cfe1b4701232c64cfba50c1440644990550cc32834382dc`) passed the full local Python suite with live Redis: **1,660 passed, 3 environment skips** (two optional PyTorch checks and the unstaged Windows installer), 180 warnings. Only the ledger module and wheel integrity record changed from the preceding experiment-receipt wheel. Ruff, mypy, workflow lint, and whitespace checks passed. GitHub-hosted CI and production rollout were not run.
