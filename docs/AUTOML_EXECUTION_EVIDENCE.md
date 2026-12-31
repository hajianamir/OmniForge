# Native AutoML execution evidence

Native AutoML distinguishes the candidate identifier from the implementation
that fitted its predictions. These fields are additive and retain existing
candidate identifiers, scores and partition semantics.

## Scheduling contract

`AutoMLPipelineSearch.time_budget_seconds` must be finite and positive. It is a
**soft scheduling budget**, measured from entry to `fit`, including preparation.
Candidate screening, diagnostic cross-validation, tuning and optional deep
learning retain their existing allocation thresholds. An ensemble is no longer
started once this budget has expired.

An in-flight fit can exceed its allocation. Final champion refitting, independent
holdout evaluation, baseline comparisons and equation generation still complete.
The budget is not a wall-clock deadline or a cancellation guarantee. Cancellation
of already executing estimator work requires a separate worker/process contract.

`AutoMLResult.metadata["evaluation"]`, also forwarded as
`MultiBackendAutoMLResult.extra["evaluation"]` and Studio 06 response
`metadata.evaluation`, contains:

| Field | Meaning |
|---|---|
| `time_budget.seconds` | Requested scheduling budget |
| `time_budget.mode` | `soft_scheduling` |
| `time_budget.clock_start` | `fit_entry` |
| `time_budget.interrupts_inflight_fit` | `false` |
| `time_budget.includes_final_refit_and_evaluation` | `false` |
| `time_budget.scheduling_elapsed_seconds` | Preparation plus search duration |
| `time_budget.scheduling_overrun_seconds` | Nonnegative excess over the requested budget at selection freeze |
| `timing.preparation_seconds` | Input validation, partitioning and predictor preparation |
| `timing.search_seconds` | Mandatory validation baselines, screening, diagnostic CV, tuning, optional deep fits and ensemble selection |
| `timing.champion_refit_seconds` | Selection bookkeeping, development/holdout assembly and champion refit |
| `timing.holdout_evaluation_seconds` | Champion predictions, independently fitted reference baselines and paired comparison evidence |
| `timing.reporting_seconds` | Equations, leaderboard enrichment, carbon-tracker closure and Pareto computation |
| `timing.total_seconds` | Sum of the five non-overlapping phases, before final result construction |

Durations use a monotonic performance clock and retain full precision. The
existing `elapsed_seconds` is the rounded native total. The enclosing HTTP call
also performs preprocessing, state publication and serialization, so its latency
can exceed that total. Specialized and external AutoML backends do not acquire
this native timing contract automatically.

## Fitted implementation identity

Each native leaderboard row includes `execution`; the selected, refitted model
also has `metadata.evaluation.champion_execution`. Both contain:

- `requested_algorithm`: the classical algorithm identifier, or null for other wrappers.
- `framework`: the fitted model's framework value.
- `estimator_class`: the fitted estimator's qualified Python class when exposed
  by the wrapper, otherwise the qualified model-wrapper class.
- `used_fallback` and `fallback_reason`: whether an optional classical package
  was unavailable and a substitute estimator actually ran.
- `members`: recursive execution details for a voting ensemble. Its fallback
  flag is true if any member used the described substitution.

For example, an unavailable LightGBM package preserves candidate identifier
`lightgbm`, while reporting `scikit-learn(hgb_fallback)` and the actual
`HistGradientBoostingRegressor` or classifier class. No exception text, local
paths or input records are included in this evidence. A NumPy implementation of
a deep architecture reports its own framework; it is not certified as PyTorch.

These are observations from the trusted executing process, not independent
attestations. The AutoML backend's top-level fallback fields continue to describe
backend-adapter fallback; per-candidate substitution is a separate field.

## Validation and remaining integration

Tests force unavailable optional classical packages and verify the real fitted
estimator and ensemble-member disclosures. A controlled monotonic clock verifies
that an overrun prevents starting an additional ensemble while final holdout
evaluation completes. Timing partitions sum to the native total, and evidence
survives the backend-hub response conversion. Existing independent-holdout,
grouped/chronological split and champion serialization checks remain in the
regression selection.

Studio 06 now displays the selected and candidate execution identities, recursive
ensemble members, fallback reasons, native phase timings and soft-budget overrun.
The estimator table is a named, keyboard-focusable scroll region. Archived results
without these fields show explicit unavailable evidence rather than invented
timings or implementation identities.

The panel downloads a version-1 JSON execution report containing the same saved
observations and validation/test partition labels. It includes no input records
and explicitly identifies itself as an unsigned observation report, not a signed
model artifact. Browser tests compare downloaded fields to the supplied result,
exercise narrow-screen keyboard access, and cover old and malformed evidence.

Consistent disclosure in every Studio 12 report, formula, portable model and other
export format remains follow-up work. This panel does not change those labels.
