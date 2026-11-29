# OmniForge — Round 2 traceability matrix

Active branch: `arena/84cfdc36-omniforge`. Parent reviewed by the auditor: `fd3647a56e0894ad09f5511d58394d2f8ebe29fc`.

| ID | Prior verdict / scope | Fix commit | Test run | Round 2 claim and reason |
|---|---|---|---|---|
| V-01 | Open candidate against `fd3647a`; explicitly selected for `report_unavailable` | `ac7ec24`, `1fb2d0d` (wording) | Original auditor method probe reproduced on `fd3647a`; original false-acceptance assertion rejected on fixed source. The policy module `tests/unit/test_nonparametric_reference_failure.py` and non-parametric e2e selection passed (7). Lineage and Studio 06 browser headings passed the new wording assertions; the wording follow-up full local Python suite: 704 passed, 3 skipped, 83% coverage; §6 selection: 136 passed. | **CLOSED — remediation claim only.** Failed/nonfinite reference evidence cannot become `0.0`, positive lift, acceptance, or auto-promotion. Successfully scored candidates remain inspectable, and a successfully measured zero remains valid. The [independent auditor closed V-01 at `006038f`](https://github.com/hajianamir/OmniForge/pull/31#issuecomment-7235746160) after 10/10 PR checks passed. Not a release verdict. |

| OF-09 (Studio 04 Shapiro only) | Round 1 partial; explicitly selected narrow disclosure residual | `dd4901e` | Seven API regressions red/green at the 5,000 / 5,001 / 5,100 row boundaries and on reporting, chart and export surfaces; new browser assertion verifies custom result and battery display; §6 selection: 136 passed. | **Disclosure addressed; OF-09 remains PARTIAL.** The route, per-column battery, exported result and Q–Q chart show which observations were tested without changing evaluable test samples. Other caps and any independent verdict remain outside this claim. |

## Follow-up authorization: remaining Phase 2–4 worklist

| Item | Implementation or retained policy | Evidence and limits |
|---|---|---|
| OF-04 / OF-06 | Use prediction-derived weighted F1 / RMSE for selected-model comparison. Treat matched cohorts and feature scope as prerequisites. Show backend-specific rankings separately; distinguish raw input, fitted dimension, and retained support. | Optional-adapter interface fixtures cover all five external IDs with mismatched search scores; fitted encoded counts checked on the warm-start backend. Real optional runtimes and hidden internals remain **unverified**, not equivalent. |
| OF-09 follow-up | Expose Studio 04 EDA, non-Shapiro individual/battery, and plot selection or display limitations; Studio 02 advanced mining reports beam, complete-case, Hopkins and dCor predictor limits. | Boundary tests for 5,100 observations / 15 groups, 8 dCor predictors, and chart display versus fit scope. Shapiro checks remain separate; disclosure is not a claim of exhaustive chart/statistical validity. |
| OF-13a | Separate generated/tested rule and subgroup families; eligible membership precedes display truncation. | Independent small-fixture hypergeometric and BH calculations check membership, ties, filtered/empty cases, and display limits. No unconditional FDR guarantee after data-dependent screening. |
| OF-14 CPCV adapter evidence | Keep the documented distinct adapter defaults, buffer policies, and list/iterator and empty-fold contracts. | Regression exercises contractual differences; existing matched-configuration and label-overlap fixtures retained. No general interchangeability claim. |
| OF-17 / OF-07 / OF-15 | Retain asymptotic screening, positional/explicit-id rules, and SDK-only governance as intentional limits. | No new finite-sample calibration, durable ID writer, or operational governance endpoint is claimed. |
| OF-21 / OF-28 | Cover the locked, capped, unstratifiable holdout with production API and baseline models. | Fallback method and available/retained count checks. Real PyTorch execution is **unverified** in core tests. |
| OF-31 | Benford policy: finite nonzero magnitudes, exact leading digit of the stored value's decimal spelling, no epsilon rounding. | Production cleaning audit fixture with values below/at/above a threshold, zeros, missing and non-finite values; no invariance for values changed by floating-point rounding. |

All claims above are engineering evidence. This follow-up does not reopen historical `VERIFIED-CLOSED` findings; it supplies evidence for the auditor's specific residuals and records the retained contracts.

The earlier in-progress matrices supplied evidence states, not qualifying final verdicts. The separate 667-pass run reported on the auditor's branch is not used as evidence for this implementation.

[Round 2 remediation log and remaining verification limits](ROUND2_REMEDIATION_LOG.md)

## Independent main audit follow-up — `4385647`

Remediation branch: `arena/92c52eb8-omniforge`. These IDs are not historical
finding IDs. The original report and probes were not changed.

| Finding | Reproduced on unchanged `4385647` | Remediation evidence |
|---|---|---|
| MAIN-01 | All six original Studio 03 option probes returned 500. Archived SPA sent the short option values. | Holm now returns 200 and matches statsmodels on the evaluable ledger. Current browser values for the mode and all four normality methods return 200 in the API tests; obsolete short values return structured 422. A live Chromium run exercised Holm, non-parametric policy, and Anderson–Darling. |
| MAIN-02 | Three-arm route returned 200, ATE `8.216801`, CI `[7.202181, 9.231421]`; SDK returned `8.225828`. | Same route fixture returns 400 without ATE/CI; exact SDK fixture raises `CausalInferenceError`. The 0/1 subset's full SDK result is unchanged (ATE `1.973929`, 100 per arm). Regression tests cover all six binary ATE methods, single/filtered arms, nonfinite and invalid levels, and continuous DML. |
| MAIN-03 | Audit linear-null vector reproduced `+0.0210 R²` and the significance claim; digest `64458e3791e50fd33ac361ac02d0751b030017d06be30b6a6283acae07ceed60`. | Same lift and digest, but verdict describes a `0.015` heuristic, not an inferential test. Below-threshold replay also uses descriptive wording. Current and restored legacy views are covered; V-01 reference-failure contracts retained. |
| MAIN-04 | API returned the map `x: 65.2236`, `x2: 65.0584`; archived SPA did not render VIF. | API map retained. Chromium renders real values, shows the recorded threshold, does not cap values at 100, and does not chart nulls as zero. |
| MAIN-05 | API gave `0.0` for the 45-row fixture. | Same fixture gives the unrounded SciPy p-value `3.4571369789354314e-11`; the conclusion and digit-selection rule are unchanged. |
| MAIN-06 | The synthetic exception canary appeared in both original outputs. | Original structlog and stdlib probes no longer emit the canary. JSON/console formatter tests cover chained exceptions and file/stream output. No active application disclosure was established. |
| MAIN-07 | User guide listed `/s03/eda`; original POST returned 405. | User guide and architecture list `GET /s03/catalog` and `POST /s03/run`; an OpenAPI check covers the Studio 03 entries in both guides and the API reference. |

All seven are remediated in the tested cases. This is engineering evidence for
independent review, not an independent closure or release verdict.

## Post-PR-33 independent audit — F-01–F-07

Reproduction base: clean archive of `8992b659ede032407c1c16a6fd792048c9524bf6`.
The supplied audit did not specify its exact commit. All seven unmodified probe
scripts exited 0 against the archive and again against the patched source; these
are primarily observation scripts, so exit status is not a finding verdict.

| Finding | Observed on the archive | Remediation and after evidence | Limit / retained behavior |
| --- | --- | --- | --- |
| F-01 — MCD overflagging | `v05`: 20 clean Gaussian fixtures (`n=60,p=3`, seed 0); mean flagged fraction **6.17%** at a chi-square tail probability of **1%**. The Studio 01 path returned an evaluable result. | These same 20 fixtures are now **not evaluable**. Gate `max(100,20p)` counts finite complete rows; ineligible responses omit `n_outliers`. On eligible runs the SDK and Studio 01 expose the observed flagged fraction and explicitly say the false-positive rate is not calibrated. | Screening, not calibration. A separate 20-replicate run (fresh RNG seed 0 per cell) still flags **3.00%** at `(100,3)`, **3.79%** at `(120,6)`, **1.25%** at `(300,3)`. Do not interpret the 1% tail setting as an error guarantee or remove rows automatically. |
| F-02 — ML interval provenance | `v06` verifies the paired-bootstrap comparison only. A Ridge fit trace on `sin(arange(80)) + .08*arange(80)`, period 3, captured **60 holdout-training lag rows followed by 74 full-fit lag rows**. Twelve-step half-widths were `min(sqrt(step), 3)` times the one-step width. Neither the refit nor the horizon scaling supports the old split-conformal claim. | Forecast columns and values are identical on the trace. SDK `DataFrame.attrs`, classical forecast metadata and Studio 08 now mark native bands heuristic and do not promise coverage. Tests exercise both the residual branch and short-history fallback; rolling replacement clears native provenance on the delivered forecast. | The separate rolling method and its observed coverage evaluation are unchanged. `v02` tests a different split-conformal kernel, not these bands. |
| F-03 — Friedman decision | `v04` agrees with SciPy (`χ²=12`, CD `1.3531`) on a fully ordered case, which does not distinguish the old OR. Supplemental four-block fixture at diagnostic `α=.8`: `pχ²=.778801`, `pF=.823975`, old OR rejected. | Same p-values; only `pF` controls the decision, so the supplemental case no longer rejects. Nemenyi significance flags are gated; invalid two-model, fully tied, and nonfinite inputs are not evaluable. The fully ordered `v04` fixture still rejects. | SDK only. The synthetic threshold demonstrates a decision difference, not Type I error inflation of any measured size. The F approximation requires independent blocks; overlapping CV folds do not qualify. |
| F-04 — CPCV adapter semantics | `v05`: 10 disjoint splits; label-overlap filtering leaves 2 where empty training is suppressed. Supplemental `n=100`, 5 folds, 2 test groups, purge 2, embargo 5% (explicit canonical embargo 2) yields first training size **53 legacy vs 55 canonical**. Defaults are 6 vs 5 folds. | `LegacyCombinatorialPurgedKFold` is the explicit compatibility name; original import still resolves. Documentation names the canonical iterator and explains both policies. The entire supplemental training-size sequences match before and after; tests cover legacy empty folds and canonical suppression. | No silent unification or deprecation. Both still use the common interval-aware kernel; stronger label-time information is separate from the adapter's positional defaults. |
| F-05 — task inference | `v05`: empty float was binary in the core but regression in charts. Three other integer-level checks agreed; a supplemental nearly integral float vector also exposed a difference. | Shared inference gives binary for the empty **helper** input and regression for near-integer continuous values, matching the core. A catalog with an all-missing selected target keeps that target but makes no supervised task claim. Fitted-model task still takes precedence. | No change to the core's empty-input default or explicit model task. |
| F-06 — Cramér’s V | `v01`: **0.4303** matches uncorrected Pearson V, not Bergsma **0.4080**. The bundled handbook additionally had a worked example incorrectly using the Yates test statistic for V. | `v01` estimates unchanged. The worked example now reports uncorrected V **0.10583** with the separate Yates p-value **0.04937**. SDK/diagnostics provenance distinguishes Pearson, Yates and Fisher p-values from the V variant; all three checked against SciPy. | No numerical correction or new estimator. |
| F-07 — leaderboard and selected model | `v07` reproduced Iris validation baselines ranked at **1.0**, selected `random_forest` test weighted F1 **0.933333**, and lift **−0.03325**. The browser fixture reproduced missing role labels. | Same original script outputs after remediation. Studio 06 identifies reference baselines and the selected model, explains why a baseline can rank first, retains held-out score/lift labels, and no longer hardcodes selected-model rank #1. Browser checks cover a baseline above the candidate and real native AutoML. | Training, eligibility, ordering and negative lift are unchanged. The separate sklearn split is a sanity run, not an oracle. Explicit SDK-only methods remain SDK-only. |

## New numerical audit — `7a6e78a`, selected F-01–F-03 and F-07 tests

These IDs belong to the uploaded CPython 3.12.16 numerical audit, not the
post-PR-33 audit above. Replayed the selected probes unchanged from copies
outside the repository against an isolated archive of `7a6e78a` and the patched
source, using NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1 and statsmodels 0.15.0.

| Finding | Baseline replay | Candidate / scope |
| --- | --- | --- |
| F-01 — silent ADF fallback | `v12` C9a: fallback ADF statistic −2.641845, lag 1, p=0.0870 vs statsmodels p=0.0847. | Same statistic and lag, p=0.0847 and `backend=statsmodels`. `v12` changed from 29 pass / 1 fail to 30 pass / 0 fail (4 informational in both). Use named result fields in statsmodels 0.15; legacy tuple installs remain supported. The explicitly labeled NumPy approximation is only for absent statsmodels; backend errors are structured. |
| F-02 — Cramér’s V parity | `v03` C3: SDK 0.6975, live chart 0.6633 on the same 2×2. | Both 0.6975, chart Yates p-value unchanged at 2.775e−07 (as displayed). C2/C3 in the original script check for the old discrepancy and now fail as expected. New cross-layer assertions use the uncorrected Pearson oracle and preserve the chart’s Yates and ledger’s sparse Fisher p-value policies. |
| F-03 — unsupported adjustment | `v01`: both `fdr_by` and `garbage` silently ran BH; valid-method oracles passed. | The four supported-method/family checks still pass in the original script. It then stops at the first unguarded `fdr_by` call with `DataValidationError`; separate tests cover both unknown names, including empty and all-NaN families. |
| F-07 — regression gaps | `v04` PBO matched independent CSCV already; P1-6 could not distinguish the ADF backends. | Added independent CSCV checks for PBO, rank logits, signed OOS loss and degradation on noise and clear-skill fixtures; no PBO implementation change. Replaced P1-6 with direct statsmodels checks; the new tests cover chart variant and backend behavior. Original `v04` preserves its out-of-scope legacy/canonical C4 difference. |

## Numerical audit of `main` at `1a2a0be` — F-M01 through F-M08

The finding IDs below refer to the independent audit of the **PR #35 merge**,
not the prior audit of `7a6e78a`. This section records a local engineering replay,
not a new independent verdict. The original Phase 2 audit scripts were supplied
as references in the report, not as files in this checkout. The new reproduction
script uses its own fixed seeds and explicitly checks which SDK tree it imports.

| ID | Where to review | Expected behavior / regression evidence |
| --- | --- | --- |
| F-M01 | `eda/statistics.py::two_sample_test`, `_pairwise_difference_quantiles`, `eda/diagnostics.py`, Studio 04 hypothesis route | Both cutoffs and the HL median use the full-data pairwise ranks; enumeration agrees above/below the allocation threshold, for imbalanced samples, and with ties. The method is disclosed as `moses_full_sample_normal_rank`. The cutoff approximation is not a finite-sample exact interval. U, p and rank-biserial effect are unchanged on finite inputs; the large-sample HL point estimate is now also full-data (baseline computed it on the subsample). |
| F-M02 | `causal/inference.py` PSM and user guide | Matching and the 2006 variance formula with the conditional SATE floor are unchanged. Results flag `estimated_propensity_variance_adjusted: false` and disclose that the interval was conservative in the audited simulation, not guaranteed conservative in general. |
| F-M03 | `mlops/drift.py::detect_concept_drift_adwin`, RR-021 | Window variance leads the cutoff; observed range scales only the linear term. No alert on constant input. Decisions are invariant to changes of units to floating-point precision. RR-021 no longer counts this SDK-only detector as a production monitoring control. |
| F-M04 | `causal/inference.py`, `/api/v1/causal/estimate` | Bounds `[0.05, 0.95]` and the affected prediction share appear for AIPW, IPW, PSM and X-learner. AIPW counts the same out-of-fold predictions that enter its estimate. The old IPW key remains as a compatibility alias; no observations are dropped by clipping. |
| F-M05 | `causal/inference.py::_run_refutations` | Each threshold is `max(relative × abs(ATE), multiplier × scale)` with pairs `(0.35, 2)`, `(0.15, 1)`, `(0.25, 2)` for placebo, random common cause and subset, respectively. Scale is the ATE SE or fallback `SD(Y)/sqrt(n)`. Each row discloses its tolerance and basis. Tests rescale outcomes by 0.001 and 1,000. |
| F-M06 | `examples/background_jobs.py`, installed SDK wheel, existing job and promotion tests | Move the process-local helpers out of the SDK. The old `omniforge.mlops.job_queue` import is removed. The example job queue, MLflow helper and card check are not the SQLite-backed Workbench manager or actual registry promotion gate. |
| F-M07 | `models/baselines.py::LogisticBaseline`, equation extractor, Studio 03 handbook | L1 label in new leaderboard entries (`Baseline_L1LogisticRegression`), model metadata and equation notes. No change to the fitted penalty or prediction link. Existing persisted results can retain the old name. |
| F-M08 | `core/exceptions.py` consumers across the SDK, boundary handlers and Pydantic validators | AST inventory goes from 79 explicit `raise ValueError(...)` sites in 26 files to zero. SDK failures use the appropriate exception subtype. Pydantic validators use `PydanticCustomError` so cross-field errors still become `ValidationError`/HTTP 422. This count does not cover built-ins raised by dependencies. |

### Replay the two numerical changes

Run from the candidate checkout in the same Python 3.12 environment for both
commands. The baseline directory must be separate from the working tree.

```sh
baseline=$(mktemp -d)
git archive 1a2a0befb85273e3e47b513d38538354e9182664 | tar -x -C "$baseline"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH="$baseline/src" python scripts/verify_post_pr35_numerical_audit.py --expected-src "$baseline/src"
PYTHONPATH="$PWD/src" python scripts/verify_post_pr35_numerical_audit.py --expected-src "$PWD/src"
python -m pytest -q tests/unit/test_post_pr35_numerical_audit.py tests/e2e/test_phase_2_4_residual_contracts.py
```

| Local fixed-seed replay (CPython 3.12.16) | Archived baseline | Candidate |
| --- | ---: | ---: |
| Nominal 95% HL interval coverage, 500 / arm | 112/120 (93.3%) | 119/120 (99.2%) |
| Nominal 95% HL interval coverage, 2,000 / arm | 74/120 (61.7%) | 112/120 (93.3%) |
| Nominal 95% HL interval coverage, 8,000 / arm | 45/120 (37.5%) | 117/120 (97.5%) |
| Gaussian +2σ mean shift, detections / median delay | 39/40 / 132 samples | 40/40 / 38 samples |
| Bernoulli 0.2→0.5, detections / median delay | 38/40 / 70 samples | 38/40 / 69 samples |
| Pre-shift alarms, and any alarms on separate stationary controls | 0 in each 40-stream condition | 0 in each 40-stream condition |

These are finite-run estimates, not coverage or false-alarm guarantees. The
ADWIN replay compares implementations in the two OmniForge trees, not in River.

As a separate comparison, River 0.27.0 default ADWIN (same generated streams,
`delta=0.002`, imported without OmniForge) detected 40/40 Gaussian shifts at
median delay 19 and 34/40 binary shifts at median delay 99, with zero false
alarms on these controls. The SDK cutoff improves continuous sensitivity over
its own baseline; it does not claim alarm-by-alarm parity with River.
