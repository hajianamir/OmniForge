# Real-data Studio performance and numerical verification

## Release judgment and scope

The representative Studio 00–14 workflow completed on 53,794 observed diamond records, but the suite is **not yet cleared for consistently responsive large-data operation**. Studio 01 has a quadratic deleted-row bookkeeping path. A 336,776-row cleaning request was terminated after more than 180 seconds beyond completion of its underlying cleaning transformation. This failure is retained in the evidence; subsequent flight analyses used a separate workspace that skipped that request.

The implementation under test is `4028d79` on `fix/audit-dec15`. No application code was changed during the benchmark. The added scripts collect measurements and independent references. Passing HTTP requests are not treated as proof of model fitness, fairness, valid causal identification or future forecast accuracy.

These are authenticated, in-process FastAPI/TestClient measurements on Linux, Python 3.12.14. They include routing, authorization, application work and response serialization, but exclude real network transport and browser rendering. The container has a four-CPU quota, five CPUs in its affinity mask and a 32 GiB memory limit. BLAS/OpenMP limits were set to one; estimator-specific parallelism was retained. Peak RSS is the benchmark process's resident memory, sampled every 20 ms, not GPU memory or a complete aggregate of child-process memory. Short transient allocations can fall between samples.

## Observed data and preparation

| Dataset | Source rows | Use | Source SHA-256 |
|---|---:|---|---|
| ggplot2 diamonds | 53,940 | Regression, diagnostic, feature, governance, reporting and monitoring workflow | `974c2ce1c1ce245508bd357ca11a7fba2b37813ecf0f1158808a9249ebff67a1` |
| nycflights13 flights | 336,776 | Larger ingestion/cleaning, airport route graph and hourly-count forecasting | `b791a2590c9167aa0bd3cb45af3f64101180878cf088c183eae4011e3a654f42` |

Sources are the [Rdatasets diamonds distribution](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/ggplot2/diamonds.csv) and [Rdatasets flights distribution](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/nycflights13/flights.csv). Dataset documentation is available for [diamonds](https://vincentarelbundock.github.io/Rdatasets/doc/ggplot2/diamonds.html) and [flights](https://vincentarelbundock.github.io/Rdatasets/doc/nycflights13/flights.html). The UCI download host was unavailable under the environment's network policy; these alternative observed datasets were used instead.

The exported row-number column was removed. Exact duplicate diamond records were removed before assigning the holdout: 146 records, leaving 53,794 distinct observations. The 10,000-row comparison cohort was sampled without replacement using seed 173 and retained source order. No rows were replicated to manufacture a larger dataset. The full diamond Split Lock assigned 43,035 training rows and 10,759 reserved rows. Both cohorts had complete observations, so the configured cleaning operation should preserve their values and row counts.

Flight data retain all 336,776 observations. Hourly flight counts were calculated over the continuous observed timestamp span, including zero-count hours, producing 8,755 hourly records whose counts sum back to 336,776. Forecasting is an explicitly separate unlocked session. No causal claims are drawn from the diamond features, and `cut` is used as an operational group-audit stress case rather than a protected demographic attribute.

## Per-Studio measurements and calculations

The following first-run comparison uses the same 25 API operations in each diamond workflow. A linear estimate is `T(10,000) × 53,794 / 10,000`. It is a transparent extrapolation model, not an SLA or a claim that all algorithms have linear complexity. Model selection, sampling caps, fixed initialization and export costs can change the amount of work between cohorts.

| Studio | Operations measured | 10,000 rows, seconds | 53,794 rows, seconds | Linear estimate, seconds |
|---|---|---:|---:|---:|
| 00 | Upload, target selection, Split Lock | 0.502 | 1.019 | 2.702 |
| 01 | Quality and split-safe cleaning | 8.410 | 250.939 | 45.240 |
| 02 | K-means preview and Isolation Forest anomaly preview | 1.779 | 4.250 | 9.572 |
| 03 | Automatic diagnostics and baselines | 2.597 | 8.277 | 13.972 |
| 04 | EDA and Pearson hypothesis test | 0.266 | 0.486 | 1.429 |
| 05 | Feature-engineering preview and mutual-information selection | 1.642 | 8.448 | 8.834 |
| 06 | Native AutoML, requested budget 30 seconds | 39.396 | 85.171 | 211.928 |
| 07 | Held-out explanations and group fairness assessment | 1.903 | 17.601 | 10.237 |
| 08 | 25,000-draw Monte Carlo scenario | 0.063 | 0.097 | 0.341 |
| 09 | Observed cut/color co-occurrence graph | 1.085 | 5.405 | 5.836 |
| 10 | Quality → clean → EDA → features DAG | 0.485 | 1.076 | 2.608 |
| 11 | Staging registration and distribution drift | 0.219 | 3.984 | 1.180 |
| 12 | Report compilation and HTML export | 6.262 | 5.028 | 33.688 |
| 13 | Local deterministic Copilot summary | 0.022 | 0.047 | 0.119 |
| 14 | Ridge fit and single-row supervisory scoring | 0.675 | 3.021 | 3.631 |

The complete measured workflows took **65.569 seconds** and **395.789 seconds**, including reference calculations and harness overhead between requests. Linear extrapolation of the smaller complete run predicts **352.720 seconds**; the observed full run is approximately **12.2% slower**. Peak sampled process RSS increased from **772.9 MiB** in the smaller run to **3,402.6 MiB (3.32 GiB)** in the larger run. The large-run peak occurred during model registration. This does not by itself establish a memory leak: the session retains model and report state, and serialization also allocates memory.

A second fresh-process run completed in **59.248 seconds** at 10,000 rows and **357.429 seconds** at 53,794 rows. These repetitions additionally included batch scoring, so the elapsed totals are not strict equal-operation replications of the first table. The same cleaning operation took **236.700 seconds** on the large repeat. The large AutoML call took **52.957 seconds** and selected `random_forest`, whereas the first large run selected `automl_top3_ensemble`; held-out RMSEs were **516.305039** and **515.047044**, respectively. Time-budgeted candidate selection is sensitive to execution timing, even with fixed seeds. The repeat's peak RSS was **2,437 MiB (2.38 GiB)**. Fresh processes do not imply cold filesystem/font caches, and these two measurements do not support p95/p99 estimates.

Additional batch verification:

| Operation | 2,000 held-out rows | 10,759 held-out rows | Reference agreement |
|---|---:|---:|---|
| Studio 06 CSV batch prediction | 0.085 s | 0.381 s | Maximum difference from direct held-out scoring: 0 and `1.819e-12` |
| Studio 14 file ingestion and supervisory evaluation | 0.591 s | 6.357 s | All rows scored; RMSE agrees within its four-decimal display rounding |

Studio 14 returned `CRITICAL_ALARM` under the configured default tolerances: 1,311 of 2,000 rows and 3,916 of 10,759 rows breached at least one monitored condition. This is a measured model/tolerance outcome, not an HTTP or arithmetic failure. Business tolerances and model suitability need separate review.

Important scope limits:

- Studio 03 scanned 25,000 rows for its exploratory ledger while its baseline split referenced all 43,035 training and 10,759 held-out rows.
- Studio 04 analyzed 25,000 of 53,794 rows for EDA. Its separate Pearson check used all 53,794 pairs.
- Studio 02 clustering fitted/validated on 43,035 training rows; silhouette used 4,000 rows. The graph is a preview and was not committed to the modeling dataset.
- Studio 05 previews did not mutate the active dataset or supply an outer-selected feature set to AutoML. Native AutoML consumed the original predictor schema.
- Studio 07 permutation importance used the held-out cohort. Its group audit returned insufficient evidence and `passed=false`; a successful request does not mean fairness was established.
- Studio 11 drift compared ordered halves of this dataset. The detected differences are descriptive and are not evidence of an observed production drift incident.
- Studio 13 used `local_deterministic_planner`, not a remote LLM. Its runtime is not an LLM latency estimate.
- LightGBM, XGBoost and Torch are absent from the benchmark environment. The `lightgbm` and `xgboost` candidate identifiers use the scikit-learn histogram-gradient-boosting fallback in `models/classical.py` when their packages are absent. The smaller runs report champion identifier `lightgbm`, and their top-level native-AutoML response reports `fallback_reason=null`; the candidate row does not disclose the substituted estimator. Saved model metadata for both smaller runs confirms `framework="scikit-learn(hgb_fallback)"`. These results must not be advertised as native LightGBM or XGBoost performance. Explicit executed-estimator provenance is a remaining reporting requirement.
- These are representative operations in every studio, not all algorithms, modes and optional backends. Vision, external LLMs, native Torch training, causal identification, portfolio optimization and concurrent multi-user capacity are not certified by this exercise.

## Larger flight workload

| Operation | Measured result |
|---|---|
| Upload 336,776 rows / 33.2 MB CSV | 3.996 seconds initially; 2.753 seconds in the fresh continuation |
| Quality profile | 0.739 seconds initially; 0.607 seconds in the continuation |
| Cleaning request | Terminated after >180 seconds beyond core transformation completion; no successful endpoint result |
| Core cleaner log | 336,776 rows retained; 46,595 missing cells reported filled; this log alone does not verify the endpoint output |
| Airport route graph | 29.427 seconds; independently verified 107 nodes and 224 unique undirected edges |
| Forecasting | 17.378 seconds; native selection winner `ML_RandomForest` |
| Forecast history | 2,000 most recent hourly records used from 8,755 available |
| Forecast selection validation | 24 historical hourly outcomes; selected-model RMSE 6.715582 flights/hour |

The forecast's future predictions cannot be validated against unobserved future outcomes. Its native interval is explicitly labeled heuristic, with `coverage_guaranteed=false`; the 24-point observed validation coverage is not a guarantee. The separate post-selection comparison reserve and selection boundary remain disclosed by the response. The continuation's successful operations do not turn the interrupted cleaning workload into a successful end-to-end flight workflow.

The flight graph workload has many input edge rows but only 107 distinct nodes. It does not test a 336,776-node graph or establish dense-graph scalability.

## Independent numerical references

The analysis script does not use the suite's metric implementations for these reference calculations.

| Check | Reference calculation and observed agreement |
|---|---|
| Row/split accounting | Train and test indices disjoint; counts sum to active rows; complete diamond values preserved by cleaning |
| Pearson association | Centered dot products divided by vector norms; full-cohort reference `0.9215483214030126`, reported `0.921548` |
| AutoML holdout RMSE | `sqrt(sum((actual − prediction)²) / n)`; full-run reference `515.0470436944433`, reported `515.047044` |
| Ridge predictions | Center X and y, solve `(XᵀX + I)β = Xᵀy`, then restore intercept; maximum full-run prediction difference `4.8294e-10` |
| Ridge held-out R² | `1 − SSE/SST`; full-run reference `0.920271539296822`, reported `0.9203` |
| Numeric drift | Maximum difference between separately constructed empirical CDFs; all tested KS values agree within displayed six-decimal rounding |
| Graph structure | Independently deduplicated unordered edges and union of endpoints; diamond graph 12 nodes / 35 edges, flight graph 107 / 224 |
| Forecast naïve baseline | Repeat last training value across the exact disclosed 24-row validation window; RMSE `45.25667538238604`, reported `45.256675` |
| Forecast drift baseline | Extend `(last − first)/(training_count − 1)` across validation; RMSE `45.632204868448895`, reported `45.632205` |
| Copilot summary | Row, column and missing-cell totals agree with independent dataset counts |

For the configured Monte Carlo scenario, `Y = base + sqrt(12) × drift`, with independent normal inputs, `E[Y] = μ` and `SD[Y] = σ sqrt(1 + 12/16)`. Full-data expected mean and SD were **3,933.065082** and **5,275.730494**; observed values were **3,933.020326** and **5,266.216853**. The mean error is 0.00134 conventional iid Monte Carlo standard errors and the SD error is 0.1803%. The implementation uses Latin hypercube sampling, so the iid SE is only a conservative diagnostic reference, not a claimed exact LHS uncertainty formula. The scenario permits negative prices and is not a calibrated financial price model.

## Isolated cleaning verification

The profiling script reproduced the exact row-accounting expression independently of FastAPI and compared it with a prototype that builds the membership set once. Each small size was measured three times; values below are medians. Empty, removed-row, duplicate-index and string-index examples produced equivalent results for the two expressions.

| Input indices | Current expression | Set-built-once prototype |
|---:|---:|---:|
| 1,000 | 0.054167 s | 0.000083 s |
| 4,000 | 1.000422 s | 0.000445 s |
| 10,000 | 7.167118 s | 0.002917 s |

At 336,776 indices, the prototype took **0.322457 seconds**. Separately, the SDK cleaner processed the complete flight dataset in **5.075686 seconds**, retained all rows and reduced 46,595 missing cells to zero. Independent sorted-value median calculations matched every imputed numeric value in `dep_time`, `dep_delay`, `arr_time`, `arr_delay` and `air_time` exactly. This verifies the configured numerical imputation, not its domain suitability for cancelled flights or clock-valued fields.

The application endpoint was not patched. The prototype timing must not be presented as an achieved endpoint latency, and the SDK run does not supersede the endpoint timeout. A production fix still needs row-audit regression tests and fresh endpoint measurements.

## Verified bottleneck and prioritized remediation

1. **Fix Studio 01 row-removal accounting first.** `api/workbench.py` constructs `set(cleaned.index)` inside a comprehension iterating every input index. Its work is O(n²), even with zero deleted rows. Build the set once before the comprehension or use an order-preserving index-membership mask. Preserve audit ordering and test empty, removed, duplicated and non-integer indices. The full-data cleaning call took 250.830 seconds versus 8.385 seconds at 10,000 rows, a 29.91× increase for 5.3794× the data; the corresponding quadratic size ratio is 28.94×. This is consistent with the identified code path. Initial attribution to intake auditing was superseded by this source-level finding.
2. **Define and enforce AutoML budget semantics.** The 30-second request took 39.396 and 85.171 seconds end to end in the first runs. Current checks control candidate selection rather than hard-preempting fitting, refitting, comparisons and serialization. Expose those costs separately, and use cancellable worker execution if a hard request deadline is required.
3. **Profile retained models and registration copies.** The 53,794-row run peaked at 3.32 GiB despite a much smaller input table. Establish a tested memory budget, reduce avoidable serialization copies, and rerun registration and export after any changes.
4. **Keep effective sample sizes visible.** Explain the 25,000-row diagnostic/EDA caps, 4,000-row silhouette sample and 2,000-hour forecast cap in the user-facing timing/result context. Fast sampled calculations are not full-data calculations.
   Also expose actual per-candidate estimator/backend identities and fallback reasons. A candidate identifier such as `lightgbm` must not imply that the LightGBM library executed when the fitted estimator is a scikit-learn fallback.
5. **Extend capacity coverage after fixing the bottleneck.** Add concurrency, sustained serving throughput, multiple feature widths, classification/text/image datasets, optional backends and native Windows/ARM64 runs. Two workflow repetitions cannot estimate population p95/p99 latency reliably.

## Reproduction and evidence

Run each workload in a fresh process and separate output directory:

```bash
PYTHONPATH=src python scripts/benchmark_real_studios.py \
  --data /path/to/diamonds.csv --workload diamonds --rows 10000 \
  --output /path/to/results/diamonds-10000-r1

PYTHONPATH=src python scripts/benchmark_real_studios.py \
  --data /path/to/diamonds.csv --workload diamonds \
  --output /path/to/results/diamonds-full-r1

PYTHONPATH=src python scripts/benchmark_real_studios.py \
  --data /path/to/flights.csv --workload flights --skip-clean \
  --output /path/to/results/flights-continuation-r1

python scripts/analyze_real_studio_benchmarks.py \
  --root /path/to/benchmark-root --output /path/to/report
```

The flight continuation command deliberately skips the known slow request and is not a replacement for its failed measurement. A full flight run without that flag should use an external process timeout until the quadratic path is remediated. These scripts are trusted local audit tooling, not internet-facing services.

Machine-readable measurements include the source hashes, parameters, per-request wall/CPU time, process RSS, response status, row counts and numerical checks. Raw datasets and runtime signing keys are excluded from the distributable report artifacts.

Final verification comprised **47 independent analysis checks**, **38 workflow checks** and **five exact numeric-imputation checks**, all passing. The cleaning timeout remains a failed capacity check and is not included among those passes. Ruff and whitespace checks passed for the new tooling. The full application unit suite was not rerun for this read-only application benchmark; its earlier passing result is separate evidence, not a substitute for these workload measurements.

Committed evidence: [per-request timings](benchmarks/real_data/timings.csv), [per-Studio scaling](benchmarks/real_data/studio_scaling.csv), [independent checks and run metadata](benchmarks/real_data/evidence.json), [cleaning profile](benchmarks/real_data/cleaning_profile.json), [timeout record](benchmarks/real_data/cleaning_timeout.json), and [runtime versions](benchmarks/real_data/environment.json).

![Measured first-run Studio timings versus the linear extrapolation](benchmarks/real_data/studio_scaling.png)
