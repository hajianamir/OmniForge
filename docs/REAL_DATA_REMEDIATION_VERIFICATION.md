# Large-data remediation verification

Implementation revision: **`e34d93a`**, branch `fix/audit-dec15`.
Measurements below executed this committed Python implementation. Documentation
and evidence files were added afterward. The original measurements remain in
[the baseline report](REAL_DATA_STUDIO_BENCHMARK.md).

## Changes verified

Studio 01 deletion accounting and Split Lock recombination each rebuilt a set
inside a per-row comprehension. Both now build membership once, preserving the
existing output order and deletion semantics. The regression tests count actual
membership construction work rather than relying on machine-sensitive timeouts.
The old deletion path failed all four preview/commit and duplicate-retention
cases. The old recombination path traversed 262,144 list entries for 512 input
rows and failed the linear-work bound. All those tests pass after remediation.

Native AutoML now publishes its actual fitted estimator/framework and phase
timings, explicitly labels its budget as soft scheduling, validates the budget,
and does not start an ensemble after expiry. See the
[execution evidence contract](AUTOML_EXECUTION_EVIDENCE.md) for exact field scope.
Final refitting and independent evaluation still complete after a search overrun.

## Observed workloads

The same public source files and SHA-256 digests as the baseline were used. No
duplicated expansion or replacement synthetic records were introduced.

| Workload | Rows | Cleaning request | Workflow total | Peak process RSS |
|---|---:|---:|---:|---:|
| Diamonds, Split Lock active | 53,794 | 0.437 s | 108.243 s | 2,904.3 MiB |
| NYC flights, unlocked cleaning | 336,776 | 1.113 s | 43.557 s | 840.1 MiB |

The earlier diamond cleaning requests took 250.830 and 236.700 seconds. The
repaired request was approximately 542–574 times faster in these observations.
The earlier flight cleaning request was terminated more than 180 seconds after
the core cleaner logged completion. That is a censored observation, not an exact
end-to-end time suitable for a speedup ratio.

Both committed-revision runs used fresh processes on Linux, Python 3.12.14,
four-CPU quota, and BLAS/OpenMP environment limits of one thread. Estimators retain
their own configured parallelism. The two final workloads ran sequentially,
without concurrent test execution. Cache state and host scheduling were not
controlled; these single-run measurements are not p95/p99 estimates or deployment
SLAs. RSS tracks the Python process, not a complete subprocess/GPU allocation.

All **27 diamond requests** and **6 flight requests** returned HTTP 200. Diamond
workflow time includes reference calculations outside the timed API calls.

| Studio | Representative diamond operations | Total API seconds |
|---|---|---:|
| 00 | Upload, target, Split Lock | 0.670 |
| 01 | Quality and cleaning | 0.508 |
| 02 | Clustering and anomaly screening | 3.425 |
| 03 | Diagnostics and baselines | 5.955 |
| 04 | EDA and Pearson inference | 0.272 |
| 05 | Feature engineering and selection | 5.705 |
| 06 | Native AutoML and batch predictions | 55.632 |
| 07 | Explanation and fairness computation | 11.523 |
| 08 | Simulation | 0.067 |
| 09 | Category graph | 4.533 |
| 10 | Pipeline DAG | 0.784 |
| 11 | Registration and drift | 7.592 |
| 12 | Report and HTML export | 4.456 |
| 13 | Local dataset-summary Copilot | 0.034 |
| 14 | Ridge, single and batch supervisory scoring | 6.147 |

Flight graph evaluation covers 336,776 edge observations but only 107 nodes and
224 unique undirected edges. Flight forecasting aggregates to 8,755 hourly bins;
the endpoint uses its declared 2,000-bin history cap. It does not fit all 336,776
raw flight rows as a time series. These tests exercise representative routes,
not every option and algorithm in each Studio.

## Independent calculations and regression checks

All **13 workflow assertions** and **14 additional independent calculation
checks** passed on the two final runs. Evidence includes:

- Cleaning retained every configured observation and preserved the complete
  diamond values. The Split Lock retained 43,035 development and 10,759 reserved
  observations with disjoint identities.
- Direct held-out RMSE was **516.3050393685091**, versus **516.305039** reported;
  R² was **0.98251084728956**, and MAE was **262.03592662455355**.
- Batch scoring all 10,759 holdout rows differed from direct model predictions by
  at most **1.82e-12**. The supervisory RMSE matched display rounding. Its
  tolerance alarms remain domain-policy results, not numerical mismatches.
- Independent centered-dot-product Pearson correlation, empirical-CDF KS drift
  distances, graph node/edge counts and configured normal simulation moments
  matched their declared tolerances.
- The independent ridge normal-equation solution differed from predictions by
  at most **4.83e-10**. Its R² matched the reported rounded score.
- Naïve and drift forecast validation RMSEs matched direct calculations on the
  disclosed history and validation boundaries. This is not evidence of future
  accuracy or calibrated interval coverage.

Native AutoML reported 54.392 seconds total: 0.057 preparation, 38.615 search,
6.606 champion refit, 8.529 holdout evaluation and 0.585 reporting. The requested
30-second scheduling budget overran during executing work. The selected model
was a scikit-learn `RandomForestRegressor`; this run does not establish that an
optional external library executed. Time-budgeted selection can still change
with host timing even when random seeds remain fixed.

The final targeted Python selection passed **57 tests**, with 14 existing
deprecation/numerical/convergence warnings and no failures. It covers the new
complexity and execution-evidence tests, cleaning/feature numeric contracts,
cleaning-fit scope, native AutoML partitions, champion serialization, workspace
round-trips and Split Lock audit invariants. Ruff passed; mypy passed across
273 source files; `git diff --check` passed. The full Python suite was not rerun
for this patch. Earlier full-suite results are historical evidence, not a new
same-revision full-suite certification.

## Reproduction and artifacts

With the repository's supported dependencies installed, use the existing
benchmark harness, one fresh output directory per run:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmark_real_studios.py \
  --data /path/to/diamonds.csv --workload diamonds --output /path/to/new-diamonds-run
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/benchmark_real_studios.py \
  --data /path/to/flights.csv --workload flights --output /path/to/new-flights-run
```

Committed machine-readable artifacts:

- [Diamond measurements](benchmarks/real_data_remediation/diamonds-remediated-r2.json)
- [Flight measurements](benchmarks/real_data_remediation/flights-remediated-r2.json)
- [Independent checks and AutoML execution evidence](benchmarks/real_data_remediation/verification.json)

## Still open

Peak retained-model/registration memory remains multi-GiB. Dedicated Studio and
export presentation of execution evidence, optional-backend timing contracts,
hard cancellable worker deadlines, wider datasets, concurrent/sustained serving,
native Windows and ARM64 verification remain pending. The broader feature-store,
monitoring, governance, LLM, uplift and synthetic-data integrations remain tracked
in [the lifecycle status](LIFECYCLE_IMPLEMENTATION_STATUS.md).
