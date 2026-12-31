# Native AutoML refit memory verification

Implementation: `802bd2dfb4a0692708ac2411907f5b4854a55021`.

Native AutoML previously deep-copied fitted candidates when constructing a voting
ensemble and when refitting the selected champion. Classical refitting builds a
new estimator, so copying the old forest first added an unnecessary temporary
allocation. Native classical wrappers now use scikit-learn's configuration-only
`clone`. Native voting ensembles reconstruct independent members recursively,
preserving weights, task, seed, carbon configuration and hyperparameters.

Other wrappers and subclasses retain the previous deep-copy behavior until their
refit contracts are verified. The change does not remove the fitted models in
result metadata, mutate screening candidates, change the holdout boundary or
discard equation/evaluation evidence. Reduced scheduling overhead can allow more
candidates within a wall-clock search budget; it does not guarantee the same
winner across timed searches.

## Allocation measurement

The probe uses the existing signed 411,212,095-byte random-forest artifact trained
in the observed diamond workflow. It loads through the normal verification path,
compares legacy copying with configuration-only cloning, refits both copies on
1,000 observed rows, and verifies predictions within `1e-9` absolute tolerance.
The original model's predictions are also checked for unchanged behavior.

On Linux x86-64 with Python 3.12.14, at the committed implementation:

| Duplication operation | Peak traced allocation |
|---|---:|
| Legacy fitted-model deep copy | 411,566,896 bytes |
| Configuration-only clone | 6,116 bytes |

Both prediction checks passed. These measurements cover **duplication only**,
excluding loading, refitting and whole-search memory. The full Python suite ran
concurrently, so elapsed timings are not controlled performance comparisons.
The [raw profile](benchmarks/automl_refit/profile.json) includes the artifact hash,
revision, timings and scope. Reproduce using `scripts/profile_automl_refit.py`
with `--model`, `--key-dir`, `--data`, `--target` and a fresh `--output` directory.

## Regression checks

Thirty-nine targeted Python tests passed, covering classification/regression
refits, voting ensembles, screening-state preservation, AutoML execution evidence,
grouped/chronological holdouts, candidate caches and modeling/serialization.
The new integration regression fails when explicitly routed through the former
fitted-copy path and passes with configuration-only cloning. Eight warnings were
the existing API test-client deprecation and MLP convergence warnings.

Ruff, mypy across 273 source files and `git diff --check` passed.

The complete Python suite on `802bd2d` finished with **2,991 passed, 11 skipped,
180 warnings and no failures**, in **688.50 seconds**. The command was
`PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests`.
All **50 Chromium browser regressions** also passed on this revision, including
the Studio 06 execution-report tests. Browser tests use fixture API responses;
the observed-data harness below exercises the authenticated live API in process.

The eleven skips were two Torch checks, one live Redis check, two causal-learn
checks, two EconML checks, one staged Windows installer-payload check, one UMAP
check and two PaCMAP checks. Native Windows, ARM64 and those unavailable optional
dependencies are not certified by this run. Benchmark and browser work overlapped
part of the Python suite, so its duration is not a controlled comparison with
earlier suite timings. [Verification totals](benchmarks/automl_refit/verification.json)
preserve the tested revision and gate counts.

## Same-revision observed-data workflows

The existing authenticated benchmark harness was rerun on the committed
implementation using fresh isolated runtime directories and the same source CSVs.
All **33 requests returned HTTP 200**, all **13 harness checks passed**, and all
**14 additional independent numerical checks passed**.

| Workload | Observed rows | Requests | Elapsed | Peak sampled RSS |
|---|---:|---:|---:|---:|
| Diamonds, representative Studio 00–14 workflow | 53,794 | 27 | 99.767 s | 1,603.586 MiB |
| Flights, ingestion/cleaning/graph/hourly forecasting | 336,776 | 6 | 54.125 s | 810.965 MiB |

The diamond champion's 10,759-row holdout independently yielded RMSE
`516.3050393685091`, MAE `262.03592662455355` and R² `0.98251084728956`.
The reported RMSE agreed within the harness tolerance. Batch prediction parity,
supervisory scoring and independently solved Ridge predictions also passed.
The additional checks recalculate Pearson correlation, empirical-CDF KS
distances, graph counts, scenario moments and naive/drift forecast baseline RMSE.

These workflows overlapped the Python suite. Timing and sampled RSS are
observations, not causal estimates of the cloning change or sustained-load
capacity. Sampling caps in individual studios remain unchanged. HTTP success is
supplemented by the named numerical checks; it does not establish correctness of
every output, route or optional backend. The supervisory alarm on real residuals
is a domain outcome, not a failed request.

### Diamond workflow by studio

Each row aggregates only the operations exercised by this harness. Studios with
sampling limits still use those limits; these are not exhaustive endpoint tests.

| Studio | Operations | Wall time | Peak RSS |
|---|---|---:|---:|
| 00 | upload, target, split_lock | 1.540 s | 388.367 MiB |
| 01 | quality, clean | 0.941 s | 422.484 MiB |
| 02 | clustering, anomaly | 4.738 s | 562.152 MiB |
| 03 | diagnostics | 9.557 s | 718.656 MiB |
| 04 | eda, pearson | 0.425 s | 476.918 MiB |
| 05 | engineer, select | 6.965 s | 530.051 MiB |
| 06 | automl, predict_batch | 42.690 s | 1603.586 MiB |
| 07 | explain, fairness | 10.754 s | 1586.117 MiB |
| 08 | simulation | 0.063 s | 1195.984 MiB |
| 09 | category_graph | 5.511 s | 1196.375 MiB |
| 10 | dag | 0.875 s | 1208.527 MiB |
| 11 | register, drift | 4.021 s | 1591.988 MiB |
| 12 | report, html_export | 4.330 s | 1257.203 MiB |
| 13 | copilot | 0.035 s | 1243.469 MiB |
| 14 | ridge, supervisory_single, supervisory_batch | 6.234 s | 1260.418 MiB |

Machine-readable evidence:

- [Diamond measurements](benchmarks/automl_refit/diamonds-refit-r1.json)
- [Flight measurements](benchmarks/automl_refit/flights-refit-r1.json)
- [Independent calculations](benchmarks/automl_refit/independent_checks.json)

## Remaining memory work

Fitted candidates intentionally remain available to consumers. A bounded
retention policy needs explicit handling for model selection, reports and Studio
handoffs. Deep-model cloning and model deserialization remain separate work.
An isolated CPython probe showed that constructing `BytesIO` over existing
immutable bytes does not itself copy the payload; replacing that wrapper without
further profiling would not address the observed loading peak.
