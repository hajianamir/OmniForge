# Settings and seed propagation — first audit slice

Baseline: merged PR #39 (`ca007c82ea860c6e5906032002c53f9c9124ed16`).
This work does not reopen the four verified remediation phases. It inventories runtime setting consumers and verifies the first seed boundary, not global determinism or optional backend completeness.

## Runtime settings inventory

Start at [`get_settings()`](../src/omniforge/config/settings.py) and follow its callers and any settings objects they pass downstream. A Pydantic declaration, `.env.example` entry, or YAML key is not evidence that a runtime uses it. `get_settings()` reads defaults and `OMNIFORGE_` environment variables and caches the result. `config.loader` is a separate SDK composition path (YAML, environment, dotlist); it is not invoked implicitly by the two REST routes below. The launcher can load `.env`; invoking Uvicorn directly does not load it by default. Set the process environment before application startup. Some components read environment variables independently of Pydantic settings.

| Setting/group | Observed runtime consumer or disposition |
| --- | --- |
| `default_tenant_id` | `api.auth` and `core.security` for default principal/tenant context; registry and continuous-training audit fallbacks. |
| `paths.workspace_dir` | Tenant registry/tracker/feature store, background job default database, workspace sessions, data version store, managed demo SQL database and permitted local database roots. |
| `paths.artifact_store_dir`, `tracking_db_path`, `registry_db_path` | SDK [`ExperimentTracker`](../src/omniforge/mlops/tracking.py) and [`ModelRegistry`](../src/omniforge/mlops/registry.py) constructor defaults. Explicit constructor paths override them. Workbench supplies its own per-tenant paths. |
| `paths.feature_store_dir`, `audit_log_path` | Workbench default-tenant feature store, and audit sinks in auth/security and MLOps respectively. Standalone `LocalFeatureStore()` derives its default separately from `workspace_dir`. |
| `paths.cache_dir` | Included in explicit `ensure_workspace_dirs()`; no application cache consumer found. |
| `jobs.*` | [`_ConfiguredJobManager`](../src/omniforge/api/jobs.py) configures concurrency, queue depth, history, worker timeout and SQLite status path. |
| `api.{cors_*,rate_limit_*,max_request_body_bytes,csp_report_only_*,hsts_*}` | [`create_app()`](../src/omniforge/api/main.py) configures middleware/rate limiting; the Workbench upload helper also reads the body size cap. |
| `api.host`, `api.port`, `ui.*` | Typed fields not used for binding or frontend presentation in the traced runtime. CLI flags and launcher/container environment variables without the nested delimiter are separate controls. |
| `security.jwt_*`, `security.api_key`, `security.auto_bootstrap_local_ui` | [`api.auth`](../src/omniforge/api/auth.py) builds the JWT manager and resolves API keys and local bootstrap policy. Signing and encryption key resolvers also recognize nested environment names directly, not by reading the typed fields. This inventory does not change any security policy. |
| Remaining `security.*` | No typed reader found for feature toggles or `compliance_profiles`. Existing application controls must not be inferred to turn off because a field is declared or set. |
| `environment`, `debug`, `domain_overrides` | Composition stores/logs some values. Production security reads `OMNIFORGE_ENVIRONMENT`/`ENVIRONMENT` directly; no runtime behavior inferred from the typed `debug` or `domain_overrides` fields. Domain YAML also has separate resource loading. |
| `logging.*`, `compute.*`, `carbon.*`, `data.*`, `modeling.*`, `automl.*`, `mlops.*`, `copilot.*` | No typed runtime consumers found in this pass. Dedicated algorithms, constructors, request schemas and direct environment variables can still implement similar knobs. In particular, `modeling.always_compare_baselines` does not control the baseline invariant. |
| `random_seed` | Before this slice, no runtime reader of the typed setting. Now consumed by `POST /api/v1/automl/train` and `POST /api/v1/forecast/run`. These are separate from Studio routes. |

## Seed verification and limits

- **REST native AutoML**: the configured seed reaches outer randomized allocation, seeded validation allocation, reference estimators, and the native search's existing seed-bearing internals. Tests inspect actual partitions against an independently computed positional oracle and inspect the fitted regression reference tree's `random_state`. They do not verify all native search adapters.
- **REST forecast**: calendar order remains chronological; the seed reaches the fitted scikit-learn Random Forest used by the ML forecaster. The test observes actual training calls in the tournament, not only constructor arguments. Deterministic statistical baselines need not change when the seed changes.
- **Range and compatibility**: `OMNIFORGE_RANDOM_SEED` accepts unsigned 32-bit integers with default 42. Reject invalid values at settings validation. For random, stratified, and grouped partitions, the derived validation seed is `(seed + 1) mod 2^32`; the original seed still determines the holdout. No seed or split protocol is retroactively applied to saved workspaces. Explicit SDK per-run options are unchanged; neither REST request adds a seed override.
- **Not a bitwise replay promise**: wall-clock search budgets, library versions, parallel fitting, optional backends, and shared global RNG calls may affect repeatability. Neither differing forecast output for every seed nor deterministic behavior across workers/devices is asserted.

## Regression evidence

The same 12 checks ran against separately installed baseline and candidate wheels on CPython 3.12 with locked dependencies. The baseline passed both default-seed REST checks and the SDK storage check. It failed both non-default seed cases on each route, both invalid-setting checks, and all three maximum-seed validation allocation checks. The candidate passed all 12.

```bash
python -m pytest -q tests/e2e/test_rest_runtime_seed.py \
  tests/unit/test_split_seed_boundaries.py tests/unit/test_runtime_settings_consumers.py
```

The full Python suite passed on both wheels: **1,225 passed** on baseline and **1,237 passed** on the candidate. Both skipped the same four checks: two require PyTorch, one requires live Redis, and one requires a staged installer payload. Ruff, mypy, and `git diff --check` also passed on the candidate.

## Next audit slices

1. Trace Workbench split-seed defaults, saved lock precedence, and request-level overrides before wiring them. Studio 06 has fixed allocation and capping draws in the deep path; Studio 14 has fixed fallback allocation and estimator seeds. Studio 08 uses a separate Workbench forecast route; its Monte Carlo path already takes a request seed.
2. Verify the explicit `AutoMLBackendHub.run(random_seed=...)` contract downstream of the Workbench boundary. Source passes a seed to TPOT (`random_state`), H2O/FLAML/auto-sklearn (`seed`), and native/stacker paths; that is not runtime verification. AutoGluon currently places the seed in the wrapper but does not pass it to `TabularPredictor.fit`. Meta-feature warm start has a fixed decision-tree probe. Audit actual estimator and fold inputs, usable seed ranges, fallback metadata and concurrency independently before claiming closure.
3. Audit CLI and SDK entry points separately. `cli/main.py` constructs `AutoMLPipelineSearch` without a seed; `pipelines/builder.py` has a fixed fallback split seed; `evaluation/robustness.py::nested_cv_evaluate` uses fixed seeds for fold allocation and estimator fits. Standalone ensembles have additional seed offsets that were not changed here. Resolve typed but unused settings individually and verify configuration precedence for each entry point.
