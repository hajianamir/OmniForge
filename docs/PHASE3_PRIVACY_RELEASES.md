# Phase 3 B15: privacy releases (differential privacy and k-anonymity)

This page covers one Phase 3 slice of the [plan](ADVANCED_FEATURES_IMPLEMENTATION_PLAN.md#phase-3--governed-data-and-operational-decisions):
**B15, privacy releases**. It records the SDK contract, the guarantees each mechanism
actually provides, what was verified locally, and — importantly — what is **not** claimed.
It does not close the other Phase 3 slices (B5/B10/B21/B22, B12/B13/B14, B16/B18/B19/B20).
Hosted CI for this slice is recorded below; that is a gate result, not a release sign-off.

## The separation this slice exists to enforce

The plan requires that differential privacy and ``k``-anonymity be *distinct* mechanisms
rather than two names for one implementation. The SDK keeps them in two modules with
different return types and different guarantees:

| | `omniforge.privacy.differential_privacy` | `omniforge.privacy.k_anonymity` |
| --- | --- | --- |
| Guarantee | `(epsilon, delta)`-DP under bounded row replacement | every released quasi-identifier class has at least `k` rows |
| Randomized | yes — noise from a seeded `numpy` generator | no — deterministic generalization and suppression |
| Budget | consumes a fail-closed `PrivacyBudgetLedger` | consumes nothing |
| Output | one noisy scalar or histogram vector | a released table with suppressed-row counts |
| Failure mode | refuse the release when the budget is exhausted | refuse the release when a category has no declared generalization, or drop whole classes |

A `k`-anonymous table is **not** `(epsilon, delta)`-DP for any `epsilon`, and this slice
never presents it as such. It bounds class size, not an adversary's posterior; homogeneous
attributes and background knowledge can still single out a row.

## What is implemented

### Differential privacy

- `LaplaceMechanism(epsilon)` — releases `f(D) + Lap(0, S_1/epsilon)`, `epsilon`-DP.
- `GaussianMechanism(epsilon, delta)` — analytic Gaussian mechanism (Balle and Wang,
  2018). Calibration inverts the published profile
  `delta(t) = Phi(t/2 - eps/t) - exp(eps) Phi(-t/2 - eps/t)` for `t = sensitivity/sigma`
  by bisection. Because it inverts the profile rather than the `exp(-eps^2/(2 sigma^2))`
  approximation, it stays valid for `epsilon >= 1`.
- `SensitivitySpec` — the only supported adjacency is explicit bounded replacement
  (`BOUNDED_REPLACEMENT`). `SensitivitySpec.histogram(...)` returns the correct L1 = 2,
  L2 = sqrt(2) for a disjoint histogram (the platform already used 2 in
  `data.synthetic`); an unsupported adjacency string is rejected, so a caller cannot
  silently inherit the incorrect sensitivity of unbounded add/remove adjacency.
- `PrivacyBudgetLedger` — basic **sequential** composition with fail-closed spending.
  `spend()` checks, then commits; a refused spend raises `BudgetExhaustedError`
  (`OmniForge-SEC-DP01`) and leaves both counters and the record list unchanged. Each
  committed record carries a SHA-256 digest over mechanism, query, epsilon, delta and
  sequence index.

### k-anonymity

- `k_anonymity(...)` / `generalize_and_suppress(...)` — hierarchical generalization
  (numeric binning by fixed width, categorical mapping through an explicit hierarchy),
  then whole-class suppression of any class still below `k`. Suppressed rows are counted,
  never masked silently; a class is kept whole or dropped whole.
- Every quasi-identifier needs exactly one declared rule; an unmapped category, a missing
  rule, or a null quasi-identifier fails the release instead of leaking raw values.

## Unsupported, and deliberately not claimed

- **Composition accountants.** Only sequential composition is implemented. There is no
  parallel composition, advanced composition, or Rényi/zCDP accountant.
- **Durability of the budget.** The ledger is an in-process object. It is not a durable or
  distributed budget store, and two independently constructed ledgers do not share a
  budget. Durable accounting needs a transactional store that is outside this slice.
- **Side channels.** Noise comes from `numpy.random.Generator`. There is no constant-time
  implementation and no defence against timing or memory side channels.
- **Sensitivity is a claim, not a proof.** The helpers are small and local; each use is a
  bound a reviewer must check against the actual query. Noise addition cannot rescue a
  wrong sensitivity.
- **`k`-anonymity extensions.** No `l`-diversity, `t`-closeness, or optimal (search-based)
  generalization.
- **Workbench routes, deployment jobs, and installer packs.** This slice adds SDK
  capabilities and tests. It adds no Studio route, background job, or packaging change for
  the privacy extras, and nothing here establishes a deployed privacy service.

## Verification performed

Environment: CPython **3.12.12**, Linux x86-64, base runtime + build + developer locks
installed with `--require-hashes` exactly as the CI `quality-and-tests` job does, plus a
source-built **Redis 7.4.2** service for the live-Redis lane. The interpreter itself was
built from the CPython `v3.12.12` source tag because the sandbox shipped only Python 3.11
(the repository uses PEP 695 `type` statements and requires 3.12). This is a local
verification, not a hosted CI run.

| Gate | Result |
| --- | --- |
| `ruff check src tests` | passed |
| `mypy src/omniforge` | passed (243 source files) |
| `pytest -q tests/unit/test_privacy_release.py` | 25 passed |
| `pytest -q tests/integration/test_privacy_release_workflow.py` | 4 passed |
| Installed-wheel run of both files (outside the source tree) | 29 passed |
| Full `pytest -q tests` (no live Redis) | 1918 passed, 11 skipped |
| Full `pytest -q tests` with live Redis 7.4.2 | **1923 passed, 10 skipped** |
| Live Redis lane (`test_redis_rate_limit.py`) | 1 passed |
| Wheel contents | `omniforge/privacy/{__init__,differential_privacy,k_anonymity}.py` present |
| Wheel SHA-256 (this run) | `025c3b0ec1835be976aa3b7880291102979388b72cda79553c78c5ae9a6780c6` |

### Hosted verification

The commit that introduced this slice ran **all 13 hosted checks green**:
`quality-and-tests` (Python 3.12 in 15m42s and 3.13 in 15m04s), `redis-integration`
(3.12 and 3.13), `phase2-optional-backends`, `e2e`, `selected-mutations`, `lock-verify`,
`build-installer`, `docker-registry-persistence` (amd64 and arm64), `latency-budget`, and
`skill-staleness`. The local full-suite count above was reproduced by the hosted
`quality-and-tests` lane, which installs the base, build and developer locks with
`--require-hashes` and runs the same commands, so this is no longer only a local result.

These checks establish that the slice installs, lints, type-checks, and passes the Python,
browser, Redis, and packaging lanes on the hosted runners. They do **not** constitute an
independent review of the sensitivity bounds or of the composition claim, and they say
nothing about a deployed privacy service.

The 10 skips in the live-Redis run are pre-existing and unrelated to this slice:
2 PyTorch (`test_studio08_forecast_contract`, `test_phase2_remaining_contracts`),
2 `causallearn`, 2 `econml.grf`, 3 `umap`/`pacmap`, and 1 staged installer payload. None
are new privacy tests, and none turned green because a privacy check was skipped.

### What the tests actually check

The tests do not merely call the functions. They compare against independent references:

- **Histogram sensitivity** is brute-forced over random one-row replacements and must
  equal L1 = 2, L2 = sqrt(2).
- **Laplace output** is checked against the inverse-CDF of a fixed uniform draw
  (`log(2u)` / `-log(2(1-u))`), so an `eps/2` or `2*eps` scale error cannot pass. A
  20,000-draw sample checks the variance `2b^2` and symmetry.
- **Gaussian calibration** is checked three ways: (1) it never needs *more* noise than the
  independent classical bound `sqrt(2 ln(1.25/delta)) * Delta / epsilon` for `epsilon < 1`;
  (2) a from-first-principles quadrature evaluates the DP tail condition
  `P_0[S] <= exp(eps) P_1[S] + delta` directly for one-sided and interval sets without
  reusing the calibration profile; (3) monotonicity in `epsilon` and `delta`.
- **Budget ledger** is checked for refused-spend atomicity (no partial commit), boundary
  spendability, deterministic record digests, and rejection of invalid configuration.
- **k-anonymity** is checked for whole-class suppression with reported counts, `k`-satisfaction
  of the released table, determinism, zero budget consumption, and fail-closed handling of
  unmapped categories, missing rules, conflicting rules, nulls, and invalid `k`.

## Reproduce

```bash
ruff check src tests
mypy src/omniforge
python -m pytest -q tests/unit/test_privacy_release.py tests/integration/test_privacy_release_workflow.py
python -m pytest -q tests --tb=short          # full suite
# With a disposable Redis service:
OMNIFORGE_TEST_REDIS_URL=redis://127.0.0.1:6379/0 python -m pytest -q tests/integration/test_redis_rate_limit.py
```
