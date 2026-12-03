# Documentation Verification Report

**Scope:** review of OmniForge guides/handbooks against source for v4.0.0.
**Method:** read source, compare against `docs/user_guide.md`, `docs/architecture.md`, `docs/api_reference.md`.
**Rule:** code is authoritative. Every row below is a verified discrepancy with the
implementation site.

---

## 1. Confirmed documentation defects

| # | Location | Doc claim | Source reality | Severity |
|---|---|---|---|---|
| 1 | `docs/user_guide.md` §5 Studio 09 "Request Schema (`TwinControlReq`)" | `n_x` — "State dimension (1–16)"; `n_u` — "Control dimension (1–8)" | `api/studios/schemas.py`: `n_x: Literal[2]`, `n_u: Literal[1]`. Only the double-integrator twin is exposed; the API validates nothing else. | **High** — a caller following the guide sends `n_x=3` and gets an unexplained 422. |
| 2 | `docs/user_guide.md` §5 Studio 14 "Tolerance Rules" table | Max % Error formula: `\|y − ŷ\| / max(\|y\|, ε) × 100%` | `supervisory_monitor.py::_absolute_percentage_errors`: denominator is `\|y\|` with eligibility `magnitude > 0`; non-eligible rows become `NaN`, **not** `y/ε`. There is no epsilon flooring. | **High** — the documented formula silently changes semantics (epsilon flooring would inflate percentage error near zero-crossings instead of excluding them). |
| 3 | `docs/user_guide.md` §12.2 "Studio Endpoints (Workbench)" | Table lists e.g. `/s00/ingest`, `/s04/diagnostics`, `/s05/features`, `/s06/run`, `/s07/advanced`, `/s08/causal`, `/s10/dag`, `/s12/report` | Actual routes (grep of `api/studios/*.py` + `api/workbench.py`): `/s00/data_relationships`, `/s04/eda`, `/s04/hypothesis`, `/s05/engineer`, `/s05/select`, `/s06/automl`, `/s06/nonparametric`, `/s06/deep-learning`, `/s07/explain`, `/s07/fairness`, `/s08/forecast`, `/s08/causal`, `/s08/optimize`, `/s08/simulate`, `/s10/run`, `/s12/compile`, `/s12/export/{fmt}`, `/s02/clustering`, `/s02/anomaly`, `/s01/upload`, `/s01/quality`, `/s14/quick-train`, `/s14/evaluate-*`, etc. | **High** — most paths in that table do not exist; automated clients will 404. |
| 4 | `docs/user_guide.md` §13.3 / §8.3 keyword-routing and tool examples | `POST /s13/chat` routes to all 24 tools; `list_studios` returns "all 15 OmniForge Workbench studios and routes" | `copilot/tools.py::tool_list_studios` hard-codes a canonical map whose *names* are wrong relative to the SPA routes (`s00` = "Data Relationships" → `/s00/data_relationships`; `s03` = "Industry Domains" → `/s03/catalog`; `s04` = "EDA & Hypothesis" → `/s04/eda`; `s14` = "Algorithm Catalog" → `/s14/models`). The discovered endpoint union is attached, so *routes* are correct, but the human-readable labels are stale. | Medium — the response contains correct endpoints but misleading names. |
| 5 | `docs/user_guide.md` §5 Studio 12 | "14 available chapters" / "up to 14 customizable report sections" | Verified: `REPORT_SECTIONS_CATALOG` has exactly 14 entries. ✔ **Confirmed correct.** | — |
| 6 | `docs/user_guide.md` §10.1 "Modified Z-Score (MAD)" S01 row | `Mᵢ = 0.6745 · (xᵢ − median)/MAD` (attributed to Studio 01) | Studio 01's cleaner fence uses `1.4826 · MAD` scaled by the shared `outlier_threshold` (default 1.5): `[median ± 1.5 · 1.4826 · MAD]`. The **0.6745 · MAD⁻¹** form with a **3.5** cutoff is the *intake auditor* (Studio 00), not the cleaner. | Medium — same statistic, different constant and different studio. |
| 7 | `docs/user_guide.md` §2.2 + README install snippets | `pip install -e ".[api,ui,reporting,data,forecasting,deep,boosting,automl,responsible,build,dev]"` | AGENTS.md §3 specifies the CI-matched install: `pip install -e ".[dev,api,ui,reporting,data,forecasting]"`. `deep`/`boosting`/`automl`/`responsible`/`build` are real extras but are **not** the tested set. | Medium — untested combination; documented as if canonical. |
| 8 | `docs/user_guide.md` §6.2 "DriftedFeature.delta_prediction" | described as "Delta-SHAP attribution" | `mlops/root_cause.py` computes the C5 attribution as an **antithetic interventional** replacement (`analyze_study_cohorts` in `api/studios/root_cause.py`); the "Delta-SHAP" name is legacy wording. `root_cause_score_method` = `heuristic_drift_attribution_and_graph_position`; `graph_method` = `pooled_partial_correlation_with_temporal_onset_hypotheses`. | Medium — attribute is a heuristic ranking, not a SHAP estimate; naming implies more rigor than delivered. |
| 9 | `docs/user_guide.md` §6.2 "CausalDiscovery" | "PC skeleton: partial correlation CI test, α = 0.05, max conditioning set size = 2" | `RootCauseReq.max_cond_set_size` default 2, range 0–4; `alpha` clipped to `[0.001, 0.2]`. ✔ default matches, but the doc omits that alpha is configurable and that cycles are broken on the weakest-orientation edge. | Low. |
| 10 | `docs/user_guide.md` §10.1 "Penalized B-Spline GAM" | `ŷ = β₀ + Σⱼ Σₘ wⱼₘ Bⱼₘ(xⱼ) + λ\|w\|₂²` | Correct additive form; the penalty is inside the **ridge objective** (`\|y − Bw\|² + α\|w\|²`), not added to ŷ. knots are `"quantile"` with `extrapolation="linear"`, `include_bias=False`; alpha tuned over `{0.2,1,5,20}` on a leak-free inner split. | Low — the doc's "+λ‖w‖²" in the prediction equation is a category error (penalty is in fitting, not in ŷ). |
| 11 | `docs/user_guide.md` §10.1 "Nadaraya-Watson" | `ŷ(x) = Σ exp(−\|x−xᵢ\|²/(2h²))·yᵢ / Σ exp(...)` | ✔ Matches `models/nonparametric.py`. Additional facts the doc omits: `max_anchors=800` subsampling for inference, log-sum-exp stabilization, Silverman initial bandwidth then inner-split tuning. | Low. |
| 12 | `docs/user_guide.md` §5 Studio 07 | "EEOC 4/5ths rule: DI in [0.80, 1.25] is compliant" | ✔ consistent with the fairness gate enforced in `mlops/registry.py` (blocks Production promotion when `fairness_passed is False` unless `override_reason` is supplied). **Confirmed correct.** | — |
| 13 | `docs/user_guide.md` §7.1 MPC objective | `Σ \|\|H x̂_{t+k\|t} − r\|\|_Q² + \|\|u\|\|_R²` | The `H` matrix does not exist in code. Cost is `Σ (x_{k+1} − r_k)ᵀ Q (x_{k+1} − r_k) + u_kᵀ R u_k` with independent decision coords `(U, X)`; state dynamics are equality constraints. `stage_cost_state="prior_state"`. | Medium — the `H` matrix is fiction; readers cannot reproduce the QP. |
| 14 | `docs/user_guide.md` §7.2 | "R defaults to eye(n_x) [FIXED: was n_x]" | `__init__` default `R=None` → `eye(n_u)`. ✔ Fix confirmed. | — |
| 15 | `docs/architecture.md` §1 | "24 deterministic Copilot tools (14 base + 10 Phase 6 C4)" | Tool names in `copilot/tools.py` include all 24 documented tools; no duplicate or missing tool found in the registration block. ✔ **Confirmed correct** (count). | — |
| 16 | `docs/user_guide.md` §5 Studio 06 layer 2 table | "5 True Non-Parametric Analytical Models" with closed forms | All five classes verified in `models/nonparametric.py`. ✔ **Confirmed correct.** | — |
| 17 | `docs/user_guide.md` §10.2 PSI thresholds | "< 0.10 stable, 0.10–0.25 moderate, ≥ 0.25 major" | `DriftDetector`: `CRITICAL` iff PSI ≥ 0.25; `WARNING` iff PSI ≥ 0.10 **or** KS p < ks_alpha. The "or KS" alternative is undocumented. | Medium — a caller reading only PSI will misread a WARNING raised by KS. |
| 18 | `docs/user_guide.md` §14.1 | "v4.0.0 Fix: detect() now uses `pd.api.types.is_string_dtype`" | Consistent with `core/security.py` PII guard detection over string-typed columns. ✔ **Confirmed correct** (as documented). | — |
| 19 | `docs/user_guide.md` §12.1 | Base URLs: API 8000, Workbench 8501, Swagger `/docs` | `create_app()` serves REST + compiled SPA on one port; CLI `serve` default 8000, `ui` default 8501, Swagger at `/docs`. ✔ Matches AGENTS.md §3 caveats (CLI `serve`/`ui` default to 127.0.0.1; only `make run-*` and `.env.example` bind 0.0.0.0). | Low — the guide omits the loopback-default caveat. |
| 20 | README + guide version claims | Version 4.0.0 in three places | `pyproject.toml`, `src/omniforge/version.py`, `frontend/package.json`. ✔ Aligned (per AGENTS.md §1). | — |
| 21 | `docs/user_guide.md` §5 Studio 06 layer 1 | Native engines named `native_stacking`, `native_multilayer_stacker`, `native_evolutionary`, `native_fast_gbdt` | `automl/backends.py::probe_automl_backends` registers `omniforge_native`, `multi_layer_stacker`, `evolutionary`, `meta_bayesian`. **No** `native_stacking` or `native_fast_gbdt` id exists. | **High** — a client selecting `backend="native_stacking"` falls back or errors. |
| 22 | `docs/user_guide.md` §5 Studio 07 and §10.2 | "EEOC 4/5ths rule: DI in `[0.80, 1.25]` is compliant; < 0.80 violation" | `evaluation/fairness.py`: DI $= \min_g r_g / \max_g r_g$ (`disparate_impact_min=0.80`); the auditor raises **only** when DI $< 0.80$. **There is no 1.25 upper bound** and DI $> 1$ is never flagged. | **High** — implies a two-sided gate that does not exist; a reviewer would wrongly expect a >1.25 block. |
| 23 | `docs/user_guide.md` §10.1 "Silhouette / CH / DB" rows | Formulas only | Implementation matches, **but** adds important conditional behaviour the doc omits: noise label $-1$ removed; all three return `None` unless $2 \le k < n$ and at least one feature has positive range; DB returns `None` if two centroids coincide; silhouette subsampled at 4000 rows with per-cluster retention. | Medium — a `null` metric is not a failure but a documented ineligibility. |
| 24 | `docs/user_guide.md` §9.3 "All 17 Statistical & Hypothesis Tests" | says "reproduced in Studio 04 section above" | The Studio 04 table lists 11 test families; `eda/statistics.py` also implements Ljung–Box, stationarity/ADF (with MacKinnon fallback), Jarque–Bera, McNemar, Fisher exact, distance correlation, and Friedman–Nemenyi. **Friedman–Nemenyi is not mentioned anywhere in the guide.** | Medium — understates the test surface by ~7 tests. |
| 25 | `docs/user_guide.md` §5 Studio 08 "Forecasting" | no interval-calibration math | `forecasting/engine.py` implements Diebold–Mariano (HLN 1997), rolling-origin split-conformal calibration, interval score, and the rolling-vs-fixed comparison. Only the "≥19 errors per lead" sentence appears. | Medium — the calibration method is undocumented, so its guarantees cannot be assessed. |
| 26 | `docs/user_guide.md` §10.1 "PDP / ICE" and §5 Studio 07 | silent on caps | PDP grid is `linspace(q05, q95, 15)` over the **first 200 rows only**; permutation $B=5$; SHAP `n_samples=64` with background $\min(N,50)$. Omitting caps makes the reported plots look exhaustive. | Low. |
| 27 | `docs/user_guide.md` §7.2 `run_closed_loop` | "record trajectory" | `TwinControlReport` also carries `step_feasibility`, per-step `telemetry` (`prior_state`, `predicted_state`, `posterior_state`, `applied_control`, bound violations), `bound_tolerance=1e-6`, `constraint_scope`, and `stage_cost_state="prior_state"`. The doc's field list is incomplete. | Low. |

---

## 2. Math verified as correct (selected)

| Formula | Source |
|---|---|
| PSI with open outer bins, $10^{-6}$ floor, renormalization (non-negative) | `mlops/drift.py::compute_psi` |
| Wasserstein-1, base-2 JS divergence clipped to [0,1] | `mlops/drift.py::compute_jensen_shannon_divergence` |
| Silhouette / CH / DB with noise-label removal and `None` fallbacks | `evaluation/metrics.py::clustering_metrics` |
| Sortino TDD = $\sqrt{\frac{1}{N}\sum \min(0, r_i - \mathrm{MAR})^2}$ | `evaluation/metrics.py::financial_metrics` |
| Log-space max drawdown, exact geometric CAGR, Calmar | `evaluation/metrics.py::financial_metrics` |
| BH / Holm / Bonferroni adjusted p-values | `eda/statistics.py::adjust_p_values` |
| Pooled-SD Cohen's $d$ | `eda/statistics.py::cohens_d` |
| Uncorrected-Pearson Cramér's $V$ | `eda/statistics.py::cramers_v_pearson` |
| Cinelli–Hazlett (2020) $RV_q$, $RV_{q,\alpha}$ | `causal/inference.py::compute_sensitivity_bounds` |
| AIPW doubly-robust ATE, influence-score SE | `causal/inference.py` |
| Markowitz with Ledoit–Wolf shrinkage, PSD projection | `optimization/solvers.py::optimize_portfolio` |
| MPC objective, exact gradient $2(X-r)(Q+Q^\top)$, $2U(R+R^\top)$ | `simulation/closed_loop.py::_objective_grad` |
| Slack penalty $\rho(\sum s + \sum s^2)$, gradient $\rho(1+2s)$ | `simulation/closed_loop.py` Stage 2 |
| Antithetic signed attribution $\phi_j$ | `api/studios/root_cause.py::analyze_study_cohorts` |
| Iglewicz–Hoaglin modified Z (0.6745 / 3.5) in **intake** | `data/intake_audit.py:175-178` |
| 6-D quality score with renormalized effective weights | `data/quality.py::DataQualityProfiler` |
| 14 report sections | `reporting/sections.py::REPORT_SECTIONS_CATALOG` |

---

## 2b. Copilot `list_studios` canonical labels vs actual routes

`copilot/tools.py::tool_list_studios` hard-codes a canonical list; the *routes* are
union-merged with discovered workbench routes, but the human-readable names are stale
relative to the SPA (`frontend/src/types.ts`). Verified actual route prefixes:

| Studio | Copilot canonical name | Copilot canonical route | Actual anchor route(s) |
|---|---|---|---|
| s00 | Data Relationships | `/s00/data_relationships` | `/s01/upload`, `/s01/sql/load`, `/s01/access/load`, `/s01/load-sample` |
| s01 | Data Ingestion & Cleaning | `/s01/clean` | `/s01/quality`, `/s01/profile`, `/s01/clean`, `/s01/undo` |
| s02 | Unsupervised Mining | `/s02/mining` | `/s02/clustering`, `/s02/anomaly`, `/s02/mining` |
| s03 | Industry Domains | `/s03/catalog` | ✔ `/s03/catalog`, `/s03/run` |
| s04 | EDA & Hypothesis | `/s04/eda` | ✔ `/s04/eda`, `/s04/hypothesis` |
| s05 | Feature Engineering | `/s05/engineer` | ✔ `/s05/engineer`, `/s05/select` |
| s06 | AutoML & Pareto | `/s06/automl` | ✔ `/s06/automl`, `/s06/nonparametric`, `/s06/deep-learning` |
| s07 | Explainability & Fairness | `/s07/explain` | ✔ `/s07/explain`, `/s07/fairness` |
| s08 | Forecasting & Causal | `/s08/forecast` | ✔ plus `/s08/causal`, `/s08/optimize`, `/s08/simulate` |
| s09 | Vision, NLP & Digital Twin | `/s09/twin-control` | ✔ plus `/s09/nlp`, `/s09/vision`, `/s09/graph`, `/s09/recommend`, `/s09/survival` |
| s10 | Pipeline Orchestration | `/s10/run` | ✔ |
| s11 | MLOps & Drift | `/s11/overview` | ✔ plus `/s11/register`, `/s11/promote`, `/s11/rollback`, `/s11/drift`, `/s11/root-cause` |
| s12 | Executive Reporting | `/s12/compile` | ✔ plus `/s12/catalog`, `/s12/export/{fmt}` |
| s13 | AI Copilot | `/s13/chat` | ✔ |
| s14 | Algorithm Catalog | `/s14/models` | ✔ plus `/s14/equations`, `/s14/quick-train`, `/s14/evaluate-*`, `/s14/root-cause`, `/s14/export/{fmt}` |

Note s00 and s01 are **swapped** relative to the CRISP-DM numbering used everywhere else
(s00 is ingestion, s01 is cleaning). The label "Data Relationships" for s00 and
"Data Ingestion & Cleaning" for s01 follow the route string, not the guide's studio
semantics.

## 3. Fixes applied in this change

The following defects were corrected **in place** in `docs/user_guide.md`:

| # | Fix applied |
|---|---|
| 1 | `TwinControlReq` table rewritten: `n_x: Literal[2]`, `n_u: Literal[1]`, added `state_mode`, length constraints per field, and a note that arbitrary twin dimensions are SDK-only. |
| 2 | Max % Error rule replaced with the eligibility-gated definition ($\lvert y_i \rvert > 0$, zero rows excluded as `NaN`, explicitly "never $y/\varepsilon$"). |
| 3 | §12.2 endpoint table replaced with the **actual registered routes** from `api/workbench.py` + `api/studios/*.py`, including permission dependencies. |
| 21 | Native AutoML engine IDs corrected to `omniforge_native`, `multi_layer_stacker`, `evolutionary`, `meta_bayesian`. |
| 22 | EEOC line corrected: the auditor enforces only the **lower** bound DI $< 0.80$; there is no 1.25 upper bound. |
| — | §10 now links the new canonical `docs/handbook/studio-mathematics.md` and this report. |

## 4. Remaining recommendations (not applied here)

1. **Drift status.** Document that a WARNING can be raised by KS $p <$ `ks_alpha`
   even when PSI $< 0.10$; the guide currently presents PSI bands as the whole rule.
2. **Rename `delta_prediction` docs** from "Delta-SHAP" to "antithetic interventional
   attribution (heuristic)"; `root_cause_score_method` is a ranking heuristic, not a
   probability.
3. **Move the 0.6745 / MAD 3.5 rule** to the Studio 00 intake section; keep the
   `1.4826 · MAD · t` fence in Studio 01.
4. **Remove the `H` matrix** from the MPC objective in the guide; state the QP in
   `(U, X)` coordinates with dynamics as equality constraints.
5. **Align install extras** between README/user guide and AGENTS.md §3.
6. **Expand §9.3** to the actual test surface (adds Ljung–Box, ADF/stationarity,
   Jarque–Bera, McNemar, Fisher exact, distance correlation, Friedman–Nemenyi).
7. **Document forecast interval calibration** (Diebold–Mariano, rolling-origin
   split-conformal, interval score) — partly covered by the new handbook.
8. Consider **raising `TwinControlReq`** to a genuine `n_x`/`n_u` range if arbitrary
   dimensions are a product goal; the class docstring implies a generic MPC while the
   schema hard-codes the double integrator.
9. Add the **canonical handbook** to the docs index (`README.md`) so readers find it
   without going through the user guide.

---

*Prepared for the OmniForge maintainers. All rows cite the implementation site.*
