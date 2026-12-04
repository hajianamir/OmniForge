# OmniForge v4.0.0 — Deep Research Audit Report
## What algorithms, tests, and features to add to become the most advanced analytics platform

**Report only — no code was changed.**
**Method:** 3 specialized expert research agents (algorithms/tests, product/platform, test-QA/UQ rigor) + independent source adjudication by the lead agent. Every recommendation below was **cross-checked against the actual source** to remove false positives — this matters because both my own probes and the agents' claims contained errors that only reading the code resolved (see §0.3).

---

## 0. How to read this / provenance

### 0.1 Adjudication legend
| Tag | Meaning |
|---|---|
| **[VERIFIED-ABSENT]** | Grep/read confirmed **0 real hits** in `src/omniforge` → genuine gap. Highest confidence. |
| **[ALREADY-PRESENT]** | Confirmed in source → **do not re-propose**. Listed to save future agents effort. |
| **[NOISY]** | Term matches but is substring/lexical noise, not the capability. |

### 0.2 The platform is already very broad (do not "improve" these by adding a duplicate)
Grounded inventory: 207 Python modules, 15 CRISP-DM studios (s00→s14), 19 top-level packages, ~124 test files.
- **Modeling:** classical, 10 deep archs (MLP, CNN1D, RNN/LSTM, tabular Transformer, **TabNet, ResNet-tabular, GNN, Graph autoencoder, Autoencoder, Multimodal fusion**), Voting/Stacking, survival (KM/CoxPH), hybrid recommender, anomaly, clustering, non-parametric suite (GAM/kernel/KNN/isotonic), link prediction, association/subgroup/sequential mining + FP-growth.
- **Causal:** AIPW/IPW/PSM/DML/IV-2SLS, **DiD + clustered DiD**, propensity overlap/clipping/SMD, refutations (placebo/permuted-treatment), sensitivity bounds, DoWhy GML export, **S/T/X-learner CATE** (`inference.py:607,615,621`).
- **AutoML:** native engines + external adapters, **Bayesian/GP-UCB + Optuna HPO** (`automl/optimizer.py`), evolutionary NAS, **Caruana greedy ensembling** (`automl/backends.py:343 _caruana_greedy_weights`), baseline-first, Pareto frontier, carbon/latency budget gates.
- **Forecasting:** ARIMA/ETS/Theta/Croston/Fourier, ML, **DeepForecaster with nbeats/patchtst/tft architectures** (`deep_forecast.py:19 _DIRECT_ARCHITECTURES`), foundation zero-shot with **quantile distributions**, hierarchical reconciliation, **Diebold-Mariano** (`engine.py:82`), sMAPE.
- **UQ/eval:** split conformal (`robustness.py:18`), **APS + grouped/Mondrian + ACI + Venn-Abers**, ProbabilityCalibrator, calibration/ECE, deflated Sharpe, fairness **with 95% CIs + parity p-values** (`fairness.py:404-406`), paired comparison, backtesting, **PurgedTimeSeriesSplit + CombinatorialPurgedKFold + PBO/CPCV**, KNN-Shapley data valuation.
- **Tests/stats:** ADF/KPSS, Shapiro, Jarque-Bera, Anderson-Darling, Levene, χ², VIF, Ljung-Box, McNemar, Fisher, Friedman-Nemenyi, **FDR/BH + Bonferroni** (`statistics.py:15,112`), **cohens_d** (`:1145`), **rank_biserial** (`:478`), **two_sample_power_sample_size** (`:1164`), distance correlation, Cramér's V.
- **Drift:** PSI, KS, Wasserstein, JS, χ², Page-Hinkley, ADWIN.
- **Infra/governance:** JWT+RBAC/ABAC, tenant isolation, CSRF, SSRF w/ DNS-rebinding pinning, read-only SQL authorizer, restricted unpickler, HMAC-signed artifacts, AES-256-GCM, **append-only hash-chained audit w/ RFC 9162 anchor**, GDPR/HIPAA/SOX validator, carbon tracker, PII guard, model cards, DAG pipelines + content-addressed caching, Feast feature store, 18 domain plugins, ONNX serving.

### 0.3 False-positive corrections (evidence the adjudication mattered)
- **My own probes were wrong:** I first reported "no Bayesian HPO," "no quantile forecasting," "no cohens_d/power analysis," "DP exists." Reading source proved **Bayesian HPO exists, quantile forecasting exists, cohens_d + power analysis exist, and DP does NOT exist.**
- **Agent claims corrected:** `stats-algo` proposed N-BEATS/PatchTST as gaps — they **already exist** (`deep_forecast.py:19`). It flagged causal-forest/ASHA/Bayesian-AB as present-adjacent — they are **[VERIFIED-ABSENT]** (hits were noise: `honest` in docs, `ash` in `hashable`).
- **Substrings that are NOT capabilities:** `rag`→`storage`, `ray`→`array`, `story`→`history`, `river`→`derived`, `eval`→`validation`. "RAG", "Ray", "River" (online ML) are **not** implemented despite term hits.

---

## 1. CONSOLIDATED VERIFIED GAP TABLE

### A. Algorithms & statistical methods
| # | Item | Status | Effort | Differentiator? |
|---|---|---|---|---|
| A1 | **Causal discovery (PC / GES / NOTEARS/DAGMA)** — no discovery exists today; only estimation given a confounder set | [VERIFIED-ABSENT] | L | ★★★★★ |
| A2 | **Causal forest / GRF honest trees** — nonparametric CATE with valid CIs | [VERIFIED-ABSENT] | L | ★★★★★ |
| A3 | **R-learner + DR-learner** — only S/T/X exist | [VERIFIED-ABSENT] | M | ★★★★☆ |
| A4 | **Synthetic Control (Abadie) + Synthetic DiD** — only DiD/clustered-DiD | [VERIFIED-ABSENT] | M | ★★★★☆ |
| A5 | **Mediation (NDE/NIE) + E-value** — sensitivity bounds exist, no decomposition / E-value framing | [VERIFIED-ABSENT] | M | ★★★★☆ |
| A6 | **Cliff's delta + Hedges' g** — cohens_d exists but is biased small-n / invalid ordinal | [VERIFIED-ABSENT] | S | ★★★☆☆ |
| A7 | **Randomization/permutation inference for ML metrics** (ΔAUC label-swap exact test) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| A8 | **Anytime-valid sequential CIs + SPRT** — all tests fixed-horizon; peeking inflates error | [VERIFIED-ABSENT] | M | ★★★★★ |
| A9 | **Bayesian A/B** — expected_loss hits are finance-domain KPIs, not Beta-Binomial testing | [VERIFIED-ABSENT] | M | ★★★★☆ |
| A10 | **BCa bootstrap CI** — `_bootstrap_mean_ci` is mean-only percentile; no general BCa/cluster bootstrap | [VERIFIED-ABSENT] | S | ★★★★☆ |
| A11 | **PELT + BOCPD changepoint / structural breaks** — drift has PH/ADWIN, no exact segmentation or run-length posterior | [VERIFIED-ABSENT] | M | ★★★★★ |
| A12 | **Conformalized quantile forecasting + Winkler/MIS** — conformal is i.i.d. tabular, not multi-horizon TS | [VERIFIED-ABSENT] | M | ★★★★☆ |
| A13 | **wRMSE/wMAPE/MASE/M5-aggregation** — sMAPE exists, no weighted competition metrics | [VERIFIED-ABSENT] | S | ★★★☆☆ |
| A14 | **OOD / novelty detection** (Mahalanobis, KNN-density, energy score) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| A15 | **Class/group-conditional conformal coverage audit** — tie UQ to fairness | [VERIFIED-ABSENT] | M | ★★★★☆ |
| A16 | **UMAP / PaCMAP / SIR-SAVE** — no structure-preserving embedding or sufficient dim-reduction | [VERIFIED-ABSENT] | M | ★★★☆☆ |
| A17 | **GARCH/VECM/Johansen/EVT (GPD-POT)** — no volatility/cointegration/extreme-value tail | [VERIFIED-ABSENT] | L | ★★★☆☆ |
| A18 | **Multi-fidelity HPO (ASHA/Hyperband/BOHB)** — Bayesian+Optuna exist, no bandit early-stopping | [VERIFIED-ABSENT] | M | ★★★★☆ |
| A19 | **TOST equivalence / non-inferiority tests** — for "model parity" claims | [VERIFIED-ABSENT] | S | ★★★★☆ |
| A20 | **Cluster-robust / wild-cluster bootstrap SEs** | [VERIFIED-ABSENT] | M | ★★★☆☆ |

### B. Product / platform features
| # | Item | Status | Effort | Differentiator? |
|---|---|---|---|---|
| B1 | **Agentic copilot loop** — `agent.py` is **single-shot** (one `_extract_json_tool_call`, no `max_steps`, no observe→reflect) | [VERIFIED-ABSENT] | M | ★★★★★ |
| B2 | **RAG + vector store** over datasets/model-cards/reports/audit | [VERIFIED-ABSENT] (no faiss/chroma/qdrant/pgvector) | M | ★★★★★ |
| B3 | **Copilot eval harness + guardrails + cost ledger + model router** | [VERIFIED-ABSENT] | L | ★★★★☆ |
| B4 | **NL→analysis with provenance / grounded claims** (FActScore-style, execution accuracy) | [VERIFIED-ABSENT] | L | ★★★★☆ |
| B5 | **Semantic / metrics layer** (governed KPI defs consumed by studios+copilot+experiments) | [VERIFIED-ABSENT] | L | ★★★★★ |
| B6 | **Experimentation platform** — A/B/n, sticky assignment, SRM (χ²), sequential (mSPRT), Bayesian, **CUPED**, guardrails | [VERIFIED-ABSENT] | L | ★★★★★ |
| B7 | **Online / incremental learning** (`partial_fit`, prequential, river) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B8 | **Streaming + point-in-time-correct features** (as-of joins on Feast) | [VERIFIED-ABSENT] | L | ★★★★☆ |
| B9 | **Active learning loop** | [VERIFIED-ABSENT] | M | ★★★☆☆ |
| B10 | **Data contracts** (versioned, enforceable, breaking-change detection) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B11 | **Data diffing** (semantic version diff viewer) | [VERIFIED-ABSENT] | S | ★★★☆☆ |
| B12 | **Contextual bandits** (Thompson/LinUCB + offline policy eval) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B13 | **Decision logs + counterfactual what-if** (replayable decisions) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B14 | **Predict-then-optimize / SDDP stochastic programming** | [VERIFIED-ABSENT] | L | ★★★★☆ |
| B15 | **Differential privacy + k-anonymity toolkit** | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B16 | **SR 11-7 model-risk validation workflow** (dossier + sign-off + challenge log) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B17 | **Compliance evidence automation** (signed, control-mapped bundle) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B18 | **C2PA-style content provenance** for reports/artifacts | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B19 | **Audit-ready bit-exact replay** of any historical run | [VERIFIED-ABSENT] | M | ★★★★★ |
| B20 | **Continuous fairness monitoring** wired into drift/alerting | [VERIFIED-ABSENT] | S | ★★★★☆ |
| B21 | **DuckDB/Polars pushdown engine** (both referenced, not unified) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B22 | **Cross-studio incremental memoization + lineage graph** | [VERIFIED-ABSENT] | M | ★★★★☆ |
| B23 | **GPU/distributed orchestration** (Ray/Dask, lazy-guarded) | [VERIFIED-ABSENT] | L | ★★★☆☆ |
| B24 | **SQL cells / notebook kernel / collaborative sessions (CRDT)** | [VERIFIED-ABSENT] | L | ★★★☆☆ |
| B25 | **Interactive branching narrative + BI export** (Tableau Hyper/LookML) | [VERIFIED-ABSENT] | M | ★★★☆☆ |

### C. Tests / verification / UQ rigor
| # | Item | Status | Effort | Differentiator? |
|---|---|---|---|---|
| C1 | **Property-based testing (Hypothesis)** over the metric/eval layer | [VERIFIED-ABSENT] (0 hits) | M | ★★★★★ |
| C2 | **Mutation testing (`mutmut`) on the numerical/statistical core** | [VERIFIED-ABSENT] (0 hits) | L | ★★★★★ |
| C3 | **Empirical conformal coverage test** (distribution-free bound, MC + binomial CI) | [VERIFIED-ABSENT] (thin) | S | ★★★★★ |
| C4 | **Gradient / finite-difference checks** (MPC/dynamics, learned layers) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| C5 | **Hosmer–Lemeshow + ECE reliability w/ bands** | [VERIFIED-ABSENT] (0 HL) | S | ★★★★☆ |
| C6 | **Sanity-fit tiny-batch overfit** (every catalog model can learn) | [VERIFIED-ABSENT] | S | ★★★★☆ |
| C7 | **Synthetic causal ground-truth recovery + calibrated-null ladder** | [VERIFIED-ABSENT] (extends existing placebo) | M | ★★★★★ |
| C8 | **Schema contracts + referential integrity** (pandera/GX, lazy) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| C9 | **Differential testing vs sklearn/statsmodels golden refs** (extend serving-parity pattern to stats) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| C10 | **Float determinism + bitwise reproducibility + seed-sweep variance** | [VERIFIED-ABSENT] | M | ★★★★☆ |
| C11 | **Shift tests with statistical power analysis** | [VERIFIED-ABSENT] | M | ★★★★☆ |
| C12 | **ONNX numerical parity tolerance test** | [VERIFIED-ABSENT] | S | ★★★★☆ |
| C13 | **Metamorphic / invariance-equivariance tests** (row order, scaling, feature permutation) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| C14 | **Intersectional multi-group fairness w/ CIs + under-shift degradation** | [VERIFIED-ABSENT] (single-attr exists) | M | ★★★★☆ |
| C15 | **Numerical conditioning / stability audit** (ill-conditioned inputs flagged) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| C16 | **Leakage detector weaponized as adversarial test generator** | [VERIFIED-ABSENT] | M | ★★★★☆ |
| C17 | **Serialization round-trip *properties*** (random states, not fixtures) | [VERIFIED-ABSENT] | M | ★★★★☆ |
| C18 | **OpenAPI contract tests (Schemathesis)** | [VERIFIED-ABSENT] (narrow) | M | ★★★☆☆ |
| C19 | **`pytest-benchmark` perf/memory regression gates** | [VERIFIED-ABSENT] (not a dev dep) | M | ★★★☆☆ |
| C20 | **Complexity/memory bounds + flake/deterministic-CI hardening** | [VERIFIED-ABSENT] | S-M | ★★★☆☆ |

---

## 2. TOP-10 HIGHEST-LEVERAGE ADDITIONS (adjudicated)

Selected by: unique value × feasibility × how well each compounds with the **existing governance/leakage/audit spine** (the platform's real moat).

1. **Agentic copilot loop (B1).** Copilot is verifiably single-shot. A `plan→tool(s)→observe→reflect` loop (with `max_steps`, budget, parallel tool calls, trace persistence) turns "one command" into "one objective" — the single biggest felt UX unlock. Keep the offline deterministic planner as fallback to preserve the no-network guarantee.

2. **Property-based + mutation-tested statistical core (C1+C2).** Hypothesis properties over `evaluation/*` (AUROC antisymmetry, MSE≥0, permutation invariance) plus a nightly `mutmut` mutation **score** over the stat core. Virtually no analytics vendor publishes a mutation score — this is a credibility differentiator that coverage cannot provide (coverage can be 100% while every `ddof` bug survives).

3. **Full causal loop (A1+A2+A3+A4+A5).** The single largest algorithmic differentiator. Today: "give me a confounder set and I'll estimate a number." Add PC/GES/NOTEARS **discovery**, causal-forest/GRF + DR-learner **CATE**, mediation + E-value, synthetic control — feeding the existing DoWhy GML export and refutations. Estimation+refutation already exist; closing the loop is high-leverage.

4. **Guarantee-bearing, enforcement-grade UQ (A12+A14+A15 + C3).** Conformalized-quantile *forecasting* with per-horizon coverage, group-conditional coverage audits tied to fairness, and OOD detection that **gates registry promotions**. OmniForge already has APS/Mondrian/ACI/Venn-Abers; extending them from "a metric" to "an enforcement mechanism consistent with the fail-closed philosophy" is rare.

5. **PELT + BOCPD structural-break intelligence (A11).** Fills the offline-optimal-segmentation + Bayesian-online-run-length niche the drift metrics (PH/ADWIN) cannot, and directly feeds retraining triggers in continuous training. Testable to gold standard on piecewise-stationary synthetics.

6. **Always-valid / sequential inference + trustworthy experimentation (A8+A9+B6).** Time-uniform confidence sequences + SPRT + Bayesian A/B + CUPED + SRM detection, wired into backtesting/paired-comparison. Optional-stopping-valid inference is almost never offered and is exactly what an enterprise experimentation surface needs.

7. **Audit-ready bit-exact replay + C2PA provenance (B19+B18).** "Replay any historical run bit-exactly and prove provenance with an interoperable signed manifest." Builds directly on the existing hash-chain/HMAC spine — competitors must retrofit governance to match. Strongest enterprise/regulator differentiator.

8. **Governed semantic layer + DuckDB/Polars pushdown + cross-studio caching (B5+B21+B22).** One governed KPI definition consumed by studios/copilot/experiments/BI, running on a lazy pushdown engine over Parquet with a uniform fingerprint-memoization + lineage-invalidation layer. The biggest *felt* performance + consistency win.

9. **Test-rigor batteries that prove guarantees (C5-C16).** Empirical conformal coverage, synthetic causal ground-truth recovery with a **calibrated null** (placebo p-values KS-tested vs Uniform), tiny-batch overfit sanity, gradient checks, HL/ECE calibration, intersectional fairness-under-shift, leakage-guard-as-adversarial-generator. These convert "we have tests" into "our guarantees are empirically falsified against known truth."

10. **SR 11-7 validation + compliance evidence + DP toolkit (B16+B17+B15).** Converts the existing governance *parts* (model cards, validators, hash-chained audit) into an audit-*passing* product for finance/healthcare buyers: validation dossier with independent-review sign-off, one-click signed evidence bundle, and a real DP/k-anonymity release toolkit (currently the PII guard detects but does not anonymize with guarantees).

---

## 3. TRUE DIFFERENTIATORS vs COMMODITY

**Commodity (already present — do NOT lead with these):** AutoML, GBDT wrappers, SHAP/LIME/PDP, K-Means/DBSCAN, PSI/KS drift, model registry, dashboard/report export, RBAC, model cards, chat-copilot wrapper.

**OmniForge's existing moat (deepen + market):** the **governance spine** — RFC 9162 hash-chained audit, SSRF DNS-rebinding pinning, restricted unpickler, read-only SQL authorizer, HMAC artifacts, tenant isolation, leakage-safe splits, baseline-first invariant. Unusually rigorous for a workbench; verified in source.

**The new differentiators that COMPOUND with that spine:**
1. **Provably-verified numbers** — mutation-scored + property-based stat core, empirical conformal coverage, causal ground-truth recovery with calibrated nulls. "Our guarantees are falsified against known truth," not just "we have tests."
2. **End-to-end causal intelligence** — discovery→estimation→CATE→refutation→sensitivity→mediation→synthetic-control, all audit-logged.
3. **Enforcement-grade UQ** — OOD + coverage audits that gate promotions, fail-closed.
4. **Replayable, provable provenance** — bit-exact replay + C2PA manifests on the existing hash-chain.
5. **Grounded agentic copilot** — evaluated, guarded, cost-bounded, routed, every claim cited.
6. **Correct real-time ML** — online learning with point-in-time guarantees wired to drift.
7. **Trustworthy experimentation** — sequential + CUPED + SRM + Bayesian in-platform.

**Positioning thesis:** *"The only workbench where every number is provably verified, every causal claim is falsifiable against known truth, every decision is replayable, and every copilot claim is grounded."*

---

## 4. RECOMMENDED SEQUENCING

- **Quick wins (S, ~1 sprint):** A6 (Cliff's/Hedges'), A10 (BCa), A13 (MASE/wRMSE), A19 (TOST), B11 (data diff), B20 (fairness monitoring), C3 (conformal coverage), C5 (HL/ECE), C6 (tiny-batch overfit), C12 (ONNX parity), C20.
- **Core investments (M):** A7, A8, A9, A11, A12, A14, A15, A18, B1, B2, B7, B9, B10, B12, B13, B15, B16, B17, B18, B19, B21, B22, C1, C4, C7-C17.
- **Flagships (L):** A1-A5 (causal loop), A17, B3, B4, B5, B6, B8, B14, B23, B24, C2 (mutation score, nightly).
- **Dependency order:** semantic layer (B5) → pushdown/caching (B21/B22) → lineage (B22); copilot: loop (B1) → RAG (B2) → eval/guardrails (B3) → provenance (B4); trust track: replay (B19) → C2PA (B18) → SR 11-7/evidence (B16/B17) → DP (B15); experimentation (B6) after semantic layer (B5).

---

## 5. TOOLING / DEPENDENCY NOTES
All new libraries must be **lazy-guarded optional extras** (repo rule: no casual hard deps; raise `DependencyMissingError` only when the user requested that backend; keep `import omniforge` cheap).
- **Test-only (dev extra):** `hypothesis[numpy]`, `mutmut`, `pytest-benchmark`, `schemathesis`, `mapie`/`crepes` (differential oracles), `ruptures` (changepoint), `causal-learn`/`gcastle` (discovery), `econml`/`causalml` (CATE/GRF), `dowhy` (mediation), `pysyncon` (synthetic control), `neuralforecast`/`pytorch-forecasting` (deep forecasting), `pingouin` (effect sizes), `river` (online ML), `umap-learn`/`pacmap`.
- **Version pins [UNVERIFIED]:** every library version in this report is unverified — the expert agents' external fetch windows closed early. The **algorithmic formulations are standard/stable**; confirm each version against PyPI before wiring, and re-check cited papers' latest arXiv versions.
- Keep `version.py` and `capabilities.py` stdlib-only; confirm new capability packs there.

---

## 6. HONEST LIMITATIONS
1. **No code was executed** — findings rest on `glob`/`grep`/targeted reads. Grep is a **lower bound on absence**: a method could theoretically hide in an unread file body, but every [VERIFIED-ABSENT] item was probed with multiple term variants and cross-checked by an independent agent.
2. **External SOTA verification incomplete** — the agents' `web_fetch` windows closed before full 2024-2026 sweeps. All version numbers and recency claims are [UNVERIFIED]. The **absence** findings (the load-bearing part) stand on source grep alone.
3. **Two of three agents needed a follow-up nudge** to deliver after their research windows closed early; all three ultimately produced grounded reports, and the lead independently re-verified their claims rather than trusting them.
4. **Effort tiers are estimates** for a senior team, not quotes.
5. This is a **research/audit deliverable** — no source files were modified.

---

*Prepared by lead agent + 3 specialized expert research subagents. Every "already present" and "absent" claim above was adjudicated against the actual source tree.*
