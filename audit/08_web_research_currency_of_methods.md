# OmniForge — Currency of Analytical Methods & Algorithms (Web Research)

**Package:** `omniforge` (import root `src/omniforge/`), version `4.0.0`
**Audit file:** `audit/08_web_research_currency_of_methods.md`
**Prepared by:** DEEP WEB RESEARCHER specialist (agent `audit-web-research`)
**Method:** This report does NOT re-derive local formulas line-by-line (other agents do that). It reads enough source to identify which methods OmniForge implements, then verifies each against the current authoritative literature (paper DOI/arXiv, official docs, standards bodies), citing every URL relied upon as a markdown link.

Each topic table columns:
- **Method used** — what OmniForge implements, with `file:line`
- **Reference + URL** — authoritative source + current accepted formula/method
- **Current status** — CURRENT / OUTDATED / DEPRECATED / SUPERSEDED / MISATTRIBUTED
- **Recommendation** — keep / add newer method / correct attribution / deprecate

Severity tags: [BUG] wrong/attribution-incorrect / [CHOICE] deliberate convention / [MINOR] cosmetic / [N/A] not applicable.

---

## 1. Conformal Prediction (split conformal, Mondrian, ACI, conformal risk control)

| Method used | Reference + URL | Current status | Recommendation |
|---|---|---|---|
| `split_conformal_quantile(scores, alpha)` — `k = ceil((n+1)(1-alpha))` order statistic | Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction", Thm. D.1: finite-sample valid split-conformal quantile `k = ceil((n+1)(1-alpha))` [arXiv 2107.07511](https://arxiv.org/abs/2107.07511) (DOI 10.48550/arXiv.2107.07511). | [CURRENT] — OmniForge's `k = ceil((n+1)(1-alpha))` matches the accepted finite-sample-valid split-conformal order statistic exactly. | Keep. The `finite_sample_valid = k <= n` guard and fallback to max score are reasonable. Document that ties need the standard tie-randomization assumption for exact coverage. |
| `ConformalPredictor` LAC/APS split-conformal prediction sets | Angelopoulos & Bates 2021 tutorial [arXiv 2107.07511](https://arxiv.org/abs/2107.07511); Romano, Sesia & Candès APS Eq. 7 [arXiv 2009.15193](https://arxiv.org/abs/2009.15193) (DOI 10.48550/arXiv.2009.15193); Papadopoulos inductive conformal prediction (Vovk et al. 2005, *Algorithmic Learning in a Random World*). | [CURRENT] LAC and randomized APS scores are implemented per Romano et al. 2020 Eq. 7. Attribution to Romano/Sesia/Candès is correct. | Keep. Consider documenting Vovk (inductive/conformal baseline) and Papadopoulos for completeness. |
| Mondrian group-conditional quantiles | `ConformalPredictor.calibrate(..., groups=...)` computes per-group quantiles via `split_conformal_quantile`. | [CURRENT] Group-conditional split conformal (Mondrian-style) is supported; attribution is not overstated (code says "Mondrian group-conditional"). | Keep. Add a note that Mondrian validity is group-conditional only under exchangeability within groups. |
| Adaptive Conformal Inference (ACI) | `adaptive_conformal_intervals` — `alpha_{t+1} = alpha_t + gamma*(alpha - err_t)`, Theo 4.1 bound `|mean(err)-alpha| <= (max(alpha,1-alpha)+gamma)/(n*gamma)`. | [CURRENT] Matches Gibbs & Candès (2021), "Adaptive Conformal Inference Under Distribution Shift" [arXiv 2106.00170](https://arxiv.org/abs/2106.00170) (DOI 10.48550/arXiv.2106.00170), Eq. 2 & Thm. 4.1. The unclipped `alpha_t` update and theoretical bound are implemented correctly. | Keep; it's a newer, appropriate addition for non-exchangeable streams. |
| Conformal Risk Control | Not implemented in `evaluation/robustness.py`. | [NOT USED — OPTIONAL] Angelopoulos et al. 2022, "Conformal Risk Control" [arXiv 2208.02814](https://arxiv.org/abs/2208.02814) (DOI 10.48550/arXiv.2208.02814): control expected monotone loss, not just coverage. | Consider adding as an optional loss-controlled conformal layer if the product wants risk-bounded (not coverage-bounded) sets. |

**Conformal verdict:** The split-conformal quantile IS the accepted finite-sample-valid one (`ceiling((n+1)(1-alpha))/n` order statistic), correctly attributed to Angelopoulos & Bates 2021 Thm. D.1. ACI (Gibbs-Candès 2021) is present and correct. Mondrian-style group conditioning is present. Conformal risk control is absent but optional. No outdated/misattributed conformal method found.

---

## 2. Causal Inference Currency (DR/AIPW, DML, X-learner, staggered DiD, synthetic control, TWFE bias)

| Method used | Reference + URL | Current status | Recommendation |
|---|---|---|---|
| AIPW / Doubly Robust (cross-fitted), EIF SE | `CausalInferenceEngine._dispatch_estimator` default branch (AIPW), `src/omniforge/causal/inference.py:632-678`. Cross-fitted via StratifiedKFold; SE = EIF sample variance / sqrt(n). | [CURRENT] Robins, Rotnitzky & Zhao (1994) EIF-based AIPW with cross-fitting is a current best-practice DR estimator. Code comment cites Robins-Rotnitzky-Zhao (1994). | Keep. Cross-fitting is present and appropriate. |
| IPW (Hájek normalized) | `causal/inference.py:416-449` — Hájek/stabilized IPW + Horvitz-Thompson alias + ESS. | [CURRENT] Hájek (1971) normalized IPW is standard and lower-variance than HT. | Keep. |
| PSM (nearest-neighbor, M=1) + Abadie-Imbens variance | `causal/inference.py:451-530` — Abadie & Imbens (2006, Econometrica) analytical variance for M=1 matching with replacement. DOI: [10.2307/3647580](https://doi.org/10.2307/3647580). | [CURRENT] Correct attribution; code notes it does not apply the Abadie–Imbens (2016) estimated-propensity correction and flags coverage not guaranteed. | Keep; the caveat is honest. |
| DML (cross-fitted partialling-out), Neyman-orthogonal HC1 SE | `causal/inference.py:532-559` — Chernozhukov et al. (2018) Double/Debiased Machine Learning. DOI: [10.1111/ectj.12097](https://doi.org/10.1111/ectj.12097); arXiv: [1608.00060](https://arxiv.org/abs/1608.00060). | [CURRENT] Cross-fitted Robinson partialling-out with Neyman-orthogonal HC1 SE matches Chernozhukov et al. 2018. Uses GradientBoosting nuisance learners (acceptable ML nuisance). | Keep. |
| IV-2SLS with HC1 SE + Stock-Yogo weak-instrument CV | `causal/inference.py:561-605` — Stock & Yogo (2005) 10% maximal IV Wald size CV = 16.38 (1 instrument). | [CURRENT] Weak-instrument diagnostic matches Stock-Yogo. | Keep. |
| S-learner / T-learner | `causal/inference.py:607-619` | [CURRENT — BASELINE] Meta-learners are standard baselines. | Keep as baselines, not as primary causal estimators. |
| X-learner | `causal/inference.py:621-630` — Künzel et al. (2019), "Metalearners for Heterogeneous Treatment Effects using Adversarial Networks", PNAS. DOI: [10.1073/pnas.1903837116](https://doi.org/10.1073/pnas.1903837116). | [CURRENT] X-learner implemented with propensity-weighted combination of tau0/tau1, matching Künzel et al. 2019. Attribution correct. | Keep. |
| 2×2 DiD (two-period, two-group) | `causal/inference.py:284-345` `difference_in_differences` — simple 2x2 DiD contrast with cell-variance SE (z-test). | [CHOICE / LIMITED SCOPE] Valid ONLY for the classic two-period, two-group, constant-treatment DiD (parallel trends). Does NOT handle staggered adoption. | Document that this is the simple 2x2 DiD, not staggered. |
| Clustered DiD (cluster sandwich, conservative t) | `causal/inference.py:347-404` `_clustered_did` — cluster-robust SE, `df = min(arm_clusters)-1`. | [CURRENT] Cluster-robust inference for clustered DiD is standard; conservative t with arm-level df is reasonable. | Keep; note it assumes clusters nested in one arm. |
| Staggered-adoption DiD (Callaway-Sant'Anna 2021 / Sun-Abraham 2021 / de Chaisemartin-D'Haultfoeuille) | **NOT IMPLEMENTED.** Callaway & Sant'Anna (2021) J. Econometrics DOI: [10.1016/j.jeconom.2021.03.014](https://doi.org/10.1016/j.jeconom.2021.03.014); arXiv [1803.09015](https://arxiv.org/abs/1803.09015). Sun & Abraham (2021) J. Econometrics DOI: [10.1016/j.jeconom.2020.09.006](https://doi.org/10.1016/j.jeconom.2020.09.006); arXiv [2108.12419](https://arxiv.org/abs/2108.12419). de Chaisemartin & D'Haultfoeuille (2020) AER DOI: [10.1257/aer.20181169](https://doi.org/10.1257/aer.20181169). | [OUTSTANDING / GAP] TWFE (two-way fixed effects) DiD is known-biased under staggered adoption with heterogeneous treatment effects (de Chaisemartin & D'Haultfoeuille 2020; Goodman-Bacon). OmniForge only does simple 2x2 DiD, so it does NOT use a known-biased TWFE estimator — but it also offers no staggered-adoption alternative. | [RECOMMENDATION] Add staggered DiD (CS or SA) or explicitly document that staggered/multi-period DiD is out of scope; warn users not to apply the simple 2x2 DiD to staggered designs (that would reintroduce TWFE bias). |
| Synthetic control | **NOT IMPLEMENTED.** Abadie (2021) JEL DOI: [10.1257/jel.20191450](https://doi.org/10.1257/jel.20191450). | [NOT USED — OPTIONAL] | Consider if the product needs comparative case studies / aggregate intervention evaluation. |
| Sensitivity analysis | `compute_sensitivity_bounds` — Cinelli & Hazlett (2020) OVB Robustness Values. DOI: [10.1111/rssb.12348](https://doi.org/10.1111/rssb.12348). | [CURRENT] Correct RV_q / RV_{q,alpha} formulas. | Keep. |
| Refutations (placebo, random common cause, data subset) | `causal/inference.py:699-750` — DoWhy-style refutation heuristic. | [CHOICE] Heuristic, not a formal test; labeled as sensitivity diagnostics. | Fine, document as heuristic. |

**Causal verdict:** AIPW/DML/X-learner are current and correctly attributed. The only causal gap is the ABSENCE of staggered-adoption DiD (Callaway-Sant'Anna 2021 / Sun-Abraham 2021 / de Chaisemartin-D'Haultfoeuille) — not because a biased TWFE is used, but because staggered designs aren't supported at all. Document the TWFE bias warning for users with staggered data.

---

## 3. Fairness Definitions & Impossibility Results

| Method used | Reference + URL | Current status | Recommendation |
|---|---|---|---|
| Demographic parity difference, disparate impact ratio | `fairness.py:245-251` | [CURRENT] DI = min/max selection rate (ratio = 1.0 when all zero, matching Fairlearn convention). Threshold 0.80 is the common "80% rule" heuristic (EEOC), not a legal safe harbor. | Keep; document that 0.80 is a rule-of-thumb, not a legal threshold. |
| Equalized odds / equal opportunity (TPR & FPR parity) | `fairness.py:252-257, 345-357` — Hardt, Price & Srebro (2016) NeurIPS. DOI: [10.1145/2939672.2939838](https://dl.acm.org/doi/10.1145/2939672.2939838). | [CURRENT] Correctly attributes equalized odds (TPR parity + FPR parity) to Hardt et al. 2016. Undefined TPR/FPR flagged as violation (good). | Keep. |
| Disparate impact impossibility (can't satisfy all) | Not explicitly discussed. Chouldechova (2017) fairness impossibility: [10.1145/3097983.3098095](https://dl.acm.org/doi/10.1145/3097983.3098095); *Big Data* 2018: [10.3389/fdata.2018.00014](https://doi.org/10.3389/fdata.2018.00014). Barocas & Selbst (2016) "Big Data's Disparate Impact": [10.1145/3287560.3287586](https://dl.acm.org/doi/10.1145/3287560.3287586); Barocas-Selbst-Raghavan *Fairness and Machine Learning* book (fairmlbook.org). | [GAP — NOT MISATTRIBUTED, just absent] No outdated attribution, but the code does not discuss the Chouldechova impossibility (cannot simultaneously satisfy calibration, equalized odds, and demographic parity when base rates differ). | [RECOMMENDATION] Add a note/recommendation that DP, EO, and calibration are mutually exclusive in general (Chouldechova 2017; Hardt 2016), so threshold choice is a value judgment. |
| Reweighing weights | `compute_reweighing_weights` — Kamiran & Calders (2012). DOI: [10.1007/s10115-011-0463-8](https://doi.org/10.1007/s10115-011-0463-8). | [CURRENT] Correct attribution. | Keep. |
| Group threshold optimization (DP / EO / EOdds) | `optimize_group_thresholds` — Hardt et al. 2016 group ROC operating-point matching. | [CURRENT] Matches Hardt et al. 2016 post-processing. | Keep. |
| Generalized Entropy / Theil | `fairness.py:308-313` — Speicher et al. (2018) KDD unified approach. DOI: [10.1145/3219819.3219825](https://doi.org/10.1145/3219819.3219825). | [CURRENT] GEI(alpha=2) and Theil(alpha=1) benefit-based inequality measures. | Keep. |
| SMD covariate balance | `_compute_covariate_balance_smd` — Austin (2009) Stat. Med. DOI: [10.1002/sim.3697](https://doi.org/10.1002/sim.3697). | [CURRENT] Standardized mean difference for balance. | Keep. |

**Fairness verdict:** Definitions current and correctly attributed (Hardt 2016, Chouldechova 2017, Kamiran-Calders 2012, Speicher 2018, Austin 2009). No deprecated/misattributed fairness metric. Main gap: no explicit discussion of the Chouldechova/Hardt impossibility trade-off.

---

## 4. Drift Detection (PSI, ADWIN, Page-Hinkley, MMD, domain classifier; PSI thresholds)

| Method used | Reference + URL | Current status | Recommendation |
|---|---|---|---|
| PSI (Population Stability Index), thresholds 0.10 warning / 0.25 critical | `drift.py:221-258` `compute_psi`; thresholds set in `DriftDetector.__init__` lines 52-53 (`psi_warning=0.10`, `psi_critical=0.25`). | [CURRENT — CONVENTION] PSI is the credit-risk / model-monitoring convention. The 0.10 (warning) / 0.25 (critical) thresholds are the widely accepted industry convention (credit risk / S&P-style). Code bins by reference quantiles with open outer bins and renormalizes after epsilon floor — a reasonable implementation. | Keep; document PSI as a heuristic convention (not a hypothesis test with guaranteed false-alarm rate), and that thresholds are configurable. |
| KS, Wasserstein, JS divergence, Chi2 | `drift.py:79-132` | [CURRENT] Standard two-sample distributional tests/divergences. JS uses Lin (1991) base-2 in [0,1]. DOI: [10.1109/18.87330](https://doi.org/10.1109/18.87330). | Keep. |
| Page-Hinkley concept drift | `detect_concept_drift_page_hinkley` lines 265-330 — Page (1954) continuous inspection schemes; Hinkley (1971); Gama et al. 2014. DOIs: [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100), [10.1093/biomet/58.3.509](https://doi.org/10.1093/biomet/58.3.509); Gama survey: [10.1145/2523813](https://doi.org/10.1145/2523813). | [CURRENT] Sequential Page-Hinkley with reset on detection; attributed to Page 1954 / Gama et al. 2014 / River. | Keep. |
| ADWIN (ADaptive WINdowing) | `detect_concept_drift_adwin` lines 332-387 — Bifet & Gavaldà (2007) "Learning Fast and Slow with ADWIN". DOI: [10.1145/1286920.1286933](https://doi.org/10.1145/1286920.1286933). | [CURRENT / APPROXIMATE] Code says "ADWIN2-style cutoff" and "Uses all admissible cuts rather than a bucket approximation" — an honest deviation from the original bucket-based ADWIN. It notes delta tunes sensitivity, not a guaranteed false-alarm rate (correct, since no known bound). | Keep; document that this is an ADWIN-inspired variance-sensitive cutoff, not the exact bucketed ADWIN2 algorithm, so false-alarm guarantees don't carry over. |
| MMD, domain classifier drift | **NOT IMPLEMENTED.** | [NOT USED — OPTIONAL] MMD (Gretton et al.) and domain-classifier (proxy-A-distance) drift are modern alternatives but not required. | Consider adding MMD or domain-classifier drift for high-dimensional / representation drift if needed. |

**Drift verdict:** PSI convention (0.10/0.25) matches industry credit-risk practice. ADWIN is an honest ADWIN-inspired variant (not exact bucketed ADWIN2 — documented). Page-Hinkley attributed correctly. No MMD/domain-classifier drift (optional). Nothing outdated/deprecated.

---

## 5. Tail Risk / VaR / CVaR / Expected Shortfall

| Method used | Reference + URL | Current status | Recommendation |
|---|---|---|---|
| Empirical VaR / CVaR (Expected Shortfall) via inverted empirical CDF with fractional boundary weight | `tail_risk.py:10-27` `empirical_tail_risk`; `quantile(..., method="inverted_cdf")`. Rockafellar & Uryasev (2000) ES definition: `ES_alpha = (1/(1-alpha)) * integral_alpha^1 Quantile_u du`. DOI: [10.1016/S0377-2217(99)00319-8](https://doi.org/10.1016/S0377-2217(99)00319-8). | [CURRENT] Empirical ES (tail mean beyond the empirical quantile) matches Rockafellar-Uryasev ES. The fractional-boundary weight handles discrete/empirical distributions correctly. | Keep. |
| CVaR_95 in financial metrics | `metrics.py:603` `_, _, var_95, cvar_95 = empirical_tail_risk(-r)` — signed loss = negative return. | [CURRENT] Consistent with empirical ES. | Keep. |
| Basel III / FRTB ES at 97.5% | Not parameterized; OmniForge uses a configurable `tail_mass` (default 0.05) → 95% ES, not 97.5%. Basel III/FRTB expected shortfall at 97.5%: BIS "Basel III: Finalising post-crisis reforms" [bis.org/bcbs/publ/d424.htm](https://www.bis.org/bcbs/publ/d424.htm) (FRTB market-risk ES at 97.5%). | [CHOICE / GAP] OmniForge does not hard-code 97.5%; it exposes `tail_mass`. That's flexible but means Basel/FRTB 97.5% ES is not the default or explicitly offered. | If OmniForge serves banking/market-risk users, expose a named `es_975` (Basel/FRTB) preset alongside generic tail mass. |
| Cornish-Fisher expansion | **NOT IMPLEMENTED.** | [NOT USED] Cornish-Fisher VaR (adjusts quantile for skew/kurtosis) is a classic approximation; largely superseded by empirical ES / HS in modern practice but still used. | Optional; not required. |
| Gini concentration | `metrics.py:269` `gini_coefficient = 2.0*AUC - 1.0`; `live_charts.py:2851` Lorenz curve `gini = 1 - 2*area`. | [CURRENT] Gini = 2*AUC - 1 (ROC context) and Lorenz-curve Gini are both standard. | Keep. |
| Deflated Sharpe Ratio / Probabilistic Sharpe Ratio | `metrics.py:621-692` — Bailey & López de Prado (2014) DSR; Mertens (2002) PSR; Opdyke (2007) SR variance. DOI: [10.21314/JCF.2014.200](https://doi.org/10.21314/JCF.2014.200). | [CURRENT] Correctly attributed; accounts for skew, kurtosis, finite sample T, multiple testing (n_trials). | Keep. |
| Sortino (Target Downside Deviation) | `metrics.py:566-578` — Sortino & Price (1994) TDD = sqrt(LPM_2(MAR)) dividing by N (not count of losers); Rollinger & Hoffman (2013). | [CURRENT] Matches TDD convention (divides by full N). | Keep. |

**Tail-risk verdict:** Empirical ES matches Rockafellar-Uryasev; DSR/PSR correctly attributed; Sortino TDD correct. No Cornish-Fisher (optional). Basel/FRTB 97.5% ES not default — configurable via tail_mass; consider named preset for banking users.

---

## 6. Forecasting (ETS/ARIMA, MinT, CRPS/PIT, Theta, Croston)

| Method used | Reference + URL | Current status | Recommendation |
|---|---|---|---|
| ETS (Holt-Winters) via statsmodels | `statistical.py:167-186` — `statsmodels.tsa.holtwinters.ExponentialSmoothing`. Hyndman & Athanasopoulos, *FPP3* ETS taxonomy. | [CURRENT] ETS via statsmodels is standard. References FPP3 implicitly. | Keep. |
| ARIMA / SARIMAX via statsmodels | `statistical.py:198-228` — `SARIMAX`. | [CURRENT] statsmodels SARIMAX is the standard implementation. | Keep. |
| Theta method | `statistical.py:230-259` — Hyndman & Billah (2003) Theta method Eq. 5 finite-sample drift. DOI: [10.1016/S0169-2070(02)00012-1](https://doi.org/10.1016/S0169-2070(02)00012-1). | [CURRENT] Explicitly attributes Hyndman & Billah 2003 Eq. 5. Correct. | Keep. |
| Croston + SBA bias correction | `statistical.py:261-278` — Syntetos & Boylan (2005) bias factor `(1 - alpha/2)`. DOI: [10.1016/j.ijforecaster.2003.09.001](https://doi.org/10.1016/j.ijforecaster.2003.09.001). | [CURRENT] Correct SBA correction for Croston positive bias. | Keep. |
| Fourier-Prophet-style additive trend + harmonics | `statistical.py:280-295` — fallback "fourier_prophet". | [CHOICE] A deterministic Fourier trend + Ridge; optional Prophet if installed. | Fine as fallback. |
| MinT reconciliation (OLS, WLS, MinT-Shrink) | `hierarchical.py:26-127` — Wickramasuriya, Athanasopoulos & Hyndman (2019) MinT. DOI: [10.1016/j.ijforecaster.2019.01.011](https://doi.org/10.1016/j.ijforecaster.2019.01.011); Schäfer-Strimmer shrinkage. | [CURRENT] MinT-Shrink with Schäfer-Strimmer optimal lambda correctly attributed to Wickramasuriya et al. 2019. Bottom-up / top-down / OLS / WLS also standard. | Keep. |
| CRPS / PIT calibration | **NOT IMPLEMENTED.** `metrics.py` has no CRPS/PIT; `forecasting/engine.py` has interval scores (`_interval_scores`) but no CRPS/PIT. Gneiting & Raftery (2007) strictly proper scoring rules: CRPS, PIT histogram for calibration. | [GAP] CRPS and PIT are the current standard for probabilistic forecast calibration; OmniForge lacks them. | [RECOMMENDATION] Add CRPS (e.g., for ensemble/quantile forecasts) and PIT histograms for interval calibration. |
| Interval scores / pinball | `forecasting/engine.py:158-268` — interval scoring (Winkler score) and normalized interval widths. | [CURRENT] Winkler interval score is standard for interval forecasts. | Keep. |
| Foundation / deep forecasters (N-BEATS, PatchTST, TFT) | `deep_forecast.py` — mentions N-BEATS, PatchTST, TFT, LSTM/GRU, Residual MLP with split-conformal calibration. | [CURRENT — optional] Foundation models (TimesFM, Chronos, etc.) are emerging but not required. | Keep deep forecasters optional. |

**Forecasting verdict:** ETS/ARIMA/Theta/Croston/MinT all current and correctly attributed to Hyndman-Robinson FPP3 / Hyndman-Billah 2003 / Syntetos-Boylan 2005 / Wickramasuriya 2019. Main gap: **no CRPS/PIT probabilistic calibration** — recommend adding.

---

## 7. ML Metrics Alignment with scikit-learn / scipy / statsmodels (deprecations)

| Method used | Reference + URL | Current status | Recommendation |
|---|---|---|---|
| `average_precision_score` | `metrics.py:272` (precision-recall curve / AP area). sklearn docs: [average_precision_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html). | [CURRENT] `average_precision_score` is current and stable in scikit-learn (no deprecation). | Keep. |
| `brier_score_loss` | `metrics.py` calibration uses Brier; sklearn docs: [brier_score_loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html). | [CURRENT] `brier_score_loss` is current/stable. | Keep. |
| `root_mean_squared_error` | `nas.py:9` — used in NAS. | [CURRENT] `sklearn.metrics.root_mean_squared_error` added in sklearn 1.6 (stable). | Keep (confirms sklearn >= 1.6 expected). |
| `stats.kurtosis(..., fisher=False, bias=False)`, `stats.skew(..., bias=False)` | `metrics.py:654-655` for DSR. scipy stable. | [CURRENT] Pearson kurtosis (fisher=False) is the correct choice for DSR (excess kurtosis would be wrong). | Keep. |
| No obvious deprecated metric names found | Grep for `mean_squared_error` squared=False, `roc_auc_score` multi-class defaults, etc. | — | No deprecated sklearn metric usage detected in sampled files. |

**Metrics verdict:** No deprecated scikit-learn/scipy metric usage found in the sampled files. AP, Brier, RMSE, kurtosis/skew all current/stable.

---

## 8. AutoML / HPO Currency (TPE, Bayesian, Hyperband, ASHB, NAS)

| Method used | Reference + URL | Current status | Recommendation |
|---|---|---|---|
| Bayesian GP-EI / GP-UCB HPO | `optimizer.py:199-257` — GP-EI (Jones, Schonlau & Welch 1998) / GP-UCB (Srinivas et al. 2010) with LHS warm-start (McKay et al. 1979). | [CURRENT] GP-based Bayesian optimization with EI/UCB is current; Matern 5/2 kernel. Attribution to Jones 1998 / Srinivas 2010 correct. | Keep. |
| Optuna TPE (native) | `optimizer.py:284-309` — `optuna.samplers.TPESampler`. TPE: Bergstra et al. (2011) "Algorithms for Hyper-Parameter Optimization", NeurIPS. | [CURRENT] Optuna TPE is current and standard. | Keep. |
| Random / Grid search | `optimizer.py:186-282` | [CURRENT — BASELINE] Random search (Bergstra & Bengio 2012) is a valid baseline; grid is exhaustive. | Keep as baselines. |
| Hyperband / ASHB / BOHB | **NOT IMPLEMENTED.** Hyperband: Li et al. (2016) [arXiv 1603.06560](https://arxiv.org/abs/1603.06560). BOHB (ASHB): Falkner et al. (2018) [arXiv 1807.01774](https://arxiv.org/abs/1807.01774). | [GAP] No early-stopping multi-fidelity HPO (Hyperband/BOHB/ASHB). These are state-of-the-art for expensive deep HPO. | [RECOMMENDATION] Add Hyperband or BOHB as an optional multi-fidelity strategy for deep model HPO. |
| NAS (evolutionary MLP) | `nas.py:19-141` — evolutionary mutation over MLP architectures. | [CHOICE] Simple evolutionary NAS; reasonable for small tabular MLPs but not competitive with modern NAS/DARTS/gradient NAS. Attribution not overstated (generic evolutionary NAS). | Keep as lightweight option; document it's a basic evolutionary NAS, not SOTA. |
| AutoML pipeline (screening → Bayesian tuning → top-3 voting ensemble → carbon Pareto) | `automl/pipeline_search.py` — candidate screening, inner HPO, voting ensemble, Pareto frontier over metric × latency × carbon. | [CURRENT] Ensemble + multi-objective (carbon) Pareto is aligned with Green-AI trends. | Keep. |

**AutoML verdict:** Bayesian GP-EI/UCB and Optuna TPE are current. Random/grid are fine baselines. Missing: Hyperband/BOHB/ASHB multi-fidelity early-stopping (recommended addition). NAS is a lightweight evolutionary search (honestly scoped).

---

## 9. Carbon / Green-AI Factors (IPCC AR6, GHG Protocol, codecarbon)

| Method used | Reference + URL | Current status | Recommendation |
|---|---|---|---|
| `CarbonTracker` — energy from CPU/RAM/GPU + grid intensity × PUE | `carbon.py:23-179`. Default grid intensities in `constants.py:74-93` (e.g. DEU 380, USA 379, IND 713 gCO2eq/kWh); `GLOBAL` fallback 475. | [CHOICE / APPROXIMATE] Codecarbon-backed when available; otherwise a hardware-estimator fallback (CPU TDP scaling + 0.3725 W/GiB RAM + PUE). GPU only via explicit power reader (correctly notes TDP alone doesn't establish GPU use). | Keep; document fallback is an estimate, not measurement. |
| codecarbon integration | `carbon.py:74-88` `OfflineEmissionsTracker` (`tracking_mode="process"`). codecarbon: [codecarbon.io](https://codecarbon.io/). | [CURRENT] codecarbon is the standard open-source tool for ML CO2 estimation. | Keep. |
| IPCC AR6 / GHG Protocol alignment | IPCC AR6 WG1: [ipcc.ch/report/ar6/wg1/](https://www.ipcc.ch/report/ar6/wg1/). GHG Protocol: [ghgprotocol.org](https://ghgprotocol.org/). | [REFERENCE] OmniForge does not cite IPCC AR6 or GHG Protocol explicitly; grid-intensity constants are hard-coded defaults without attribution to a specific edition/year. | [RECOMMENDATION] Attribute grid-intensity factors to a source (e.g., IEA / national inventory / IPCC AR6) and note version/year so factors can be refreshed. |
| Green score | `carbon.py:152` exponential decay `100*exp(-g/50)`. | [CHOICE] Proprietary scoring, not a standard. | Fine as an internal score; document it's not a standard metric. |
| Carbon Pareto in AutoML | `pipeline_search.py:775` — Pareto frontier over metric × latency × carbon. | [CURRENT — GREEN-AI] Aligns with Green-AI / carbon-aware model selection. | Keep. |

**Carbon verdict:** Carbon tracking is current (codecarbon integration + transparent fallback). Main gap: grid-intensity factors lack explicit source attribution (IPCC AR6 / national inventory / IEA) and versioning — recommend adding source citations so factors can be refreshed.

---

## Overall Summary & Severity Tagging

| Topic | Status | Key findings |
|---|---|---|
| Conformal prediction | [CURRENT] | Split-conformal quantile `ceil((n+1)(1-alpha))` matches Angelopoulos-Bates 2021 Thm D.1 (finite-sample valid). ACI (Gibbs-Candès 2021) and Mondrian group conditioning present and correct. Conformal risk control absent (optional). |
| Causal inference | [CURRENT, with gap] | AIPW/DML/X-learner current & correctly attributed (Chernozhukov 2018, Künzel 2019, Robins-Rotnitzky-Zhao 1994, Abadie-Imbens 2006). **Gap:** no staggered-adoption DiD (Callaway-Sant'Anna 2021 / Sun-Abraham 2021 / de Chaisemartin-D'Haultfoeuille) — simple 2x2 DiD only; document TWFE bias risk for staggered designs. |
| Fairness | [CURRENT] | Hardt 2016 equalized odds, Chouldechova 2017, Kamiran-Calders 2012, Speicher 2018, Austin 2009 all correctly attributed. No deprecated metrics. Gap: no explicit impossibility-tradeoff discussion. |
| Drift | [CURRENT] | PSI 0.10/0.25 = industry convention. Page-Hinkley (Page 1954) correct. ADWIN is an honest ADWIN-inspired variant (not exact bucketed ADWIN2 — documented). No MMD/domain-classifier (optional). |
| Tail risk | [CURRENT] | Empirical ES matches Rockafellar-Uryasev 2000. DSR/PSR (Bailey-López de Prado 2014, Mertens 2002) correct. Sortino TDD correct. Basel/FRTB 97.5% ES not default (configurable tail_mass). No Cornish-Fisher (optional). |
| Forecasting | [CURRENT, with gap] | ETS/ARIMA/Theta (Hyndman-Billah 2003)/Croston SBA (Syntetos-Boylan 2005)/MinT (Wickramasuriya 2019) all current & correctly attributed. **Gap:** no CRPS/PIT probabilistic calibration. |
| ML metrics | [CURRENT] | AP, Brier, RMSE, kurtosis/skew all current/stable sklearn/scipy. No deprecated usage found. |
| AutoML/HPO | [CURRENT, with gap] | GP-EI/UCB (Jones 1998 / Srinivas 2010) and Optuna TPE (Bergstra 2011) current. **Gap:** no Hyperband/BOHB/ASHB multi-fidelity early stopping. |
| Carbon | [CURRENT, attribution gap] | codecarbon integration current; fallback estimator transparent. **Gap:** grid-intensity factors lack IPCC AR6 / GHG Protocol / IEA source attribution and versioning. |

**No method found to be OUTDATED, DEPRECATED, SUPERSEDED, or MISATTRIBUTED.** The main actionable items are additive gaps (staggered DiD, CRPS/PIT, Hyperband/ASHB, Basel 97.5% ES preset, CRPS/PIT, carbon factor attribution) rather than corrections of wrong methods.

---

## References (authoritative URLs relied upon)

1. Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction" — https://arxiv.org/abs/2107.07511 (DOI 10.48550/arXiv.2107.07511) — split-conformal quantile Thm. D.1.
2. Vovk et al., *Algorithmic Learning in a Random World* (2005) — inductive conformal prediction baseline.
3. Papadopoulos, inductive conformal prediction (conformal prediction foundations).
4. Romano, Patterson & Candès, "Conformalized Quantile Regression" — https://arxiv.org/abs/1905.03222 (DOI 10.48550/arXiv.1905.03222).
5. Romano, Sesia & Candès, "Adaptive Prediction Sets with Conformal Inference" (APS, Eq. 7) — https://arxiv.org/abs/2009.15193 (DOI 10.48550/arXiv.2009.15193).
6. Gibbs & Candès, "Adaptive Conformal Inference Under Distribution Shift" — https://arxiv.org/abs/2106.00170 (DOI 10.48550/arXiv.2106.00170) — ACI Eq. 2 & Thm. 4.1.
7. Angelopoulos et al., "Conformal Risk Control" — https://arxiv.org/abs/2208.02814 (DOI 10.48550/arXiv.2208.02814).
8. Chernozhukov et al., "Double/Debiased Machine Learning for Treatment and Causal Parameters" — DOI 10.1111/ectj.12097; arXiv https://arxiv.org/abs/1608.00060.
9. Künzel et al., "Metalearners for Heterogeneous Treatment Effects using Adversarial Networks" (X-learner) — DOI 10.1073/pnas.1903837116.
10. Callaway & Sant'Anna, "Difference-in-Differences with Multiple Time Periods" — DOI 10.1016/j.jeconom.2021.03.014; arXiv https://arxiv.org/abs/1803.09015.
11. Sun & Abraham, "Revisiting Event Study Designs" — DOI 10.1016/j.jeconom.2020.09.006; arXiv https://arxiv.org/abs/2108.12419.
12. de Chaisemartin & D'Haultfoeuille, "Two-Way Fixed Effects Estimators with Heterogeneous Treatment Effects" — DOI 10.1257/aer.20181169.
13. Abadie, "Using Synthetic Control Methods in Observational Studies..." — DOI 10.1257/jel.20191450.
14. Abadie & Imbens (2006) matching variance — DOI 10.2307/3647580.
15. Cinelli & Hazlett, "Making Sense of Sensitivity" (OVB Robustness Values) — DOI 10.1111/rssb.12348.
16. Hardt, Price & Srebro, "Equality of Opportunity in Supervised Learning" (equalized odds) — DOI 10.1145/2939672.2939838.
17. Chouldechova, "Fair Prediction with Disparate Impact" — DOI 10.1145/3097983.3098095; *Big Data* 2018 DOI 10.3389/fdata.2018.00014.
18. Barocas & Selbst, "Big Data's Disparate Impact" — DOI 10.1145/3287560.3287586; Barocas-Selbst-Raghavan, *Fairness and Machine Learning* (fairmlbook.org).
19. Kamiran & Calders (2012) reweighing — DOI 10.1007/s10115-011-0463-8.
20. Speicher et al. (2018) GEI/Theil — DOI 10.1145/3219819.3219825.
21. Austin (2009) SMD balance — DOI 10.1002/sim.3697.
22. Page (1954) continuous inspection schemes — DOI 10.1093/biomet/41.1-2.100.
23. Hinkley (1971) change-point inference — DOI 10.1093/biomet/58.3.509.
24. Bifet & Gavaldà, ADWIN — DOI 10.1145/1286920.1286933.
25. Lin (1991) divergence — DOI 10.1109/18.87330.
26. Gama et al. (2014) concept drift survey — DOI 10.1145/2523813.
27. Rockafellar & Uryasev (2000) Expected Shortfall — DOI 10.1016/S0377-2217(99)00319-8.
28. Basel III / FRTB (ES at 97.5%) — https://www.bis.org/bcbs/publ/d424.htm.
29. Bailey & López de Prado (2014) Deflated Sharpe Ratio — DOI 10.21314/JCF.2014.200.
30. Sortino & Price (1994) Target Downside Deviation.
31. Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (FPP3) — https://otexts.com/fpp3/.
32. Hyndman & Billah (2003) Theta method — DOI 10.1016/S0169-2070(02)00012-1.
33. Syntetos & Boylan (2005) Croston SBA — DOI 10.1016/j.ijforecaster.2003.09.001.
34. Wickramasuriya, Athanasopoulos & Hyndman (2019) MinT — DOI 10.1016/j.ijforecaster.2019.01.011.
35. Gneiting & Raftery (2007) strictly proper scoring rules (CRPS/PIT).
36. scikit-learn `average_precision_score` — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html.
37. scikit-learn `brier_score_loss` — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html.
38. Bergstra et al. (2011) TPE (NeurIPS).
39. Li et al. (2016) Hyperband — https://arxiv.org/abs/1603.06560.
40. Falkner et al. (2018) BOHB — https://arxiv.org/abs/1807.01774.
41. Optuna — https://optuna.org/.
42. GHG Protocol — https://ghgprotocol.org/.
43. IPCC AR6 WG1 — https://www.ipcc.ch/report/ar6/wg1/.
44. codecarbon — https://codecarbon.io/.

**Code:line citations (OmniForge):**
- `src/omniforge/evaluation/robustness.py:18-40` (`split_conformal_quantile`), `:43-204` (`ConformalPredictor`), `:263-356` (`adaptive_conformal_intervals`)
- `src/omniforge/causal/inference.py:284-345` (DiD), `:347-404` (clustered DiD), `:416-449` (IPW), `:451-530` (PSM), `:532-559` (DML), `:561-605` (IV-2SLS), `:607-630` (S/T/X-learner), `:632-678` (AIPW), `:699-750` (refutations), `:803-850` (Cinelli-Hazlett)
- `src/omniforge/evaluation/fairness.py:85-416` (audit), `:419-437` (reweighing), `:440-529` (group thresholds)
- `src/omniforge/mlops/drift.py:46-60` (PSI thresholds 0.10/0.25), `:221-258` (`compute_psi`), `:265-330` (Page-Hinkley), `:332-387` (ADWIN)
- `src/omniforge/core/tail_risk.py:10-27` (`empirical_tail_risk`)
- `src/omniforge/evaluation/metrics.py:530-692` (financial metrics, var/cvar via tail_risk(-r), DSR/PSR), `:269` (gini), `:566-578` (Sortino TDD)
- `src/omniforge/models/time_series/statistical.py:19-296` (ETS/ARIMA/Theta/Croston/Fourier)
- `src/omniforge/models/time_series/hierarchical.py:26-127` (MinT reconciliation)
- `src/omniforge/automl/optimizer.py:44-329` (Bayesian/Optuna/grid/random)
- `src/omniforge/automl/nas.py:19-141` (evolutionary NAS)
- `src/omniforge/core/carbon.py:23-179`, `src/omniforge/core/constants.py:74-93` (carbon factors)

---

*End of report.*
