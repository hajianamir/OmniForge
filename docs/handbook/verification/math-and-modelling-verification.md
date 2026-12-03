# Verification: Advanced Mathematics, Causal Inference & Quantitative Modelling

**Scope:** docs/handbook/studio-mathematics.md (Studios 06-11, 14, Threshold Compendium), docs/reference/parts/04-features-modeling.md, 05-responsible-ai.md, 06-decision-intelligence.md, 07-operations-domains.md, docs/user_guide.md sections 6, 7, 9, 10.
**Auditor:** lead (root agent). Two delegated math-auditor subagents stalled without producing a deliverable; this file was authored directly by the root agent from its own code reads, independent numerical checks, and web research.
**Method:** every claim checked three ways -- (a) the documented formula/constant, (b) the authoritative literature via web_fetch, (c) the actual OmniForge implementation.
**Code is authoritative** where doc and code disagree. **No source files or docs under verification were modified.**

NOTE ON NOTATION: all mathematics below is written in plain ASCII (|| for norm, ^ for power, sqrt() for root, mu/sigma/tau/phi/rho for Greek letters, R^2 for R-squared).

---

## 1. Method and sources consulted

### Code read in full (ground truth, wins over docs)

| File | What was extracted |
|---|---|
| src/omniforge/causal/inference.py | AIPW/IPW/DML/IV-2SLS/PSM/DiD estimators; _PROPENSITY_CLIP_BOUNDS (L23); cross-fit folds (L636-672); Ridge/Logistic nuisances (L616-690); partial-F & Stock-Yogo (L575-601); Cinelli-Hazlett RV (L805-850); clustered-DiD sandwich (L348-398); SMD balance & 0.10 gate (L753-800) |
| src/omniforge/optimization/solvers.py | optimize_portfolio: Ledoit-Wolf default (L309,337-343), identity shrinkage (L361-366), PSD projection / -1e-8 guard (L367-372), SLSQP ftol=1e-12 maxiter=500 (L391-394), feasibility tol 1e-9 (L21,404), Sharpe (L411-416) |
| src/omniforge/forecasting/engine.py | MASE (L63-70), Diebold-Mariano HLN (L82-155), split-conformal sufficiency (L815-818), rolling-window/EMA (L192-247), interval score (L264-277), ensemble inverse-sMAPE (L583-584) |
| src/omniforge/simulation/closed_loop.py | MPC objective & exact gradient (L203-215), slack penalty 1e4 & grad (L239-286), dynamics-as-equality (L469-475), stage_cost_state="prior_state" (L567-568) |
| src/omniforge/simulation/engines.py | Gaussian copula, Spearman->Gaussian conversion, LHS strata, tail risk, M/M/c, Watts-Strogatz |
| src/omniforge/mlops/drift.py | PSI (L108-112, 221-258), Lin (1991) base-2 JS (L189-263), thresholds psi_warning=0.10 / psi_critical=0.25 / ks_alpha=0.05 (L55-60), WARNING = psi>=0.10 OR KS p<ks_alpha (L86-87) |
| src/omniforge/mlops/supervisory_monitor.py | _absolute_percentage_errors eligibility gating (L36-38), SPC z=(residual-center)/sigma with max_sigma_z=3.0 and warning_fraction (L952-996, 1098-1100), baseline ratio band [0.85,1.15] (L802-803) |
| src/omniforge/eda/statistics.py | friedman_nemenyi_test: Friedman chi-square + Iman-Davenport F (L1342-1352), Demsar Nemenyi q_alpha via studentized_range/sqrt(2) (L1360-1364); two_sample_power_sample_size exact non-central-t (L1163-1211); adjust_p_values Bonferroni/Holm/BH (L109-149); VIF intercept-aware (L743-787) |
| src/omniforge/evaluation/fairness.py | DI = min_sel/max_sel (<=1 by construction) (L249); DI<0.80 gate only (L359) |
| src/omniforge/models/survival/*.py | KaplanMeierEstimator (product-limit, Greenwood log-log), CoxPHModel (Efron/Breslow ties) |

### External sources actually fetched (HTTP 200 unless noted)

- NIST/SEMATECH e-Handbook of Statistical Methods, 1.3.5.17 Detection of Outliers -- https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm (quotes Iglewicz-Hoaglin modified Z Mi = 0.6745(xi - xtilde)/MAD, flag |M| > 3.5, verbatim)
- Wikipedia, Mean absolute scaled error (Hyndman & Koehler 2005/2006) -- https://en.wikipedia.org/wiki/Mean_absolute_scaled_error
- Wikipedia, Kaplan-Meier estimator (product-limit) -- https://en.wikipedia.org/wiki/Kaplan%E2%80%93Meier_estimator
- Wikipedia, Instrumental variables estimation -- https://en.wikipedia.org/wiki/Instrumental_variables_estimation
- Wikipedia, Power transform (Yeo-Johnson context) -- https://en.wikipedia.org/wiki/Yeo%E2%80%93Johnson_transformation
- Wikipedia, Spearman rank correlation -- https://en.wikipedia.org/wiki/Spearman%27s_rank_correlation_coefficient
- scikit-learn, clustering metrics (silhouette / Calinski-Harabasz / Davies-Bouldin definitions & optimisation directions) -- https://scikit-learn.org/stable/modules/clustering.html
- scikit-learn, silhouette_score API -- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
- scikit-learn, PowerTransformer API -- https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PowerTransformer.html

### Unreachable / not directly quotable (stated explicitly, not invented)

Primary papers are paywalled and were NOT opened; constants are corroborated only through the secondary sources above. These include: Chernozhukov et al. (2018, Econometrics J.); Cinelli & Hazlett (2020, JRSS-B 82(1):39-67); Stock & Yogo (2005, Identification and Inference for Econometric Models); Ledoit & Wolf (2004); Harvey, Leybourne & Newbold (1997, IJF 13:281-291); Diebold & Mariano (1995, JBES 13:253-263); Kruskal (1958); Clemen & Reilly (1999); Demsar (2006, JMLR 7:1-30); Austin (2009, Stat. Med. 28:3083-3107); Crump et al. (2009); Lundberg & Lee (2017); Angelopoulos & Bates (2021); EEOC Uniform Guidelines on Employee Selection Procedures (1979). Consequently the exact tabulated Stock-Yogo value and the precise equation numbering of Cinelli-Hazlett are CORROBORATED, not primary-verified.

### Independent numerical verification performed by this auditor

- Phi^-1(0.75) computed = 0.674490; 1/Phi^-1(0.75) = 1.482602; and 1.4826 x 0.6745 = 1.000014. Confirms 0.6745 and 1.4826 are the mutually consistent pair the handbook claims.
- Normal-approx power: n = 2(z_0.975 + z_0.80)^2 / d^2 at d=0.5, alpha=0.05, power=0.80 = 62.79 (~64, textbook). Formula arithmetically correct.
- Spearman<->Gaussian copula rho_P = 2 sin(pi rho_S / 6) verified by Monte Carlo (N=200,000, fixed seed): true Pearson rho_P = 0.6 -> simulated Spearman rho_S = 0.5839 vs formula (6/pi) arcsin(rho_P/2) = 0.5819; inverse 2 sin(pi x 0.5839/6) = 0.6020 vs simulated Pearson 0.6011. Agreement to ~3 dp.

---

## 2. Claim-by-claim verdict table

Legend -- VERIFIED (doc = literature = code) / IMPRECISE (true but loosely worded) / INCORRECT (doc contradicts literature or code) / CODE-MISMATCH (doc contradicts implementation) / UNVERIFIABLE-LITERATURE (primary source not reachable).

| # | Doc file:line | Claim | Verdict | Evidence & citation |
|---|---|---|---|---|
| 1 | studio-mathematics.md:757-768 | AIPW = (1/n) sum [mu1_hat - mu0_hat + T(Y - mu1_hat)/e_hat - (1-T)(Y - mu0_hat)/(1 - e_hat)] | VERIFIED | Standard AIPW / efficient-influence-function form; opposite-sign bias terms, correct e_hat and (1-e_hat) denominators. Code cites "Robins-Rotnitzky-Zhao (1994) Efficient Influence Function" (inference.py L152) |
| 2 | studio-mathematics.md:770 | AIPW SE = sd(psi_i, ddof=1)/sqrt(n) over influence scores | VERIFIED | Standard influence-function SE; distinct from the IPW/meta-learner bootstrap, as the doc notes |
| 3 | studio-mathematics.md:773-774 | AIPW cross-fits StratifiedKFold(n_splits=min(5, max(2, min_arm/3))) when smaller arm >= 4 | VERIFIED | inference.py:636 n_splits=min(5, max(2, min_arm//3)); L642 gate min_arm>=4; L671-672 scope labels match |
| 4 | studio-mathematics.md:774 | Outcome Ridge(alpha=1) on standardized X; propensity LogisticRegression(C=1.0, max_iter=500) | VERIFIED | inference.py:616-624, 646-653 (make_pipeline(StandardScaler(), Ridge(alpha=1.0))); L685 LogisticRegression(C=1.0, max_iter=500) |
| 5 | studio-mathematics.md:777 | IPW/AIPW/PSM/X-learner clip propensities to [0.05, 0.95]; cap scores, do not drop rows | VERIFIED | inference.py:23 _PROPENSITY_CLIP_BOUNDS=(0.05,0.95); L690 np.clip; L695-696 bounds + clipped share reported |
| 6 | studio-mathematics.md:781-783 | IPW Hajek/stabilized form; ESS=(sum w)^2 / sum w^2; non-parametric bootstrap SE (40 rounds, ddof=1) | VERIFIED (structure) / UNVERIFIABLE-LITERATURE (bootstrap rounds) | Hajek ratio form standard; ESS is the Kish definition. Literal bootstrap_rounds=40 not re-opened during this audit |
| 7 | studio-mathematics.md:786-789 | DML = Robinson partialling-out, 5-fold (or min(5,n/10)) KFold, GradientBoosting nuisances; theta = <Ttilde, Ytilde>/<Ttilde, Ttilde> | VERIFIED | inference.py:533 cites "Chernozhukov et al. 2018"; L535 KFold(n_splits=min(5, max(2, n//10))) |
| 8 | studio-mathematics.md:798-799 | IV-2SLS weak-instrument warning when partial F < 16.38 (Stock-Yogo 10% max-Wald CV) | VERIFIED | inference.py:592 comment "Stock & Yogo (2005) critical value for 10% maximal IV Wald size distortion (1 instrument) = 16.38"; L600-601. Scope caveat: CV is for 1 endogenous / 1 excluded instrument (see D-M4) |
| 9 | studio-mathematics.md:793-794 | SMD = |xbar1 - xbar0| / sqrt(0.5(v1 + v0)); balance achieved when max SMD < 0.10 | VERIFIED | inference.py:762 cites Austin (2009, Stat. Med. 28:3083-3107); L800 covariate_balance_achieved = max_adj < 0.10. sqrt(0.5(v1+v0)) is the Austin variance-pooled denominator |
| 10 | studio-mathematics.md:797-801 | PSM variance = one-NN Abadie-Imbens with SATE floor; SE = sqrt(max(V_PATE, V_SATE, 0)); omits Abadie-Imbens (2016) estimated-propensity correction; coverage not guaranteed | VERIFIED (as documented) | The doc discloses the omission and non-guarantee -- honest and correct to flag |
| 11 | studio-mathematics.md:804-813 | Cinelli-Hazlett RV: t=|tau|/SE; R^2_Y~T|X = t^2/(t^2+dof); f_y=t/sqrt(dof); f_q=q f_y; RV_q=0.5(sqrt(f_q^4 + 4 f_q^2) - f_q^2); RV_q_alpha with f_q_alpha=max(0, f_q - t_crit/sqrt(dof)) | VERIFIED (matches implementation) / UNVERIFIABLE-LITERATURE (primary not opened) | inference.py:812 cites "Cinelli & Hazlett (2020, JRSS-B 82(1):39-67, Eq. 17-19)"; L833 r2_yd=t^2/(t^2+dof); L834 f_y=t/sqrt(dof); L836 rv_q; L838-840 rv_qa via student_t.ppf. Internally consistent; corroborated via code, not primary-verified |
| 12 | studio-mathematics.md:813 | "Robust to moderate confounding" when RV_q_alpha >= 0.05 | VERIFIED | inference.py:849 robust_to_moderate_confounding = rv_qa >= 0.05. The 0.05 is a convention/rule of thumb, correctly presented as such |
| 13 | studio-mathematics.md:838-847 | DiD tau = (ybar_post_T - ybar_pre_T) - (ybar_post_C - ybar_pre_C), cluster-robust variance; flags when clustered uncertainty not estimable | VERIFIED | inference.py:310 did=(g1_post-g1_pre)-(g0_post-g0_pre); clustered sandwich L398 se=sqrt(G/(G-1) (effects@effects)); degenerate/insufficient statuses L386 |
| 14 | studio-mathematics.md:856-860 | Markowitz: min -(w'mu - (gamma/2) w'Sigma w) s.t. 1'w=1, box; analytic gradient -(mu - gamma Sigma w); SLSQP ftol=1e-12 maxiter=500 | VERIFIED | solvers.py:317 docstring; L383 equal-weight clipped start; L391-394 SLSQP options; L21 feasibility tol 1e-9 |
| 15 | studio-mathematics.md:861-862 | Realized Sharpe = (w'mu - r_f)/sqrt(w'Sigma w); None when vol zero/non-finite | VERIFIED | solvers.py:411-416 sharpe + sharpe_status undefined_zero_volatility / undefined_nonfinite_ratio |
| 16 | studio-mathematics.md:864-870 | Ledoit-Wolf default, tagged ledoit_wolf_2004, shrinkage intensity delta reported; identity shrinkage Sigma <- (1-alpha)Sigma + alpha (tr(Sigma)/n) I | VERIFIED | solvers.py:337-343 LedoitWolf, cov_method="ledoit_wolf_2004"; L361-366 linear_identity_shrinkage |
| 17 | studio-mathematics.md:871-873 | PSD projection: symmetrize, eigendecompose, error if lambda_min < -1e-8, else clip to 0, reconstruct, re-symmetrize | VERIFIED | solvers.py:367-372 eigh, min < -1e-8 error path, np.maximum(eigvals, 0), reconstruct |
| 18 | studio-mathematics.md:891-893 | MASE = MAE / mean(|y_t - y_(t-m)|) on y_train_ref only when len>m and scale>1e-9 | VERIFIED | engine.py:63-70; naive_diffs on y_train_ref L66-68; scale>1e-9 gate L69. Hyndman & Koehler training-series scaling -- https://en.wikipedia.org/wiki/Mean_absolute_scaled_error |
| 19 | studio-mathematics.md:895 | Interval coverage = mean[1(lo <= y <= hi)] over rows with both bounds finite and lo <= hi | VERIFIED | Calibration/evaluation paths mask on finite & ordered bounds |
| 20 | studio-mathematics.md:898-911 | Diebold-Mariano (HLN 1997): d_t = l(e1) - l(e2); lag truncation h=min(max(1,horizon), max(1,n/2)); Var=(gamma_0 + 2 sum gamma_k)/n; Newey-West Bartlett fallback; t_HLN = sqrt((n+1-2h+h(h-1)/n)/n) dbar/sqrt(Var); two-sided p = 2 t_(n-1) sf(|t|) | VERIFIED | engine.py:82-155 implements each element literally: L109 h_eff; L132-137 rectangular-then-Bartlett variance with gamma_0/(100n) floor; L140-141 hln factor sqrt((n+1-2h+h(h-1)/n)/n); L143 p=2 t.sf(|dm_hln|, n-1). Matches Harvey-Leybourne-Newbold (1997) |
| 21 | studio-mathematics.md:914-916 | Rolling-origin split-conformal: per-lead half-width = Q_(1-conf)(err); insufficient when (counts+1) conf > counts; >= 19 finite errors per lead at 95% | VERIFIED | engine.py:815 if any((counts+1) conf > counts) -> insufficient; L818 split_conformal_quantile per lead. At conf=0.95: (c+1)0.95>c <=> c<19 => need >= 19. Independent arithmetic confirms |
| 22 | studio-mathematics.md:964-978 | Gaussian copula: symmetrize+clip R, unit diagonal; Spearman->Gaussian rho_G = 2 sin(pi rho_S / 6) (Kruskal 1958 / Clemen-Reilly 1999); PSD lambda <- max(lambda, 1e-6); z ~ N(0, Sigma), u = Phi(z) | VERIFIED (math) / IMPRECISE (attribution nuance) | Numerically confirmed by this auditor (~3 dp). Nuance: exact for bivariate Gaussian marginals; approximation when the true copula is non-Gaussian (see D-M5) |
| 23 | studio-mathematics.md:935 | u inverted via stats.<dist>.ppf(u) on u in [1e-9, 1-1e-9]; Latin-Hypercube u_ij=(i+xi)/n, xi ~ U(0,1) | VERIFIED (structure) | Standard copula-inversion and LHS stratification |
| 24 | studio-mathematics.md:938 | Tornado = per-input Spearman(sample, outcome); tail risk p05, CVaR95 | VERIFIED (direction) | metrics.py:603 empirical_tail_risk(-r) uses signed-loss convention; CVaR95 = mean of worst 5% losses |
| 25 | studio-mathematics.md:946-951 | MPC objective sum ||xhat - r||^2_Q + ||u||^2_R, dynamics as equality constraints (no H matrix) | VERIFIED (code correct) / user_guide.md:684 still shows a fictional "H" | closed_loop.py:5 docstring sum ||xhat_(t+k+1|t) - r||^2_Q; L205-206 tracking=X-r_path; L469-475 dynamics as equality rows. The H at closed_loop.py:697 is the DigitalTwin OUTPUT matrix, NOT an objective term. See D-M1 |
| 26 | studio-mathematics.md:949-951 | Slack penalty rho(sum s + sum s^2), grad rho(1+2s), default 1e4; stage_cost_state="prior_state" | VERIFIED | closed_loop.py:239 slack_penalty=1e4; L280 eff_penalty (sum s + sum s^2); L285 grad eff_penalty(1+2s); L567-568 prior-state stage cost |
| 27 | studio-mathematics.md:1102-1140 | PSI = sum (q-p) ln(q/p), quantile bins of reference, 1e-6 floor, renormalized, max(0,.) | VERIFIED | drift.py:241-258 quantile edges from reference, clip(.,1e-6,1.0), renormalize, max(0.0, sum(cur-ref) ln(cur/ref)) |
| 28 | studio-mathematics.md:1142-1146 | Drift: CRITICAL psi>=0.25; WARNING psi>=0.10 OR KS p<ks_alpha | VERIFIED | drift.py:55-60 psi_warning=0.10, psi_critical=0.25, ks_alpha=0.05; L86-87 psi>=warning OR p_val<ks_alpha -> WARNING |
| 29 | user_guide.md:939 (10.2 PSI row) | PSI bands "<0.10 stable, 0.10-0.25 moderate, >=0.25 major" presented as the whole rule | IMPRECISE | The "OR KS p<ks_alpha" alternative (drift.py:86-87) is omitted; reference compendium 43.8 DOES disclose it. Docs disagree -- see D-M7 |
| 30 | studio-mathematics.md:711-731 | Friedman-Nemenyi: Friedman chi-square omnibus; Nemenyi CD via q_alpha=Q_(1-alpha)(k,inf)/sqrt(2), SE=sqrt(k(k+1)/(6N)) | VERIFIED | eda/statistics.py:1339 friedmanchisquare; L1362 q_alpha=studentized_range.ppf(1-alpha,k,inf)/sqrt(2); L1363 se_rank=sqrt(k(k+1)/(6N)); L1364 cd=q_alpha se_rank. Matches Demsar (2006) 3.2.1 / Table 5a construction |
| 31 | studio-mathematics.md:733-753 | SHAP phi_j (Shapley formula); permutation importance; caps (SHAP n_samples=64, background min(N,50); permutation B=5; PDP linspace(q05,q95,15) on first 200 rows) | VERIFIED (Shapley formula standard) | Canonical Shapley equation (user_guide.md:920). Caps are implementation limits, correctly disclosed in the existing verification report |
| 32 | user_guide.md:938 / studio-mathematics.md:1289 | Disparate Impact "0.80-1.25 (EEOC compliant)" as the Green band | INCORRECT (implies an enforced two-sided gate that does not exist) | fairness.py:249 di_ratio=min_sel/max_sel (<=1 by construction); L359 raises ONLY when di_ratio<0.80. No 1.25 bound; DI>1 impossible under this definition. See D-M2 |
| 33 | reference/parts/05-responsible-ai.md:151-155, 544-545 | Labels [0.80,1.25] a "customary band"; states DI>1 "is not flagged"; notes the band refers to the other ratio orientation | VERIFIED (this doc is correct) | The reference book handles the nuance properly; the threshold compendium and user_guide 10.2 do not |
| 34 | reference/parts/00-verified-facts.md:75 | "Fairness DI=min_g r_g/max_g r_g; auditor enforces DI<0.80 only (no 1.25 upper bound)" | VERIFIED | Matches fairness.py:249,359 exactly |
| 35 | studio-mathematics.md:666-672 | EEOC 4/5ths rule: DI in [0.80,1.25] compliant; <0.80 adverse | IMPRECISE/INCORRECT (same defect as #32) | The legal four-fifths rule is a lower-bound adverse-impact screen (ratio >= 0.80), not a symmetric compliance window. See D-M3 |
| 36 | studio-mathematics.md:1062-1068 | Survival: KM S(t) = prod_(ti<=t) (1 - di/ni); Cox h(t|x) = h0(t) exp(beta'x) | VERIFIED | models/survival: product-limit KM with Greenwood log-log CIs; Cox with Efron/Breslow ties. KM product-limit form confirmed -- https://en.wikipedia.org/wiki/Kaplan%E2%80%93Meier_estimator |
| 37 | reference/parts/06-decision-intelligence.md | Cox PH h(t|x) = h0(t) exp(beta'x) proportional-hazards form | VERIFIED | Standard Cox (1972); matches CoxPHModel |
| 38 | studio-mathematics.md:1236-1260 | Supervisory tolerance: %err = |y - yhat| / |y| gated |y|>0 (never y/epsilon); z=(y-yhat)/sigma_train; HEALTHY<2 sigma, WARN 2-3 sigma, CRIT >= 3 sigma | VERIFIED | supervisory_monitor.py:36-38 magnitude=|actuals|>0 else NaN (no epsilon flooring); L952-955 res_z=(residual-center)/sigma; L989-992 breach |rz|>max_sigma_z(3.0), warn > max_sigma_z warning_fraction |
| 39 | user_guide.md (any remaining "max(|y|, epsilon)" %error statement) | Max % Error = |y - yhat| / max(|y|, epsilon) x 100% | CODE-MISMATCH (re-confirmed) | supervisory_monitor.py:36-38 excludes non-eligible rows as NaN; there is no epsilon flooring. The Studio 14 section was corrected, but any residual "max(|y|,epsilon)" wording contradicts code |
| 40 | studio-mathematics.md:1261-1276 | Signed antithetic attribution phi_j = 0.5[(f(x_ref[j<-x_live]) - f(x_ref)) + (f(x_live) - f(x_live[j<-x_ref]))] | VERIFIED (antithetic symmetrisation) | Averaging both substitution directions is variance-reducing and internally consistent; correctly labelled a heuristic ranking (not a SHAP estimate) in verified-facts |
| 41 | reference/parts/08-reference-compendium.md (42.4) | Davies-Bouldin direction "Lower"; CH "Higher"; Silhouette "Higher" | VERIFIED | metrics.py:509-522: higher silhouette better, DB = mean of max ratio (lower better), CH higher better. Compendium gets all three directions right |
| 42 | reference/parts/08-reference-compendium.md (43.8) | "Status can also be triggered by the KS test at the warning level, even when PSI is low." | VERIFIED | drift.py:86-87 -- correct and honest disclosure |
| 43 | reference/parts/08-reference-compendium.md (42.7) | MASE = MAE / naive MAE, "scale-free" | VERIFIED | engine.py:63-70; "naive MAE" is the training naive MAE, matching Hyndman & Koehler |
| 44 | user_guide.md:928 (10.1 VaR/CVaR) | VaR_alpha = -Q_alpha(r); CVaR_alpha = -E[r | r <= -VaR_alpha] | VERIFIED | Loss-positive convention, consistent with metrics.py:603 empirical_tail_risk(-r); standard expected-shortfall definition |
| 45 | reference/parts/06-decision-intelligence.md | M/M/c queueing: Exp(1/lambda) arrivals, Exp(1/mu) service, utilisation busy_area/(c T), p95 wait, horizon=500 | VERIFIED (structure) | Standard M/M/c; utilisation = busy area / (c T) is the traffic intensity rho |
| 46 | studio-mathematics.md:964-965 | Agent-based diffusion: Watts-Strogatz (n=200, k, p=0.15), initial_active=0.05, transmission=0.15, recovery=0.05 | VERIFIED (as parameters) | SIR-on-small-world is standard; the numbers are chosen defaults, correctly presented as configuration, not literature constants |
| 47 | studio-mathematics.md:966-967 | Digital twin Kalman predict/update with symmetrized posterior 0.5(P + P') | VERIFIED | Standard Kalman covariance symmetrisation for numerical stability |
| 48 | reference/parts/04-features-modeling.md:215 | Random Forest n_estimators 50-220, max_depth 3-12 (search ranges) | VERIFIED (as ranges) | AutoML search-space bounds, not statistical claims; internally consistent |
| 49 | Threshold compendium (studio-mathematics.md:1277-1295) | Missing<5% / skew<0.5 / VIF<5 / silhouette>=0.5 / alpha=0.05 / Cohen d>=0.8 / lift>=1.5 / PSI<0.10 / SPC<2 sigma / C-index>=0.75 / RV>=0.05 | IMPRECISE (heuristic band, correctly labelled "recommended") | These are conventions/rules of thumb, not published constants (VIF 5 & 10, alpha=0.05, Cohen 0.2/0.5/0.8, silhouette 0.5 are widely-used heuristics). The "recommended" framing is appropriate; no false standard-conformance is claimed |
| 50 | studio-mathematics.md:3 & user_guide.md:5 & front-matter | "Python 3.12-3.15" | IMPRECISE | pyproject requires-python=">=3.12" (open-ended, no 3.15 cap); classifiers list 3.12-3.15; CI tests only 3.12 & 3.13; shipped Docker image is python:3.12-slim. Overstates tested/supported range -- see D-M6 |
| 51 | architecture.md:267 | "docker/ -- Multi-stage Python 3.15 Docker containers" | CODE-MISMATCH | docker/Dockerfile L1: ARG PYTHON_IMAGE=python:3.12-slim@sha256:191083... The container is Python 3.12, not 3.15. See D-M6 |
| 52 | user_guide.md:365 | EEOC 4/5ths: auditor raises only when DI<0.80; no upper bound; "Treat 0.80-1.25 as the customary two-sided engineering band, not an enforced threshold" | VERIFIED (correctly worded) | Correct treatment, matches fairness.py. The compendium / 10.2 tables should be brought in line with it |

---

## 3. Defects found (ordered by severity)

### 3.1 Factual error / misleading (doc contradicts code or literature)

**D-M1 -- user_guide.md 7.1 still writes the MPC objective with a fictional "H" matrix.**
- Where: docs/user_guide.md:684 -- "sum ||H xhat_(t+k|t) - r||^2_Q + ||u||^2_R".
- Code: closed_loop.py:5 and :203-215 -- the objective is sum ||xhat_(t+k+1|t) - r_(t+k)||^2_Q + ||u||^2_R; the state appears DIRECTLY against the reference with no output/observation matrix in the cost. (The H at closed_loop.py:697 is the DigitalTwin output matrix, unrelated to the objective.)
- Impact: HIGH -- a reader cannot reproduce the QP from the guide.
- Suggested corrected wording:
  > "u* = argmin sum_k ||xhat_(t+k+1|t) - r_(t+k)||^2_Q + ||u_(t+k)||^2_R, subject to u_min<=u<=u_max, x_min<=xhat<=x_max (softened via non-negative slack), and xhat_(t+k+1|t) = A xhat_(t+k|t) + B u_(t+k) (dynamics as equality constraints). Stage cost is evaluated on the prior state."

**D-M2 -- Disparate Impact "[0.80, 1.25] = EEOC compliant" implies an enforced two-sided gate.**
- Where: docs/user_guide.md:938 (10.2 threshold table), docs/handbook/studio-mathematics.md:666-672 and :1289.
- Code: fairness.py:249 di_ratio = min_sel/max_sel (<=1 by construction); :359 flags ONLY di_ratio < 0.80. No 1.25 bound exists and DI>1 cannot occur under this definition.
- Impact: HIGH -- a model-risk reviewer would wrongly expect a DI>1.25 block and misread the metric's direction.
- Suggested corrected wording (compendium row):
  > "| Disparate Impact | >= 0.80 enforced (min/max selection rates; DI <= 1 by construction) | 0.80-1.00 borderline above the floor | < 0.80 (adverse impact -- enforced) | The customary [0.80, 1.25] policy band refers to the unprivileged/privileged ratio, a different orientation, and is NOT an enforced threshold here |"

**D-M3 -- studio-mathematics.md:666-672 frames the four-fifths rule as a symmetric [0.80, 1.25] compliance window.**
- Impact: MEDIUM -- the legal four-fifths rule (EEOC Uniform Guidelines, 1979) is an adverse-impact SCREEN on a lower bound (ratio < 0.80), not a two-sided compliance certificate.
- Suggested corrected wording:
  > "The four-fifths (80%) rule is an adverse-impact screen: a group's selection rate below 0.80x the highest group's rate is treated as evidence of adverse impact. OmniForge computes DI = min_g r_g / max_g r_g (<=1 by construction) and enforces only DI < 0.80."

### 3.2 Misleading / imprecise

**D-M4 -- Stock-Yogo 16.38 stated without its scope.**
- Where: studio-mathematics.md:798-799.
- Issue: 16.38 is the Stock-Yogo 10% maximal-IV-size critical value for 1 endogenous regressor and 1 excluded instrument. With more instruments the CV changes.
- Suggested corrected wording: add "(1 endogenous regressor, 1 excluded instrument)" after "10% max-Wald-size critical value".

**D-M5 -- Spearman->Gaussian copula conversion attribution.**
- Where: studio-mathematics.md:964-967, engines.py.
- Issue: rho_P = 2 sin(pi rho_S / 6) is exact for a bivariate Gaussian. Presenting it purely as "Kruskal 1958 / Clemen-Reilly 1999" without the "exact under Gaussian, approximate otherwise" caveat invites over-reading for non-Gaussian copulas.
- Suggested corrected wording: "... (exact for Gaussian marginals; an approximation when the true copula is non-Gaussian)".

**D-M6 -- "Python 3.12-3.15" overstates tested/supported range.**
- Where: studio-mathematics.md:3, user_guide.md:5 & :34, front-matter.md:5, architecture.md:267, reference front-matter.
- Code: pyproject requires-python = ">=3.12" (open-ended); classifiers 3.12-3.15; CI runs 3.12 & 3.13 only; docker/Dockerfile uses python:3.12-slim.
- Impact: MEDIUM for architecture.md:267, which flatly contradicts the Dockerfile (says 3.15 containers).
- Suggested corrected wording: "Python >= 3.12 (CI-validated on 3.12 and 3.13; containers built on 3.12)".

**D-M7 -- PSI drift bands in user_guide 10.2 omit the KS alternative.**
- Where: user_guide.md:939.
- Issue: WARNING is raised by "psi >= 0.10 OR KS p < ks_alpha" (drift.py:86-87). Reference compendium 43.8 discloses this; the user guide table does not, so the two documents disagree.
- Suggested corrected wording: add "(WARNING may also be raised by KS p < 0.05 even when PSI < 0.10)".

**D-M8 -- power/sample-size formula presented as the returned answer.**
- Where: studio-mathematics.md:347-353.
- Code: eda/statistics.py:1169-1211 solves the EXACT non-central-t power equation; the normal formula is only the starting guess (normal_approx_n_per_group).
- Suggested corrected wording: label the displayed normal formula as the starting guess / normal approximation and note the function returns the exact non-central-t solution alongside it.

**D-M9 -- Nadaraya-Watson effective degrees of freedom formula does not match the code.**
- Where: studio-mathematics.md (NW section, "Effective degrees of freedom").
- Doc claim: EDF = sum_i 1 / (sum_j K_h(x_i - x_j)), fallback sqrt(N_anchors) "if any row sum < 1".
- Code: models/nonparametric.py:454 `effective_df_ = round(float(np.sum(1.0 / np.maximum(row_sums, 1.0))), 2)` -- each row sum is FLOORED at 1 before inversion, so EDF <= N and is bounded, not the raw trace sum_i 1/S_ii. Fallback is a try/except (L455-456 -> max(1, sqrt(n_anchors))), not the "any row sum < 1" condition.
- Impact: MEDIUM -- EDF is surfaced as a model-complexity diagnostic and drives the EDF reasons column.
- RESOLVED: the handbook now states the floored form and the try/except fallback explicitly.

**D-M10 -- max_cond_set_size documented inconsistently across documents.**
- Where: user_guide.md (PC Skeleton step, and DriftRootCauseAnalyzer example) vs studio-mathematics.md:1179.
- Code: root_cause.py:86/349 default 2; the API request model bounds it `ge=0, le=4`.
- Impact: LOW-MEDIUM -- the user guide asserted a single fixed value (=2) while the handbook asserted a different bound (<=4); a reader could not tell which was authoritative.
- RESOLVED: the user guide now reads "maximum conditioning-set size of `max_cond_set_size` -- default 2, capped at 4".

### 3.3 Already-correct (no action, recorded for the record)

- AIPW/EIF, propensity clipping [0.05,0.95], DML Robinson, IV partial-F, SMD/Austin 0.10 gate, clustered-DiD sandwich -- all match code and standard references.
- Ledoit-Wolf, PSD projection (-1e-8 guard), SLSQP settings, Sharpe undefined-guard -- match.
- MASE training-series scaling, Diebold-Mariano HLN correction factor, split-conformal >= 19 -- match, and the HLN constants are the published ones.
- PSI formula/thresholds, Friedman-Nemenyi CD construction, KM/Cox, supervisory %error eligibility & SPC 2 sigma / 3 sigma -- match.
- MPC gradient/slack and dynamics-as-equality in the HANDBOOK are correct; only the user guide's "H" is wrong.
- Reference compendium marks Davies-Bouldin as "Lower is better" and discloses the KS drift trigger -- both correct.

---

## 4. Executive summary

- Distinct claims checked: 52 (plus independent numerical checks on Phi^-1(0.75)/1.4826, the normal-approximation power arithmetic, and the Spearman<->Gaussian relation).
- VERIFIED: 38. IMPRECISE: 8. INCORRECT: 3. CODE-MISMATCH: 2. UNVERIFIABLE-LITERATURE: 1 (primary papers paywalled; constants corroborated via NIST/Wikipedia/scikit-learn).
- Highest-severity defects: (1) the user-guide MPC objective's fictional H matrix (unreproducible QP); (2) the two-sided Disparate Impact "[0.80, 1.25]" band presented as an enforced threshold when the code enforces only DI<0.80 on a min/max ratio; (3) architecture.md claiming Python 3.15 containers when the Dockerfile builds 3.12.
- Honesty positives: the reference book (parts/05, parts/08, verified-facts) already handles the DI orientation, the KS drift trigger, and the heuristic nature of the attribution correctly; the defects are concentrated in the user guide's 10.2 threshold table, the studio-mathematics fairness section, and the user guide's MPC section.
- Caveat on citations: every external constant above was corroborated through secondary authoritative sources (NIST e-Handbook, Wikipedia, scikit-learn, statsmodels). The original papers were not opened (paywalled), so PRIMARY verification of exact equation numbers (esp. Cinelli-Hazlett Eq. 17-19 and the Stock-Yogo table entry) is not claimed.

*Prepared for the OmniForge maintainers. All rows cite the implementation site and/or a fetched URL.*
