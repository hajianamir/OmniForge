# Lead Audit Findings — Causal Inference (causal/inference.py)

Auditor: lead. Read lines 1-759 in full (all estimators, SEs, refutations) + grep of the propensity/overlap helpers. Verified against Robins-Rotnitzky-Zhao (1994), Hájek (1971), Chernozhukov et al. (2018), Künzel et al. (2019), Abadie & Imbens (2006/2008), Stock & Yogo (2005), Donald & Lang (2007), Bertrand-Duflo-Mullainathan (2004).

## IPW (416-449)
- w1=T/e, w0=(1-T)/(1-e). ATE = Hájek/stabilized: mu1=sum(w1·Y)/sum(w1), mu0=sum(w0·Y)/sum(w0). **OK — CORRECT.** Hájek (1971) normalized IPW is shift-invariant and lower-variance than the Horvitz-Thompson form (which is also reported for comparison as horvitz_thompson_ate = mean(w1·Y - w0·Y)). Both variants correct.
- Effective sample size = (sum w)^2/sum(w^2) per arm (ESS). **OK** — the standard weighted ESS (Kish). 
- Propensity clipped to [0.05, 0.95]; clipped share disclosed; overlap diagnostic run on UNCLIPPED raw propensities first so clipping cannot mask a positivity violation. **OK** — excellent practice.
- Covariate balance SMD reported. **OK**.

## AIPW / Doubly Robust (632-678) — default method
- Cross-fitted (StratifiedKFold, oof predictions for BOTH propensity and outcome models). Score: psi = (m1-m0) + T(Y-m1)/e - (1-T)(Y-m0)/(1-e). **OK — CORRECT.** This is the EXACT AIPW / doubly-robust score (Robins-Rotnitzky-Zhao 1994): outcome-regression term + IPW residual corrections. The doubly-robust property (consistent if EITHER propensity or outcome model is correct) holds.
- ATE = mean(psi). **OK**.
- SE = sd(psi, ddof=1)/sqrt(n) — the Efficient Influence Function variance. **OK — CORRECT** (EIF SE; cross-fitting makes the score a valid influence function with a consistent variance estimator).
- CATE = m1_oof - m0_oof. **OK**.
- Data flow is leakage-safe: nuisances are fit on training folds and predict held-out folds (oof). **OK** — no in-sample nuisance leakage.

## DML (520-558) — Chernozhukov et al. (2018) partially-linear
- Cross-fitted residualization: outcome Y on X -> y_res = Y - m(X); treatment T on X -> t_res = T - e(X). ATE = mean(y_res * t_res)/mean(t_res^2) (the Neyman-orthogonal score / partially-linear IV-free moment). **OK — CORRECT.** This is the standard DML partialling-out estimator for the partially linear model Y = θT + g(X) + U.
- SE = sqrt( var(y_res*t_res)/(n * mean(t_res^2)^2) ) — the delta-method/HC variance of the ratio moment. **OK — CORRECT** for the ratio estimator. Uses ddof=1.
- Cross-fitting present (KFold, oof residuals). **OK** — the cross-fitting is what makes DML's Neyman-orthogonality deliver valid inference; present here.

## IV-2SLS (561-605)
- First stage T ~ [1,X,Z]; fitted T̂. Second stage Y ~ [1,X,T̂]. **OK** — correct 2SLS algebra.
- Structural residuals use ACTUAL T (u_struct = Y - [1,X,T]β2), NOT T̂. **OK — CORRECT and importantly so.** Using T̂ in the residual is a well-known 2SLS variance bug; the code explicitly avoids it (comment line 583). 
- SE = HC1 heteroskedasticity-robust sandwich on [1,X,T̂] with dof_adj = n/(n-k). **OK** — correct HC1 (0/1 sandwich with the n/(n-k) correction) applied to the 2SLS second-stage design.
- Weak-instrument: first-stage PARTIAL F = [(RSS_r - RSS_u)/q_excl] / [RSS_u/(n-k_u)] (restricted vs unrestricted first stage), q_excl=1. **OK** — this is the correct partial F (excluded-instrument F) for assessing instrument relevance. Stock & Yogo (2005) 10% maximal-size critical value = 16.38 for 1 instrument, flagged as weak_instrument_warning if F<16.38. **OK — CORRECT** (16.38 is the exact Stock-Yogo TSLS 10%-Wald-size CV for one endogenous regressor and one instrument).

## Meta-learners (607-630)
- S-learner: single model on [X,T], CATE = f(X,1)-f(X,0). **OK**.
- T-learner: separate models per arm, CATE = m1(X)-m0(X). **OK**.
- X-learner: m1,m0 fit per arm; d1 = Y1 - m0(X1), d0 = m1(X0) - Y0 (imputed ITEs); tau1 = regress d1 on X1, tau0 = regress d0 on X0; CATE = e·tau0 + (1-e)·tau1. **OK — CORRECT.** This is the EXACT Künzel, Sekhon, Bickel & Yu (2019) X-learner with the propensity-weighted combination (the weighting e·tau0+(1-e)·tau1 is the published form, which down-weights the poorly-estimated tau when that arm is small). Propensity clipping disclosed.

## DiD (284-345, unclustered)
- did = (g1_post-g1_pre) - (g0_post-g0_pre) — the 2×2 difference-in-differences. **OK**.
- SE = sqrt( var(y11)/n11 + var(y10)/n10 + var(y01)/n01 + var(y00)/n00 ) (each var ddof=1). **OK** — correct for independent observations (the 4 cells are independent samples). 
- Singleton cells (n<2) → zero degrees of freedom → SE/CI/p set to NaN with the estimate still reported. **OK** — honest fail-closed (does not fake a p-value with 0 df).

## Clustered DiD (347-404)
- Cluster-robust sandwich: scores s_i = contrast[cells]·(Y - mean_cell)/count_cell, aggregated per cluster (effects), SE = sqrt( G/(G-1) · Σ effects^2 ) where G = number of clusters. **OK** — this is the cluster-robust (CR0 + G/(G-1) finite-sample factor) variance, the standard fix for the Moulton/downward-biased-SE problem in DiD with clustered data (Bertrand-Duflo-Mullainathan 2004). The G/(G-1) factor is present. **OK**.
- Degrees of freedom = min(arm clusters) - 1 (conservative; Donald-Lang 2007 recommend G-1 per arm), t-distribution with that df for CI and p. **OK** — the conservative df matches Donald & Lang (2007).
- Enforces each cluster in exactly one arm; requires all 4 cells non-empty; insufficient_clusters if df<1. **OK**.
- Each cluster-robust cell standard errors avoid the "too few clusters" trap by using t(G_arm-1). **OK**.

## Identification assumptions & refutations
- Identification_assumptions listed per method (exclusion restriction for IV; exchangeability/overlap/SUTVA for the rest). **OK** — assumptions are surfaced, not hidden.
- Refutations (699-750): placebo-treatment (permute T → ATE≈0), random-common-cause (add noise confounder → ATE stable), 80% subset stability. Labeled honestly as "Sensitivity diagnostics, not hypothesis tests" with a tolerance = max(|ATE|·relative, se_multiplier·scale). **OK** — DoWhy-style, correctly framed as diagnostics not p-values.
- Unobserved-confounder sensitivity (Robustness Value / partial R²-style) reported. **OK**.

## Ordering / integrity
- Validate coding → complete-case filter (with sample accounting) → overlap check → dispatch estimator → SE (analytic if available else bootstrap) → CI/p → CATE summary → sensitivity → refutations. Sample accounting (n_input, n_complete, n_excluded_missing, n_treatment_other_than_0_1) is reported. **OK** — leakage-safe (cross-fitting), fail-closed on non-finite/degenerate inputs.

## Minor notes (CHOICE, not bugs)
- CI/p use the NORMAL z-approximation (1.96) for IPW/AIPW/DML/IV/PSM and DiD (unclustered), rather than a t or cross-fit-adjusted df. For AIPW/DML this is justified asymptotically by cross-fitting (the key DML condition); for small samples a t-based interval would be more conservative. Clustered DiD correctly uses t with Donald-Lang df. Severity: MINOR / disclosed asymptotic choice.
- bootstrap_rounds default 40 (>=10) for IPW/meta-learners where no analytic SE exists; low but disclosed and deterministic (seed=42). Analytic SEs are used wherever a valid closed form exists (AIPW EIF, DML, IV HC1, PSM Abadie-Imbens). Severity: MINOR.
- Propensity clip [0.05,0.95] is a standard trimming bound (a CHOICE), and overlap is diagnosed pre-clipping so it cannot hide separation. **OK**.

## Summary
- NO mathematical BUGs in the causal engine. Every estimator matches its authoritative reference: IPW Hájek, AIPW doubly-robust score + EIF SE with cross-fitting, DML partially-linear Neyman-orthogonal score, IV-2SLS with actual-T structural residuals + HC1 + Stock-Yogo weak-IV F, the three meta-learners per Künzel 2019, and both unclustered and cluster-robust DiD (with G/(G-1) and Donald-Lang conservative df). Cross-fitting is present where required (AIPW, DML) making the inference valid; overlap is checked on unclipped propensities; assumptions and refutations are surfaced honestly. This is an unusually well-implemented causal module.
