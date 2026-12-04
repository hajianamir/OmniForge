# Lead Audit Findings — Fairness Engine (evaluation/fairness.py)

Auditor: lead. File read in full (541 lines), verified against Fairlearn, Hardt et al. (2016), Kamiran & Calders (2012), Speicher et al. (2018 KDD), Clopper-Pearson, Hoeffding.

## Point metrics (lines 245-254)
- demographic_parity_diff = max(sel_rates) - min(sel_rates). **OK** — matches Fairlearn demographic_parity_difference (range of selection rates).
- disparate_impact_ratio = min_sel/max_sel (1.0 if max_sel<=1e-12). **OK/CHOICE** — this is the conservative min/max ratio (always ≤ any specific unprivileged/privileged ratio). The 4/5ths rule threshold 0.80 (disparate_impact_min) is the standard EEOC convention. The min/max variant is more conservative than picking the protected group, which is a defensible CHOICE, disclosed by construction.
- equal_opportunity_diff = max(tpr)-min(tpr). **OK**.
- equalized_odds_diff = max(eopp_diff, fpr_diff). **OK** — matches Fairlearn equalized_odds_difference (max of TPR gap and FPR gap).
- TPR = mean(yp | yt==1), FPR = mean(yp | yt==0) per group. **OK** — correct conditional rates.

## Equalized-odds undefined handling (341-357)
- If any group lacks positives (no TPR) or negatives (no FPR), the metric is set to NaN and flagged as a violation ("undefined") rather than silently 0.0. **OK / GOOD PRACTICE** — prevents a false "fair" reading. The comment explicitly notes this.

## Interval estimation (262-306)
- Unclustered: Clopper-Pearson EXACT binomial CI per group, two-sided with Bonferroni across groups: tail = 0.05/(2*len(groups)). lower=beta.ppf(tail, k, n-k+1), upper=beta.ppf(1-tail, k+1, n-k), with boundary guards (k=0→0, k=n→1). **OK** — this is the exact Clopper-Pearson formula.
- Clustered: weighted Hoeffding with Bonferroni. margin = sqrt(-ln(tail)/(2*effective)) where effective = 1/sum(w_c²) (inverse Simpson / effective cluster count), w_c = cluster share within group. Check: -ln(tail) = ln(1/tail) = ln(2/delta) with delta=2*tail=0.05/len(groups); so margin = sqrt(ln(2/delta)/(2*n_eff)) = the standard two-sided Hoeffding bound at level delta, Bonferroni-corrected over groups. **OK** — correct Hoeffding for bounded [0,1] cluster-averaged rates.
- dp_ci: lower = max(0, max_g lower_g - min_g upper_g), upper = max_g upper_g - min_g lower_g (floored/ceiled to 1e-6). **OK** — conservative bounds on max-min difference.
- di_ci: lower = min_g lower_g / max_g upper_g, upper = min(1, min_g upper_g / max_g lower_g). **OK** — conservative bounds on the min/max ratio.

## Statistical parity p-value (282-294)
- 2 groups → Fisher exact on the [selected, not-selected] x groups table. **OK**.
- >2 groups → Pearson chi-square (correction=False); if any expected<5 → Monte Carlo (9999 resamples, seed=42). **OK** — correct small-expected fallback.
- statistically_significant_disparity = p<0.05. **OK**.

## Generalized Entropy Index & Theil — Speicher et al. (2018) (308-331)
- benefit b_i = yp - yt + 1 ∈ {0,1,2} (0=false negative, 1=correct negative, 2=positive prediction TP/FP). **OK** — matches Speicher et al. benefit definition.
- GEI(alpha=2): gei_total = mean((b/mu)² - 1)/2 = (1/(2n)) Σ((b_i/μ)² - 1). The generalized entropy index E_α = (1/(nα(α-1)))Σ((b_i/μ)^α - 1); at α=2 → (1/(2n))Σ((b_i/μ)²-1). **OK** — exact.
- Theil (α=1): theil_val = Σ_{b>0}(b/μ)ln(b/μ)/n_tot. E_1 = (1/n)Σ(b_i/μ)ln(b_i/μ). The b_i=0 terms have limit b·ln b→0, so excluding them (pos_b) and dividing by full n is correct. **OK**.
- Decomposition: between = Σ 0.5 w_g((μ_g/μ)²-1); within = Σ w_g(μ_g/μ)² E_g(2). **OK** — matches the Speicher et al. (2018) additive decomposition E = E_within + E_between for α=2.
- GEI values floored at max(0.0, ...). **OK** (GEI is non-negative by construction).

## Reweighing — compute_reweighing_weights (418-437)
- w(s,y) = P(S=s)P(Y=y)/P(S=s,Y=y) = (p_s*p_y)/p_sy. **OK** — this is the EXACT Kamiran & Calders (2012) reweighing formula to induce statistical independence S⊥Y. Correct.

## Threshold optimization — optimize_group_thresholds (439-541)
- demographic_parity: per-group threshold = quantile(gp, 1 - target_rate) (quantile-matched selection-rate parity). **OK** — exact inverse-CDF threshold to hit a target selection rate.
- equal_opportunity / equalized_odds: grid search (193-point threshold grid × group) minimizing |TPR - target_TPR| (EOpp) or max(|TPR-t|,|FPR-t|) (EOdds), + 0.05*error regularizer. Equalized-odds also refines the shared (target_tpr,target_fpr) over a feasibility grid. This is a faithful implementation of the Hardt, Price & Srebro (2016) "equalized odds post-processing" concept via group-specific ROC operating-point matching. **OK / CHOICE** — the 0.05 error regularizer and grid resolution are engineering choices, not errors; the concept and objective match Hardt et al.

## Thresholds (constructor defaults)
- disparate_impact_min=0.80 (4/5ths rule), demographic_parity_max=0.10, equalized_odds_max=0.10. **OK/CONVENTION** — these are the widely-used defaults; they are configurable constructor args (not hard-coded magic numbers), matching the AGENTS.md guidance that thresholds be constructor arguments.

## Ordering
- Validate/align rows → filter to observed → per-group metrics → point disparities → intervals/p-values → GEI → violations/status. Fail-closed on missing/misaligned/invalid data (never converts out-of-support outcomes into a "pass"). The model_validator (60-70) enforces status↔passed consistency and refuses to "pass" when invalid outcomes exist. **OK** — strong integrity invariants.

## Summary
- NO mathematical BUGs found. All fairness metrics match Fairlearn / the primary literature (Hardt 2016, Kamiran-Calders 2012, Speicher 2018). Interval methods (Clopper-Pearson, Hoeffding+Bonferroni) are the correct authoritative forms. The impossibility result (Chouldechova/Kleinberg) is not violated — the code does not claim calibration AND equalized-odds simultaneously; it reports each separately.
- Only a CHOICE to note: disparate_impact_ratio uses the min/max (conservative) ratio rather than a designated unprivileged/privileged pair; the 0.80 threshold is the standard convention. This is defensible and not a bug, but a reader comparing to a specific protected-group ratio should be aware.
