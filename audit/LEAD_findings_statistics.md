# Lead Audit Findings — Statistical Testing Engine (eda/statistics.py)

Auditor: lead (root agent). File read in full (1404 lines) and verified by hand-derivation against scipy.stats / statsmodels / primary literature (NIST ESH, Conover, MacKinnon, Stephens, Bonett & Wright).

## Multiple-testing adjustment — adjust_p_values (lines 109-149)
- bonferroni: min(1, p*m). **OK**.
- holm (step-down): ascending sort, adj = cummax(p_(i) * (m-i)) for i=1..m (code uses ranked*m..1). **OK** — matches Holm 1979; monotonicity enforced via np.maximum.accumulate. Correct: larger multiplier on smaller p.
- fdr_bh (step-up): adj_(i) = min over j>=i of (p_(j)*m/j), running min from the largest, capped at 1. **OK** — matches Benjamini-Hochberg 1995 exactly (the running-min from the top is the standard implementation).
- Non-finite/out-of-range p-values excluded (NaN preserved positionally). **OK** (fail-closed, does not corrupt valid entries).

## Normality — normality_test (152-298)
- auto: shapiro for n<=5000 else D'Agostino-Pearson (stats.normaltest). Sensible (Shapiro is unreliable >5000). **OK/CHOICE**.
- shapiro: delegates to scipy stats.shapiro (the real algorithm), subsamples 5000 with seed=42 if larger (documented in details "sampled_from"). **OK**.
- kolmogorov_smirnov: correctly does NOT do the naive kstest(z,"norm") with estimated params (a classic error). Uses statsmodels lilliefors (Lilliefors 1967) when available; otherwise implements the Lilliefors KS statistic (d+, d- with sample-estimated mean/SD) and the Dallal & Wilkinson (1986) + Stephens (1974)/R nortest polynomial p-value approximation. I verified the structure: for n>100 it applies the Dallal-Wilkinson scaling d_eff = D*(n/100)^0.49 and caps n at 100 before the exponential polynomial — this is the published Dallal-Wilkinson (1986) form. **OK** — this is the correct, literature-based normality-KS, not the naive test.
- anderson_darling: see below.

## Anderson-Darling — _anderson_darling_norm_stat_and_pvalue (1024-1043)
- A² from scipy stats.anderson (reference statistic). a* = A²*(1 + 0.75/n + 2.25/n²) — this is the exact Stephens (1986) small-sample correction for the normality AD test. **OK**.
- p-value piecewise formulas (Stephens 1986): a*>=13 → p=0; 0.6<=a*<13 → exp(1.2937 - 5.709a* + 0.0186a*²); 0.34<=a*<0.6 → exp(0.9177 - 4.279a* - 1.38a*²); 0.2<=a*<0.34 → 1-exp(-8.318 + 42.796a* - 59.938a*²); else 1-exp(-13.436 + 101.14a* - 223.73a*²). These are the exact published Stephens (1986) coefficients. **OK** — authoritative, not a crude interpolation.

## t-tests
- one_sample_t_test (300-354): stats.ttest_1samp; SE = sd(ddof=1)/sqrt(n); one-sided CIs use t.ppf(1-alpha,df=n-1); Cohen's d = (mean - popmean)/sd (population mean as reference). **OK**.
- two_sample_test (396-523): 
  - Welch (equal_var=False): SE=sqrt(var_a/n_a + var_b/n_b); df = Welch-Satterthwaite ((se_a2+se_b2)^2)/((se_a2)^2/(n_a-1)+(se_b2)^2/(n_b-1)). **OK** — exact WS degrees of freedom.
  - Student (equal_var=True): pooled_sd = sqrt(((n_a-1)var_a+(n_b-1)var_b)/(n_a+n_b-2)); SE = pooled_sd*sqrt(1/n_a+1/n_b); df = n_a+n_b-2. **OK**.
  - Cohen's d uses pooled SD — correct. 
  - Mann-Whitney: stats.mannwhitneyu (reference). Effect size = rank-biserial r_rb = 2U/(n_a*n_b) - 1 (Kerby 2014). **OK**.
  - CI: Moses/Conover normal-approx rank cutoffs via _pairwise_difference_quantiles; Hodges-Lehmann shift = median of pairwise differences (0.5*mid_lo+0.5*mid_hi). **OK** — HL estimator is the median of all pairwise differences, correct.
  - NOTE (CHOICE, disclosed): the CI uses se_u = sqrt(n_pairs*(n_a+n_b+1)/12) with NO tie correction, and the docstring (line 410) explicitly states "Its rank cutoffs use a normal approximation without tie correction." With heavy ties the interval is anti-conservative. This is a documented, disclosed approximation, not a hidden bug. The p-value itself (from scipy) does handle ties via the normal approximation with tie correction. Severity: MINOR / disclosed CHOICE.

## Variance homogeneity — levene_variance_test (356-394)
- stats.levene(*groups, center=...) with default center="median" (= Brown-Forsythe). **OK** — median-centering is the recommended robust variant. Delegates to reference implementation.

## Multi-group — multi_group_test (525-605)
- one-way ANOVA / Welch ANOVA via stats.f_oneway(equal_var=...). Rescales groups by a common scale factor before the test (scale-invariance of F — legitimate; F-statistic is invariant to a common positive scaling). **OK**.
- eta² = SS_between/SS_total computed on the scaled data — scale-invariant, correct eta-squared. **OK**.
- Kruskal-Wallis via stats.kruskal (reference; scipy applies the tie correction 1 - sum(t³-t)/(N³-N) internally). **OK**.
- Effect sizes (Tomczak & Tomczak 2014): η²_H = (H-k+1)/(N-k); ε² = H/(N-1). Both match the published rank-effect-size formulas. **OK** — correct citations and formulas.

## Correlation — correlation_test (607-679)
- pearson/spearman/kendall via scipy (reference; spearmanr handles ties via average ranks; kendalltau is tau-b). **OK**.
- Fisher-z CI with method-specific SEs: Pearson SE=1/sqrt(n-3); Spearman SE=sqrt((1+0.5r²)/(n-3)); Kendall SE=sqrt(0.437/(n-4)). These are the exact Bonett & Wright (2000) SE formulas. CI = tanh(atanh(r) ± z*SE). **OK** — authoritative and correct. Guards |r|<0.9999 to avoid arctanh blowup. **OK**.

## Chi-square / Cramér's V — chi_square_independence (681-730)
- stats.chi2_contingency (Pearson χ², returns dof, expected). Cramér's V = stats.contingency.association(method="cramer", correction=False) — uncorrected Pearson V, explicitly tagged CRAMERS_V_VARIANT="uncorrected_pearson_cramers_v". **OK** (variant disclosed).
- 2x2 with any expected<5 → falls back to Fisher exact (stats.fisher_exact) and reports OR as statistic. **OK** — correct small-expected-count handling; this is the textbook rule.
- Yates: scipy chi2_contingency applies Yates correction for 2x2 by default; p_value_method records "yates_corrected_chi_square" when dof==1. **OK**.

## VIF — compute_vif_diagnostics (741-788)
- Implemented via per-column linear regression of each predictor on the others (lstsq on standardized, centered columns), VIF = 1/(1-R²) = 1/unexplained_share. Uses intercept-absorbing centering (correct). Caps at min 1.0 (VIF can't be <1). Detects perfect collinearity via residual share <= (eps*shape)² → reports inf. **OK** — this is a numerically-stable, correct VIF. Scaling by max abs before centering is a conditioning improvement, does not change VIF.

## Ljung-Box — ljung_box_autocorrelation_test (790-827)
- Q = n(n+2) * sum_{k=1..h} r_k²/(n-k), p = chi2.sf(Q, h). **OK** — exact Ljung-Box (1978) statistic (note: this is the Ljung-Box form, not the Box-Pierce n*sum r_k² form — correct choice). Autocorrelation r_k = sum(centered[:-k]*centered[k:])/sum(centered²). **OK**. Guards n>=12, constant series. Lags capped at n//5. **OK**.

## Stationarity / ADF — stationarity_test + _adf_mackinnon_fallback (829-984)
- Primary: statsmodels adfuller(autolag="AIC"). **OK**.
- Fallback (pure NumPy): ADF regression Δy_t = a + γy_{t-1} + Σ lagged Δy + ε; test statistic t = γ/SE(γ) (the tau statistic, NOT a Student-t — the comment correctly warns Student-t "severely over-rejects"). Lag order via AIC on a common sample up to Schwert's (1989) bound 12*(n/100)^0.25. Critical values = MacKinnon (2010, Table 2, N=1, constant) response surface CV(T) = b_inf + b1/T + b2/T² + b3/T³ with the tau_c coefficients (-3.43035, -2.86154, -2.56677 for 1/5/10%) — these are the exact MacKinnon constant-only tau_c asymptotic values. **OK** — authoritative; correctly avoids Student-t. p-value via calibrated MacKinnon tau CDF in probit space (interpolated knot table). This is a reasonable, documented finite-sample approximation (p-value is the weakest link but the critical values, which drive the reject decision, are exact MacKinnon). Severity: OK with a minor note that the p-value is a calibrated interpolation, not the exact MacKinnon (1994) p-function.

## Jarque-Bera — jarque_bera_test (986-1021)
- stats.jarque_bera (JB = n/6*(S² + (K-3)²/4)). **OK** — delegates to reference; correct form.

## McNemar — mcnemar_test (1082-1117)
- Exact test: p = binomtest(min(b,c), n=b+c, p=0.5, two-sided). Statistic = (|b-c|-1)²/(b+c) (the continuity-corrected McNemar χ² statistic). **OK** — the exact binomial p-value with the corrected statistic; correct and conservative. Guard b+c=0 → p=1. **OK**.

## Fisher exact — fisher_exact_test (1119-1140)
- stats.fisher_exact (hypergeometric, two-sided). **OK**.

## Numerical-stability helpers (verified correct)
- _scale_for_shape (79-86): affine-normalizes via power-of-two (frexp/ldexp) rescaling + min-shift. Power-of-two scaling is EXACT in IEEE-754 (no rounding), so it does not perturb test statistics that are scale-invariant. Used to avoid overflow/squaring extreme values. **OK** — a sound, lossless normalization.
- _pairwise_difference_quantiles (28-76): exact order-statistics of all pairwise differences via partition for small n*n, or an IEEE-754 key-space binary search (monotone-key trick: bits ^= mask based on sign bit) for large n*n, with a monotone-binary-search on the sorted-other-array and actual rounded-subtraction comparison (handles ties/cancellation). The key(x)/at_key() sign-flip is the standard IEEE-754 total-order trick and is correct. Uses sign exchange (a-b = -(b-a)) to keep row count minimal. **OK** — a careful, correct exact quantile selection; the rank index arithmetic (size-1-k and negation) is consistent.

## Order of calculations
- All tests: compute statistic + p-value FIRST, then effect size/CI, then the reject decision (p<alpha). No case found where the CI or effect size is computed before the statistic it depends on, or where a p-value is derived from a wrongly-ordered statistic. **OK**.

## Summary of this file
- NO mathematical BUGs found. Implementations correctly delegate to scipy/statsmodels reference functions for the core statistics and implement the authoritative analytic formulas for the pieces they hand-roll (AD Stephens p-values, Lilliefors/Dallal-Wilkinson, Bonett-Wright CI SEs, MacKinnon ADF CVs, Holm/BH adjustments, Ljung-Box, McNemar, VIF, Tomczak effect sizes).
- Two disclosed approximations (not bugs): (1) Mann-Whitney CI rank cutoffs omit tie correction [disclosed in docstring]; (2) ADF-fallback p-value is a calibrated MacKinnon interpolation rather than the exact p-function (the critical values driving the decision ARE exact). Cramér's V is the uncorrected variant [disclosed via constant]. Shapiro subsamples at 5000 [disclosed in details].
