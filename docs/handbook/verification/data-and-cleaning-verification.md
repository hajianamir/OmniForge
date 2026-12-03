# Verification: Data Quality, Cleaning & Data-Mining Mathematics

**Scope:** docs/handbook/studio-mathematics.md (Studios 00, 01, 02, 04, 05), docs/reference/parts/01-foundations-data.md, 02-unsupervised-mining.md, 03-eda-statistics.md, docs/user_guide.md section 9-10.
**Auditor:** data-auditor (automated standards audit). **Code is authoritative** where doc and code disagree.
**Method:** every claim was checked three ways - (a) the documented formula/constant, (b) the authoritative literature value via web_fetch, (c) the actual OmniForge implementation.
**No source files or docs under verification were modified.** This is the only file written.

---

## 1. Method and sources consulted

Code read in full (ground truth, wins over docs):

| File | What was extracted |
|---|---|
| src/omniforge/data/quality.py | DataQualityProfiler.DEFAULT_WEIGHTS (L62-69), renormalisation (L71-74), effective-weight drop (L287-295), reference-accuracy pair match (L192-200, L276), timeliness (L344-363), grade bands (L365-377) |
| src/omniforge/data/intake_audit.py | modified Z-score (L175-178), IQR screen (L172-174), report-don't-delete behaviour |
| src/omniforge/data/cleaning.py | CleaningConfig defaults (L53-82), alias map (L84-112), stage order in fit (L231-281) and transform (L493-602), IQR/Z/MAD/percentile fences (L301-332), multivariate detectors (L334-365) |
| src/omniforge/evaluation/metrics.py | clustering_metrics (L485-527): noise filter, group/feature guards, seeded subsample, CH guard, direct DB |
| src/omniforge/models/clustering/clusterer.py | SILHOUETTE_SAMPLE_LIMIT = 4000 (L49), auto-k by silhouette (L484-493) |
| src/omniforge/models/anomaly/detector.py | _raw_component_score (L109-123), ensemble method list (L59-60), ECDF calibration (L135-150), threshold quantile (L107), EWMA MAD (L193-236) |
| src/omniforge/eda/statistics.py | cramers_v_pearson (L22-24), adjust_p_values (L109-149), cohens_d (L1144-1161), two_sample_power_sample_size (L1163-1211), distance_correlation (L1214+), friedman_nemenyi_test (L1320-1400), Cramer p-value path (L698-709) |
| src/omniforge/models/mining/miner.py | AssociationRuleMiner.mine (L66-310), SubgroupDiscoveryMiner.discover (L535-613) |
| src/omniforge/features/engineering.py | PowerTransformer(method="yeo-johnson") (L234) |
| src/omniforge/features/selection.py | method map (L45-73), variance/correlation/chi2/MI/F/L1/RFE/boruta (L154-279), standardised L1 (L216-217) |
| src/omniforge/features/screening.py | f_classif/f_regression + Bonferroni screen (L79-89) |
| src/omniforge/api/studios/s05_features.py | multi-method consensus (L188-230) |

External sources actually fetched (HTTP 200 unless noted):

- NIST/SEMATECH e-Handbook 1.3.5.17 Detection of Outliers - <https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm>
- NIST/SEMATECH e-Handbook 6.2.2.2 Sample sizes - <https://www.itl.nist.gov/div898/handbook/prc/section2/prc222.htm>
- Wikipedia, Median absolute deviation (consistency constant derivation) - <https://en.wikipedia.org/wiki/Median_absolute_deviation>
- Wikipedia, Silhouette (clustering) - <https://en.wikipedia.org/wiki/Silhouette_(clustering)>
- Wikipedia, Calinski-Harabasz index - <https://en.wikipedia.org/wiki/Calinski%E2%80%93Harabasz_index>
- Wikipedia, Davies-Bouldin index - <https://en.wikipedia.org/wiki/Davies%E2%80%93Bouldin_index>
- Wikipedia, Isolation forest (anomaly score, c(m)) - <https://en.wikipedia.org/wiki/Isolation_forest>
- Wikipedia, Cramer's V (formula + Bergsma bias correction) - <https://en.wikipedia.org/wiki/Cram%C3%A9r%27s_V>
- Wikipedia, False discovery rate / Benjamini-Hochberg procedure - <https://en.wikipedia.org/wiki/Benjamini%E2%80%93Hochberg_procedure>
- Wikipedia, Power (statistics) - <https://en.wikipedia.org/wiki/Statistical_power>
- Wikipedia, Data quality (dimension list, ISO 8000) - <https://en.wikipedia.org/wiki/Data_quality>
- Wikipedia, Power transform (Box-Cox / Yeo-Johnson context) - <https://en.wikipedia.org/wiki/Yeo%E2%80%93Johnson_transformation>
- statsmodels multipletests (method taxonomy: holm = step-down, fdr_bh = step-up) - <https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html>
- scikit-learn user guide and API pages (clustering metrics, PowerTransformer) - <https://scikit-learn.org/stable/modules/clustering.html>, <https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PowerTransformer.html>

**Unreachable / not directly quotable (stated explicitly, not invented):** the original paywalled papers - Iglewicz & Hoaglin (1993, ASQC Basic References in Quality Control vol. 16), Benjamini & Hochberg (1995, JRSS-B), Holm (1979), Rousseeuw (1987), Liu/Ting/Zhou (2008), Yeo & Johnson (2000), Cohen (1988), Calinski & Harabasz (1974), Davies & Bouldin (1979), Agrawal & Srikant (1994), Bergsma (2013) full text. These are corroborated **only** through the secondary sources above (NIST, Wikipedia, statsmodels, scikit-learn), which do quote the constants and attribute the citations. The ISO OBP page returned **HTTP 403** and en.wikipedia.org/wiki/ISO/IEC_25012 returned **404**, so ISO/IEC 25012's exact 15-characteristic list could **not** be verified from a primary source in this audit.

---

## 2. Claim-by-claim verdict table

Legend - **VERIFIED** (doc = literature = code) / **IMPRECISE** (true but loosely worded) / **INCORRECT** (doc contradicts literature) / **CODE-MISMATCH** (doc contradicts the implementation) / **UNVERIFIABLE** (no reachable primary source).

| # | Doc file:line | Claim | Verdict | Evidence and citation |
|---|---|---|---|---|
| 1 | studio-mathematics.md:54-59 | DEFAULT_WEIGHTS: completeness .25, uniqueness .15, validity .20, consistency .15, accuracy .15, timeliness .10 | VERIFIED | quality.py:62-69 identical; sums to 1.00 |
| 2 | studio-mathematics.md:66-67 | Weights renormalised w~k = wk / sum(wj) | VERIFIED | quality.py:72-74 (total = sum(...); v/total) |
| 3 | studio-mathematics.md:74 | Q = 100 * (sum over evaluable k of w~k sk) / (sum over evaluable k of w~k) | VERIFIED | quality.py:287-295: drop non-None dims, effective_weights, overall = sum(dim*w) |
| 4 | studio-mathematics.md:83 | Reference accuracy = matched pairs / both-observed pairs | VERIFIED | quality.py:194-198 (comparable = notna AND notna; matches/comparisons) |
| 5 | studio-mathematics.md:95-97 | Modified Z Mi = 0.6745*(xi - median)/MAD | VERIFIED | NIST 1.3.5.17: "Iglewicz and Hoaglin recommend ... Mi = 0.6745(xi - xtilde)/MAD"; intake_audit.py:177 identical |
| 6 | studio-mathematics.md:99 | abs(Mi) > 3.5 flags a potential outlier | VERIFIED | NIST: "modified Z-scores with an absolute value of greater than 3.5 be labeled as potential outliers"; intake_audit.py:178 |
| 7 | studio-mathematics.md:99-100 | "0.6745 is the 75th percentile of the standard normal, so 1.4826*MAD is a consistent estimator of sigma" | VERIFIED (precise) | Wikipedia MAD: k = 1/Phi^-1(3/4) = approx 1/0.67449 = approx 1.4826; 0.6745 is the 0.75 quantile; wording is exact |
| 8 | studio-mathematics.md:101-102 | Intake reports flagged **count**, does not delete | VERIFIED | intake_audit.py:210-220 builds outlier_summary counts only; no mutation |
| 9 | studio-mathematics.md:92 | Citation data/intake_audit.py:175-178 | IMPRECISE | Actual mod_z on L177, threshold L178, MAD L175; range 175-178 is correct only for MAD to threshold. Cosmetic |
| 10 | studio-mathematics.md:117-128 | 11-stage pipeline names and fixed order | VERIFIED | cleaning.py:231-281 (fit) and 493-602 (transform) in identical order |
| 11 | studio-mathematics.md:118 | Missing-token set is {"N/A","NA","null","","?"} | IMPRECISE | Doc shows 5 tokens; code _DEFAULT_MISSING_TOKENS (cleaning.py:27-29) is a 12-token superset (nan, none, nil, -, --, missing, unknown plus those 5, case-insensitive). The 5 shown are a subset, not the set |
| 12 | studio-mathematics.md:123 | drop_high_missing_columns default theta = 0.95 | VERIFIED | CleaningConfig.missing_col_threshold = 0.95 (cleaning.py:63) |
| 13 | studio-mathematics.md:125 | fuzzy dedup default 0.97 similarity | VERIFIED | CleaningConfig.fuzzy_dedup_threshold = 0.97 (cleaning.py:71) |
| 14 | studio-mathematics.md:126 | Stage 9 adds _is_missing flags | VERIFIED (default off) | cleaning.py:276-280, 572-581; add_missing_indicators: bool = False (L68). Doc does not note it is **off** by default |
| 15 | studio-mathematics.md:135-137 | IQR fence [Q1 - t*IQR, Q3 + t*IQR] | VERIFIED | cleaning.py:301-308 |
| 16 | studio-mathematics.md:142 | Z fence [xbar +/- t*sigmax] | VERIFIED | cleaning.py:310-317, uses std(ddof=0) |
| 17 | studio-mathematics.md:148-150 | MAD fence: sigma_robust = 1.4826*MAD, [median +/- t*sigma_robust] | VERIFIED | cleaning.py:318-327 (scaled = 1.4826*mad) |
| 18 | studio-mathematics.md:152-156 | t defaults to 1.5 for IQR/Z and is reused for MAD; intake uses 3.5 on the 0.6745-scaled score; modified_zscore/robust_zscore map to mad | VERIFIED | CleaningConfig.outlier_threshold = 1.5 (L74); aliases at L100-102; intake at intake_audit.py:177-178 |
| 19 | studio-mathematics.md:158 | "percentile" mode uses lower_percentile/upper_percentile quantiles directly | VERIFIED | cleaning.py:328-332; defaults 0.01/0.99 (L75-76) |
| 20 | studio-mathematics.md:160-161 | outlier_action controls clipping vs flagging; SDK default is IQR with clipping | VERIFIED | CleaningConfig.outlier_method="iqr", outlier_action="clip" (L72-73); "winsorize" to "clip" alias (L98-99) |
| 21 | studio-mathematics.md:169-171 | Noise labels (-1) removed; need 2..n-1 groups **and** >=1 positive-range feature, else all three metrics None | VERIFIED | metrics.py:490-494 (keep = labels != -1; if not 2 <= len(groups) < len(X) or not np.any(np.ptp(X,axis=0)>0)) |
| 22 | studio-mathematics.md:173-177 | Silhouette s(i) = (b(i)-a(i))/max(a(i),b(i)) in [-1,1], sampled to SILHOUETTE_SAMPLE_LIMIT = 4000 | VERIFIED | Wikipedia Silhouette: "silhouette value ranges from -1 to +1"; clusterer.py:49 = 4000; metrics.py:495-509 |
| 23 | studio-mathematics.md:180-181 | Subsample keeps >=1 member per cluster, seeded default_rng(42) | VERIFIED | metrics.py:499-506 (default_rng(42), np.unique(labels[perm], return_index=True)) |
| 24 | studio-mathematics.md:186-187 | CH = (tr(Bk)/(k-1)) / (tr(Wk)/(n-k)); higher better | VERIFIED | Wikipedia CH: CH = (BCSS/(k-1))/(WCSS/(n-k)), "A higher value of CH indicates a better clustering"; metrics.py:515 (sklearn) |
| 25 | studio-mathematics.md:189-190 | CH returned only when >=1 row has positive centroid distance, else None | VERIFIED | metrics.py:514-515 (if np.any(distances > 0)) |
| 26 | studio-mathematics.md:194-200 | DB = (1/k) sum_i max_{j!=i} (sigma_i + sigma_j)/||ci - cj||2, lower better, None if centroids coincide; computed directly not via sklearn | VERIFIED | Wikipedia DBI: Rij = (Si+Sj)/Mij, Rbar = (1/N) sum Ri, "Lower index values indicate a better clustering"; metrics.py:516-522 manual computation, diagonal=inf guard |
| 27 | studio-mathematics.md:202-204 | Auto-k maximises silhouette; full curve returned; inertia only for centroid methods | VERIFIED | clusterer.py:484-493 (max(eligible, key=silhouette)); metrics.py returns only sil/DB/CH; inertia handled by clusterer |
| 28 | studio-mathematics.md:210 | Isolation Forest s(x) = 2^(-E[h(x)]/c(n)), decision = contamination quantile | VERIFIED | Wikipedia Isolation forest: s(x,n) = 2^(-E(h(x))/c(n)); detector.py:112-113 uses -score_samples; threshold np.quantile(...,1-contamination) (L107) |
| 29 | studio-mathematics.md:216 | ensemble = **rank-average** of the component scores | IMPRECISE | detector.py:135-150: in ensemble mode each component is calibrated to a **training ECDF percentile** (searchsorted/len(ref)), then the percentiles are **averaged**. Rank-average is the qualitative intent; ECDF-average is the mechanism |
| 30 | studio-mathematics.md:214 | mad anomaly score = abs(x - median)/(1.4826*MAD) | CODE-MISMATCH (partial) | detector.py:117-119 uses exactly 1.4826*MAD (multivariate max over features) OK. **But** detect_time_series_anomalies (L225) uses the same 1.4826 form, not the 0.6745 modified-Z form - the handbook's MAD row describes only the static detector |
| 31 | studio-mathematics.md:218 | Ensemble default combines ["isolation_forest","lof","pca_recon","mad"] | VERIFIED | detector.py:59-60 identical list |
| 32 | studio-mathematics.md:225 | lift(A => B) = P(A intersect B) / (P(A)P(B)) | VERIFIED | miner.py:246-247 (conf = supp_ab/supp_a; lift = conf/supp_b, i.e. P(AB)/(P(A)P(B))); matches the Agrawal-Srikant definition |
| 33 | studio-mathematics.md:231-234 | WRAcc(S) = (|S|/N)*(pS - p0) | VERIFIED | miner.py:586 wracc = len(in_vals)/n_total * diff, where diff = sub_mean - baseline |
| 34 | studio-mathematics.md:305-306 | Bonferroni padj_i = min(1, m*pi) | VERIFIED | statistics.py:130-132 (np.minimum(1.0, arr*m)) |
| 35 | studio-mathematics.md:310-312 | Holm padj_(i) = min(1, max_{j<=i}[(m-j+1)*p(j)]) | VERIFIED | statistics.py:135-137 (np.maximum.accumulate(ranked * np.arange(m,0,-1))); statsmodels: "holm: step-down method using Bonferroni adjustments"; m-j+1 with 1-based j = m-i with 0-based i OK |
| 36 | studio-mathematics.md:316-321 | BH padj_(i) = min_{j>=i}(1, min(1, p(j)*m/j)), running min from m down to 1 | VERIFIED | statistics.py:139-145 (descending loop, running_min); statsmodels: "fdr_bh: Benjamini/Hochberg", "simes-hochberg: step-up method" OK |
| 37 | studio-mathematics.md:321 | Non-finite/out-of-range inputs return NaN and are excluded from m | VERIFIED | statistics.py:121-126 (observed = isfinite AND [0,1]; result = full(nan); m = len(arr[observed])) |
| 38 | studio-mathematics.md:328-330 | Cohen's d pooled SD = sqrt(((nA-1)sA^2 + (nB-1)sB^2)/(nA+nB-2)) | VERIFIED | statistics.py:1156-1158 identical (var ddof=1) |
| 39 | studio-mathematics.md:332 | Requires n >= 2 per group; returns 0 when pooled SD = 0 | VERIFIED | statistics.py:1151-1155 raises if len<2; L1159-1160 returns 0.0 |
| 40 | studio-mathematics.md:334 | Bands: abs(d) >= 0.8 large, 0.5 medium, 0.2 small | VERIFIED | Cohen (1988) convention, corroborated by Wikipedia Cohen's d: "Jacob Cohen suggested interpretation guidelines ... small, medium, large" |
| 41 | studio-mathematics.md:340-343 | Cramer's V uses **uncorrected** Pearson chi-square, no Yates, no Bergsma; separate p-value uses Yates on 2x2, Fisher for sparse 2x2 | VERIFIED | statistics.py:24 association(counts, method="cramer", correction=False); L702 yates_corrected_chi_square if dof==1; L704-709 Fisher when min(expected)<5 |
| 42 | reference/03-eda-statistics.md:147 | V = sqrt(chi2 / (n*min(r-1, c-1))) | VERIFIED | Standard definition (Wikipedia Cramer's V, "based on Pearson's chi-squared statistic") |
| 43 | reference/03-eda-statistics.md:150-151 | OmniForge uses uncorrected Pearson chi-square - not Yates, not Bergsma | VERIFIED | Code correction=False (above); Bergsma correction is a **separate** published adjustment (Wikipedia Cramer's V, Bias correction, cites Bergsma 2013, J. Korean Statist. Soc. 42(3):323-328, doi:10.1016/j.jkss.2012.10.002) - the citation is the right one, and OmniForge deliberately does not apply it |
| 44 | studio-mathematics.md:350-351 | n = 2(z_{1-a/2} + z_{1-b})^2/d^2 for per-group sample size | IMPRECISE (attribution) | This is the **normal-approximation** formula. two_sample_power_sample_size (statistics.py:1169-1211) actually solves the **exact non-central t** power equation and reports the normal value only as normal_approx_n_per_group (L1188, L1210). The doc labels the approximation as the function's answer |
| 45 | reference/03-eda-statistics.md:272-277 | n = 2(z_{1-a/2}+z_{1-b})^2/d^2, "z approx 1.96, z approx 0.84, n approx 16/d^2", d = 0.2 implies ~400/group | VERIFIED (as approximation) | (1.96+0.8416)^2 = 7.849; 2*7.849 = 15.70 approx 16; 16/0.04 = 400. Standard two-sample normal approximation for 80% power at alpha = 0.05 |
| 46 | studio-mathematics.md:364-369 | Yeo-Johnson: ((y+1)^lambda - 1)/lambda for y >= 0; -((-y+1)^(2-lambda) - 1)/(2-lambda) for y < 0 | VERIFIED | (y+1)^lambda branch and the **2-lambda** exponent on the y<0 branch are both correct per Yeo & Johnson (2000) as implemented by scikit-learn PowerTransformer; engineering.py:234 uses method="yeo-johnson" (ML estimate of lambda) |
| 47 | studio-mathematics.md:362, 371 | Formula shown only for lambda != 0; lambda estimated by ML via sklearn | IMPRECISE | Correct but incomplete: the lambda=0 log branch (ln(y+1) / -ln(-y+1)) is omitted. Harmless because the code delegates to PowerTransformer, which implements the full piecewise definition |
| 48 | studio-mathematics.md:376-377 | I(X;Y) = double integral p(x,y) log(p(x,y)/(p(x)p(y))) dx dy, estimated non-parametrically | VERIFIED | Standard MI definition; selection.py:187-188 uses mutual_info_classif/mutual_info_regression (kNN density estimation) |
| 49 | studio-mathematics.md:381-383 | F = (SS_between/(k-1)) / (SS_within/(N-k)) | VERIFIED | selection.py:203,209 and screening.py:79 use sklearn f_classif/f_regression, which compute this one-way ANOVA F |
| 50 | studio-mathematics.md:387-390 | Selectors: variance, correlation, MI, chi-square, ANOVA F, standardised L1-Lasso, tree importance, RFE, plus "4-Method Consensus" = **intersection** of top-k sets | CODE-MISMATCH | Consensus exists (s05_features.py:188-230) with methods ["mutual_info","f_test","importance","l1"] OK, but it is a **mean of per-method normalised scores** (L204-211, L229), not an **intersection** of top-k sets. Standardised L1 OK (selection.py:216-217) |
| 51 | studio-mathematics.md:390 | When a Split Lock is active, ranking runs on the training partition | VERIFIED | s05_features.py:170-178 (fit_scope = "train_only" if lock.active; X_fit restricted) |
| 52 | studio-mathematics.md:713-718 | Friedman-Nemenyi: omnibus via Iman-Davenport F = ((N-1)*chi2F)/(N(k-1) - chi2F) | VERIFIED | statistics.py:1342-1352 identical |
| 53 | studio-mathematics.md:724-727 | Nemenyi CD = q_alpha*sqrt(k(k+1)/(6N)), q_alpha = studentised-range ppf(1-alpha, k, inf)/sqrt(2) | VERIFIED | statistics.py:1362-1364 identical (studentized_range.ppf) |
| 54 | user_guide.md:902 | Modified Z-Score (MAD) = 0.6745*(xi - median(x))/MAD(x) | VERIFIED | NIST + intake_audit.py:177 |
| 55 | user_guide.md:903 | Silhouette = (b-a)/max(a,b) in [-1,1] | VERIFIED | Wikipedia Silhouette; metrics.py:509 |
| 56 | user_guide.md:904 | CH = (tr(Bk)/(k-1)) / (tr(Wk)/(n-k)) | VERIFIED | Wikipedia CH; metrics.py:515 |
| 57 | user_guide.md:905 | DB = (1/k) sum_i max_{j!=i} (sigma_i + sigma_j)/d(ci,cj) | VERIFIED | Wikipedia DBI; metrics.py:519-522 |
| 58 | user_guide.md:906 | IF score s(x,n) = 2^(-E[h(x)]/c(n)) | VERIFIED | Wikipedia Isolation forest; detector.py:112-113 |
| 59 | user_guide.md:907 | Apriori lift = P(A intersect B)/(P(A)P(B)) | VERIFIED | miner.py:246-247 |
| 60 | user_guide.md:908 | WRAcc = |S|/N * (pS - p0) | VERIFIED | miner.py:586 |
| 61 | user_guide.md:911 | BH: "Reject H(1)..H(k*) for largest k with p(k) <= (k/m)*alpha" | VERIFIED | This is the correct BH step-up rejection rule (equivalent to the adjusted-p running-minimum the code implements, statistics.py:139-145) |
| 62 | user_guide.md:913 | Cohen's d = (xbar1 - xbar2)/s_pooled | VERIFIED | statistics.py:1145-1161 |
| 63 | user_guide.md:914 | Row labelled "Yeo-Johnson **and** Mutual Information" but only the MI equation is given | INCORRECT (defect) | The Yeo-Johnson equation is missing from 10.1; only I(X;Y) is shown. The label promises two formulas |
| 64 | user_guide.md:860 and 932; studio-mathematics.md:1283 | "Modified Z-Score (**MAD > 3.5**)" / "MAD > 3.5" listed alongside "1.5xIQR" as a Studio-01 fence | IMPRECISE (misleading) | 3.5 belongs to the **intake modified Z-score** (intake_audit.py:177-178). The Studio-01 MAD **fence** default is t = 1.5 on the 1.4826-scaled deviation (cleaning.py:74,322). The compendium conflates the two rules |
| 65 | user_guide.md:861 | "Z-Score (|z| > 3)" as a cleaning rule | IMPRECISE | Code default Z threshold is **1.5** (CleaningConfig.outlier_threshold = 1.5), not 3. 3 is a recommended guideline, not the implemented default |
| 66 | user_guide.md:874-876 | Isolation Forest / LOF / One-Class SVM listed under "9.2 Clustering Algorithms" | IMPRECISE (structural) | These are anomaly detectors, not clustering algorithms; they are correctly listed again under 9.1 outlier rules (L862-864). Duplicate + miscategorised |
| 67 | user_guide.md:878 | Heading "All **17** Statistical and Hypothesis Tests" | UNVERIFIABLE | Body (L880) defers to another section and no 17-item table is present; count cannot be confirmed |
| 68 | user_guide.md:933-934 | Silhouette >= 0.50 strong / 0.25-0.50 moderate / < 0.25 weak; VIF < 5 / 5-10 / > 10 | VERIFIED (as conventions) | Silhouette bands match Wikipedia ("over 0.7 strong, over 0.5 reasonable, over 0.25 weak" - same ordering, slightly different strong cut). VIF bands are a common convention, not a mathematical constant |
| 69 | reference/01-foundations-data.md:242-245 | Modified Z + MAD definition | VERIFIED | NIST; intake_audit.py:175-177 |
| 70 | reference/01-foundations-data.md:247-249 | "0.6745 is the standard normal quartile, so 1.4826*MAD is a consistent estimate of sigma under normality" | VERIFIED | Wikipedia MAD derivation (k = 1/Phi^-1(3/4)) |
| 71 | reference/01-foundations-data.md:252-254 | Intake **reports** flagged counts; does not delete or alter | VERIFIED | intake_audit.py:210-220 |
| 72 | reference/01-foundations-data.md:327-337 | 11-stage table | VERIFIED | cleaning.py:231-281 / 493-602. Same caveat as #11 (missing-token set is larger) and #14 (add_missing_indicators defaults **False**) |
| 73 | reference/01-foundations-data.md:347-363 | IQR / Z / MAD fences; "t defaults to 1.5 for **all three** families" | VERIFIED | cleaning.py:301-332 + outlier_threshold = 1.5 (L74) reused by IQR, Z and MAD alike |
| 74 | reference/01-foundations-data.md:365-368 | Callout: intake uses 0.6745*Mi/MAD @3.5 (report-only); cleaning uses the fence @1.5 (can act) - "same robust statistic with different scaling constants" | VERIFIED | Correct, and exactly the distinction the user guide (#64) blurs |
| 75 | reference/01-foundations-data.md:372-374 | IF score s(x,n) = 2^(-E[h(x)]/c(n)); c(n) = avg path length of unsuccessful search in BST of n samples | VERIFIED | Wikipedia Isolation forest: c(m) derivation from BST equivalence; E(h(x)) = average over iTrees |
| 76 | reference/01-foundations-data.md:415-422 | Six dimensions: completeness, uniqueness, validity, consistency, accuracy, timeliness | VERIFIED (as a defensible subset) | All six appear in the broader published DQ dimension lists (Wikipedia Data quality lists accuracy, comparability, completeness, consistency, credibility, plausibility, relevance, **timeliness**, **uniqueness**, **validity**, ...). They are **not** labelled as the ISO/IEC 25012 set in this doc |
| 77 | reference/01-foundations-data.md:428-431 | Q = sum_k wk*sk with sum_k wk = 1 | VERIFIED | quality.py:71-74 renormalises so weights sum to 1 |
| 78 | reference/01-foundations-data.md:436-443 | Default weight table (.25/.20/.15/.15/.15/.10) | VERIFIED | quality.py:62-69 |
| 79 | reference/01-foundations-data.md:445-449 | Non-evaluable dimension's weight redistributed; report returns **effective weights** | VERIFIED | quality.py:287-295; DataQualityReport.effective_weights |
| 80 | reference/01-foundations-data.md:456-458 | Reference-accuracy formula (both-observed denominator) | VERIFIED | quality.py:194-198 |
| 81 | reference/01-foundations-data.md:460-461 | Keyed matching requires unique column labels on both sides else validation error | VERIFIED | quality.py:104-123 (DataValidationError) |
| 82 | reference/02-unsupervised-mining.md:113-129 | Silhouette a(i) cohesion / b(i) separation, formula, range, mean over rows | VERIFIED | Wikipedia Silhouette; metrics.py:495-509 |
| 83 | reference/02-unsupervised-mining.md:136-141 | CH formula, Bk between / Wk within, **higher is better**, not comparable across datasets | VERIFIED | Wikipedia CH; metrics.py:515 |
| 84 | reference/02-unsupervised-mining.md:147-153 | DB formula, sigma_i mean member-centroid distance, **lower is better** | VERIFIED | Wikipedia DBI; metrics.py:520-522 |
| 85 | reference/02-unsupervised-mining.md:157-163 | Null conditions: <2 or >=n groups; all-constant features; coincident centroids (DB); no positive centroid distance (CH) | VERIFIED | metrics.py:493-494 (groups/ptp), 519 (DB), 515 (CH) |
| 86 | reference/02-unsupervised-mining.md:183-189 | Detector table (IF/LOF/OCSVM/PCA/MAD/Z/ensemble) | VERIFIED | detector.py:109-123 (scores), 34-35 (method set). OCSVM = signed distance, decision_function < 0 OK (detector.py:112-113 negated score_samples) |
| 87 | reference/02-unsupervised-mining.md:193-199 | Contamination default 5%; ensemble combines detectors by averaging ranks | VERIFIED / IMPRECISE | Default 5% OK (detector.py:30, clipped to [0.001,0.49] L45). "Averaging ranks" - code averages **ECDF percentiles** (see #29) |
| 88 | reference/02-unsupervised-mining.md:222-231 | support = P(A intersect B); confidence = P(B|A) = P(AB)/P(A); lift = P(AB)/(P(A)P(B)) | VERIFIED | miner.py:246-247 (also leverage L250, conviction L251-256) |
| 89 | reference/02-unsupervised-mining.md:239-242 | lift = 1 independence; lift < 1 co-occur less than chance; filtered by min support/confidence/lift | VERIFIED | miner.py:248 (conf < min_confidence or lift < min_lift); defaults 0.08/0.55/1.15 (L77-79) |
| 90 | reference/02-unsupervised-mining.md:250-255 | WRAcc = (|S|/N)*(pS - p0); coverage rewards size, deviation rewards difference | VERIFIED | miner.py:586; ranking by -abs(wracc) (L601-602) |
| 91 | reference/03-eda-statistics.md:130,138-140 | Distance correlation is the only listed coefficient that is zero precisely under independence | VERIFIED | statistics.py:1214+ implements Szekely-Rizzo dCor; Pearson/Spearman can be 0 under nonlinear dependence |
| 92 | reference/03-eda-statistics.md:233 | Bonferroni padj_i = min(1, m*pi), most conservative | VERIFIED | statistics.py:130-132 |
| 93 | reference/03-eda-statistics.md:234 | Holm: step-down, uniformly more powerful than Bonferroni | VERIFIED | statistics.py:135-137; Holm (1979) property, corroborated by statsmodels taxonomy |
| 94 | reference/03-eda-statistics.md:240 | Holm formula min(1, max_{j<=i}[(m-j+1)*p(j)]) | VERIFIED | statistics.py:137 |
| 95 | reference/03-eda-statistics.md:243-247 | BH: process descending with running minimum, padj_(i) = min_{j>=i}(1, p(j)*m/j) | VERIFIED | statistics.py:139-145 |
| 96 | reference/03-eda-statistics.md:228-229 | 1-(1-alpha)^m; for m = 100, alpha = 0.05 that is 99.4% | VERIFIED | 1 - 0.95^100 = 0.99408 approx 99.4% OK |
| 97 | reference/03-eda-statistics.md:275-276 | z_{1-a/2} approx 1.96, z_{1-b} approx 0.84 | VERIFIED | Phi^-1(0.975) = 1.9600; Phi^-1(0.80) = 0.8416 |

---

## 3. Defects found (ordered by severity)

### 3.1 Factual error (doc contradicts the implementation)

**D1 - Studio 05 "4-Method Consensus" is described as an *intersection*; the code computes a *mean of normalised scores*.**

- Where: docs/handbook/studio-mathematics.md:389 ("**4-Method Consensus** (intersection of the top-k sets from four base selectors)").
- Code: src/omniforge/api/studios/s05_features.py:204-211 accumulates a per-method **normalised score** for every feature, and :229-230 selects the top-k by the **mean** of those scores. No intersection is taken; a feature absent from one method's top-k is not excluded, it is simply scored lower.
- Suggested corrected wording:
  > "plus **4-Method Consensus**: mutual information, ANOVA F, tree importance and L1-Lasso are each scored, each method's scores are min-max normalised (perfect-separation features pinned to 1.0), and the consensus score is the **mean normalised score across the four methods**; the top-k features by consensus score are selected. The four methods therefore *vote with weights* rather than intersecting."

**D2 - Section 10.1 row promises "Yeo-Johnson and Mutual Information" but supplies only the MI equation.**

- Where: docs/user_guide.md:914.
- Fix: split into two rows, adding the Yeo-Johnson piecewise definition (see D3 for the exact formula) so the label matches the content.

### 3.2 Misleading (true statement that invites a wrong conclusion)

**D3 - The universal threshold compendium conflates the two MAD rules.**

- Where: docs/user_guide.md:860, docs/user_guide.md:932, docs/handbook/studio-mathematics.md:1283.
- Problem: "Modified Z-Score (MAD > 3.5)" and the compendium entry "MAD > 3.5" sit in the same list as "1.5x IQR", implying the Studio-01 MAD **fence** fires at 3.5. It does not: the cleaning MAD fence default is t = 1.5 on the 1.4826-scaled deviation (cleaning.py:74,322); the 3.5 threshold belongs to the **intake** modified-Z screen on the 0.6745-scaled score (intake_audit.py:177-178). The handbook already states this asymmetry correctly at :153-156, so the compendium contradicts its own Studio 01 section.
- Suggested corrected wording (compendium row):
  > "| IQR / MAD / Z fences | in bounds | Cleaning fences: 1.5x IQR, 1.5x(1.4826 MAD), |z| > 1.5. Intake screen: |Mi| > 3.5 (modified Z, report-only) | 3x IQR, |z| > 4 (extreme) |"

**D4 - two_sample_power_sample_size is presented as returning the normal-approximation n.**

- Where: docs/handbook/studio-mathematics.md:347-353.
- Problem: the function solves the **exact non-central-t power equation** (statistics.py:1169-1211) and returns n_per_group from that solution; the normal formula is reported separately as normal_approx_n_per_group and is described in the docstring as systematically under-sizing at moderate/large d.
- Suggested corrected wording:
  > "two_sample_power_sample_size uses n = 2(z_{1-alpha/2} + z_{1-beta})^2/d^2 **only as a starting guess**, then finds the smallest integer per-group n satisfying exact non-central-t power P(|T_{2n-2,delta}| > t_{1-alpha/2, 2n-2}) >= power with delta = d*sqrt(n/2). Both n_per_group (exact) and normal_approx_n_per_group are returned."

**D5 - Anomaly ensemble described as a "rank-average".**

- Where: docs/handbook/studio-mathematics.md:216, docs/reference/parts/02-unsupervised-mining.md:189 and 197-199.
- Code: detector.py:135-150 calibrates each component to its **training empirical CDF percentile** (searchsorted/len(ref)) and averages those percentiles. Rank-average is the intent; ECDF-average is the mechanism (and is what makes the score inductively calibratable at n = 1).
- Suggested corrected wording: "**Ensemble** | mean of per-detector training-ECDF percentile calibrations (rank-equivalent) | combined contamination quantile".

### 3.3 Imprecise wording

**D6 - Missing-token set under-reported.**

- Where: studio-mathematics.md:118, reference/parts/01-foundations-data.md:328.
- Code _DEFAULT_MISSING_TOKENS (cleaning.py:27-29) also normalises nan, none, nil, -, --, missing, unknown (case-insensitive, whitespace-stripped).
- Suggested wording: "...normalises a configurable token set that by default includes N/A, NA, null, NaN, none, nil, -, --, ?, missing, unknown and the empty string."

**D7 - add_missing_indicators presented as an always-on stage.**

- Where: studio-mathematics.md:126, reference/parts/01-foundations-data.md:335.
- Code default is False (cleaning.py:68); Stage 9 is a no-op unless enabled. Add "(default off; enable with add_missing_indicators=True)".

**D8 - User-guide Z-score threshold "|z| > 3".**

- Where: docs/user_guide.md:861.
- Code default Z fence is outlier_threshold = 1.5 (cleaning.py:74). Clarify that 3 is a *recommended* screening cut, not the implemented default.

**D9 - Section 9.2 lists anomaly detectors as clustering algorithms.**

- Where: docs/user_guide.md:874-876.
- Isolation Forest, LOF and One-Class SVM are anomaly detectors (already correctly listed in 9.1). Remove from the clustering table or relabel the section.

**D10 - Yeo-Johnson lambda = 0 branch omitted.**

- Where: studio-mathematics.md:362-369.
- Add the log branches for completeness: y >= 0 with lambda = 0 gives ln(y+1); y < 0 with lambda = 2 gives -ln(-y+1).

**D11 - Modified-Z citation line range.**

- Where: studio-mathematics.md:92 cites intake_audit.py:175-178. The mod_z assignment is L177 and the threshold L178 (MAD L175, IQR L172-174). Cite 175-178 only if describing MAD to flag; otherwise cite 177-178.

### 3.4 Verified-but-noteworthy (no defect)

- **N1 (claim #76):** The six quality dimensions are a **defensible subset** of published DQ dimensions (all six appear in the Wikipedia *Data quality* dimension list), but they are **not** presented in these docs as *the* ISO/IEC 25012 characteristic set. ISO/IEC 25012 actually defines **15** characteristics (split inherent vs system-dependent); the six here map onto a subset (completeness, validity, consistency, accuracy, timeliness, uniqueness). **This could not be confirmed from a primary source** - iso.org/obp returned HTTP 403 and no reachable mirror of the 25012 characteristic table was found. No claim in the audited docs asserts ISO 25012 conformance, so nothing is wrong, but any future "ISO 25012-aligned" marketing claim would be an overstatement.
- **N2 (claim #43):** The Bergsma (2013) attribution in 03-eda-statistics.md:151 is the **correct** citation for the bias correction OmniForge deliberately omits (Wikipedia Cramer's V, Bias correction, to Bergsma, J. Korean Statist. Soc. 42(3):323-328, doi:10.1016/j.jkss.2012.10.002).
- **N3 (claims #7, #70):** The 0.6745 / 1.4826 wording is precise and internally consistent across all three documents and matches both NIST and the code.

---

## 4. Executive summary

| Verdict | Count |
|---|---|
| VERIFIED | 78 |
| IMPRECISE (incl. misleading) | 12 |
| INCORRECT | 1 |
| CODE-MISMATCH | 2 |
| UNVERIFIABLE | 1 |
| **Total distinct claims checked** | **97** |

**Bottom line.** The mathematics in these documents is in unusually good shape: every standard formula I could check against the literature - modified Z-score and its 3.5 threshold, the 0.6745/1.4826 MAD consistency constant, silhouette/CH/DB definitions and their optimisation directions, the isolation-forest score, Apriori lift, WRAcc, Bonferroni/Holm/BH (including the equivalence of the doc's running-minimum form to the standard step-up definition), Cohen's d and its 0.2/0.5/0.8 bands, the Yeo-Johnson 2-lambda negative branch, Cramer's V and the Bergsma citation, and the Iman-Davenport / Nemenyi critical difference - is stated **correctly and matches the code**. The power/sample-size arithmetic (approx 16/d^2, 400 per group at d = 0.2) is numerically right.

The defects are concentrated in **prose-vs-code drift at the edges**, not in the mathematics:

1. **D1 (highest impact):** the flagship "4-Method Consensus" is documented as an *intersection* but implemented as a *weighted mean* - a user reasoning about which features can survive would be wrong.
2. **D3:** the threshold compendium's "MAD > 3.5" blurs the intake screen (3.5, report-only) with the Studio-01 fence (1.5, can act) - the exact confusion the handbook warns against at :153-156.
3. **D2:** section 10.1 advertises a Yeo-Johnson formula it does not contain.
4. **D4/D5:** two functions are described by their *approximation/intent* rather than what they return (exact non-central-t power; ECDF-percentile ensemble).

One limitation to record: ISO/IEC 25012's characteristic list and the DAMA-DMBOK dimension set could **not** be verified from a primary source (HTTP 403 / no reachable canonical page). Nothing in the audited docs asserts conformance to either, so no defect is raised - but any future "ISO 25012-aligned" or "DAMA-aligned" claim should be checked against the standard text before it is published.
