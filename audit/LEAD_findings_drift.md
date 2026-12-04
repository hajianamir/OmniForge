# Lead Audit Findings — Drift Detection (mlops/drift.py)

Auditor: lead. File read in full (387 lines), verified against the credit-risk PSI convention, Lin (1991), Evidently, Page (1954)/Gama et al. (2014), Bifet & Gavalda (2007).

## PSI — compute_psi (220-258)
- Formula: PSI = Σ (cur_p - ref_p) * ln(cur_p / ref_p). **OK** — this is the EXACT standard PSI (credit-risk / Evidently convention). Direction correct (current minus reference).
- Thresholds psi_warning=0.10, psi_critical=0.25. **OK/CONVENTION** — these are the universally-accepted PSI alert levels (<0.1 stable, 0.1-0.25 moderate, >0.25 significant). Constructor-configurable, not magic numbers.
- Binning: quantile bins on the REFERENCE (n_bins, default 10), open outer bins (-inf, +inf), unique edges. When only 2 edges (binary/two-value numeric) it splits at the midpoint so shifts are still detectable. **OK** — quantile binning on reference is standard; the binary midpoint split is a sound fix for the degenerate 2-bin case.
- Renormalizes after the 1e-6 epsilon floor so both distributions sum to 1 (guarantees non-negative divergence). max(0.0, ...) guards tiny negative from floating point. **OK**.
- Constant-reference special case (231-239): compares mass at the constant vs shifted values with a [1, 1e-6] vs [match, 1-match] two-bin construction. **OK** — a sensible handling of the degenerate constant-reference case that would otherwise divide by zero.

## KS / Wasserstein (79-81)
- ks_2samp (reference two-sample KS, sup|F_ref - F_cur|) and wasserstein_distance (scipy = 1-D Earth Mover = integral |F_ref - F_cur| dx). **OK** — both delegate to scipy reference implementations, correct.

## Jensen-Shannon — compute_jensen_shannon_divergence (185-218)
- JSD = 0.5*KL(p||m) + 0.5*KL(q||m), m=0.5(p+q), using LOG BASE 2 → JSD ∈ [0,1]. **OK** — with log2, JSD is bounded in [0,1] (Lin 1991). This is the correct base for the [0,1] "JS distance squared" convention; a common bug is mixing natural log (giving [0, ln2]) — NOT made here.
- Zero-handling: only sums over p>0 / q>0 terms (correct KL limit x ln x → 0). **OK**.
- Binning: quantile bins on the COMBINED ref+cur (outlier-resilient), open outer bins. **OK** — binning on the pooled data is the correct choice for JSD (asymmetric to binning on one sample).
- clip(., 0, 1). **OK**.

## Categorical drift (102-147)
- Frequencies over the union of categories; PSI on clipped+renormalized freqs. **OK**.
- JS: base-2 categorical JSD (Lin 1991) ∈ [0,1]. **OK**.
- Chi-square test of HOMOGENEITY on the 2×C observed-count table via chi2_contingency. **OK** — correct test (comparing two samples' categorical distributions). p=1.0 fallback if <2 categories or a row sums to 0. **OK**.

## Status logic (83-88, 133-137, 154-161)
- CRITICAL if PSI>=0.25; WARNING if PSI>=0.10 OR KS p<0.05; else HEALTHY. Dataset-level: CRITICAL if any critical feature or drifted_ratio>=0.4; else WARNING if any drifted; else HEALTHY; UNKNOWN if no evaluable features. **OK** — coherent, documented escalation. The >=0.4 dataset ratio is a CHOICE (not a published constant) but reasonable and disclosed in behavior.

## Page-Hinkley — detect_concept_drift_page_hinkley (265-330)
- Incremental mean x̄_t via mean += (x - mean)/count. **OK**.
- Upward: cum_up = alpha*cum_up + (x_t - x̄_t - delta); PH_up = cum_up - min(cum_up). **OK** — this is the standard Page-Hinkley with the optional forgetting factor alpha (Page 1954; Gama et al. 2014 "MOA" formulation used by River). delta is the drift magnitude allowance, threshold the alarm level.
- Downward: cum_down = alpha*cum_down + (x_t - x̄_t + delta); PH_down = max(cum_down) - cum_down. **OK** — correct mirror for detecting downward mean shifts.
- alpha clipped to [0.9, 1.0] (alpha<1 gives exponential forgetting). min_instances gate before alarming. Full state reset (mean, counter, extrema) after a confirmed change-point to avoid cascading false alarms. **OK** — the reset is correct practice.
- Note: with alpha=1 (default) this is the classic cumulative-sum PH; the min/max are global running extrema within the current regime (reset each alarm). **OK**.

## ADWIN — detect_concept_drift_adwin (332-387)
- Scans all admissible cuts (>= min_window_length on each side), computes |mean_left - mean_right| from prefix sums, and compares to a cutoff = sqrt(2*Var*log_term*inv_m) + (2/3)*span*log_term*inv_m where inv_m = 1/|W1| + 1/|W2| and log_term = ln(2 ln n / delta). On drift, advances the window start to the best cut. **OK/CHOICE**.
- This is an ADWIN2-STYLE cutoff using all cuts (not the O(log n) bucket approximation of the original). The harmonic mean_term 1/|W1|+1/|W2| corresponds to the (|W1|·|W2|)/(|W1|+|W2|) factor in Bifet-Gavalda. The log_term ln(2 ln n / delta) is a variant of the ln(4n/delta) original; the (2/3)*span*... linear term adds a range-scaled conservative buffer. The docstring HONESTLY states "Without a known bound on the stream, delta tunes sensitivity, not a guaranteed false-alarm rate" — so this is a disclosed, variance-sensitive ADWIN variant, NOT a claim to the exact Bifet-Gavalda guarantee. **OK as a disclosed CHOICE**; a reviewer wanting the exact published false-alarm bound should use the original epsilon_cut = sqrt((1/2m) ln(4n/δ)) form. Severity: MINOR / disclosed CHOICE (not a bug — it is a valid detector and is documented as such).

## Reference-window integrity
- detect() compares current vs reference supplied by the caller; it does not itself fit on current. Ordering is caller-controlled (reference = training window). **OK** — no internal leakage; the reference/current roles are explicit.

## Summary
- NO mathematical BUGs. PSI formula/thresholds, KS, Wasserstein, JSD (base-2, [0,1]), categorical chi-square homogeneity, Page-Hinkley (with forgetting factor + reset) all match their references exactly.
- One disclosed variant: ADWIN uses a modified cutoff (all-cuts ADWIN2-style) that is sensitivity-tuning rather than the exact Bifet-Gavalda false-alarm guarantee — documented in the docstring, not a bug.
