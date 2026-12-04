# Lead Audit Findings — Conformal Prediction (evaluation/robustness.py)

Auditor: lead. File read (robustness.py head 1-140); cross-referenced the consumers (forecasting/engine.py:175, models/time_series/ml_forecast.py:123, models/time_series/deep_forecast.py:175, evaluation/interpretability.py:21) via grep.

## split_conformal_quantile (lines 18-40) — THE critical conformal formula
- Implemented: k = ceil((n+1)*(1-alpha)); q_hat = the k-th smallest order statistic; finite_sample_valid = (k<=n). Falls back to clamped index min(max(k,1),n)-1 when k>n (returns near-max score).
- Reference: Angelopoulos & Bates (2021, "A Gentle Introduction to Conformal Prediction", Thm D.1 / split-conformal coverage). The finite-sample-valid split-conformal threshold is the ceil((n+1)(1-alpha))-th order statistic of the calibration nonconformity scores. This is exactly what the code computes.
- **VERDICT: OK — CORRECT.** This is the #1 conformal bug (using the naive np.quantile default, e.g. the "higher"/"linear" interpolation or omitting the +1). It is NOT made here: the code uses the exact order statistic ceil((n+1)(1-alpha)), the exact empirical inverted-CDF quantile at level k/n. Under exchangeability this yields marginal coverage >= 1-alpha.
- finite_sample_valid flag: k<=n iff (n+1)(1-alpha) <= n, i.e. when n is large enough for the guaranteed rank to exist. When invalid, it returns a clamped (near-max) threshold and the docstring explicitly states it is "not a guaranteed threshold", and a warning is logged at calibrate() (131-137) with min_required = ceil((1-alpha)/alpha). **OK** — fail-closed and disclosed, does not silently overclaim coverage.

## ConformalPredictor (43-139)
- LAC (least-classification-ambiguity) score = 1 - P(true class). **OK** — standard LAC nonconformity.
- APS (Adaptive Prediction Sets): _aps_scores_matrix (67-80) computes s(x,y,u) = cum_before + u * p_sorted, with deterministic descending sort (mergesort, preserves tie-break by class index), cum_before = cumulative sum strictly before the class. This is the EXACT Romano, Sesia & Candès (2020, NeurIPS Eq. 7) randomized APS score. **OK** — the randomized version with u ~ Uniform(0,1) (drawn with seed=42) gives marginal coverage >= 1-alpha.
- Regression nonconformity = |y - pred|. **OK** — standard absolute-residual score.
- Mondrian / group-conditional: per-group quantile via split_conformal_quantile when group has >=2 calibration points; group_validity tracked separately. **OK** — Mondrian conformal (group-conditional coverage) is correctly implemented as an independent per-group split-conformal quantile.
- alpha clipped to [0.001, 0.5]; requires >=5 calibration samples. **OK** (fail-closed).

## Coverage guarantee claims
- interpretability.conformal_explain (grep: lines 527-557) advertises coverage ">= 1-alpha" and only sets a finite "coverage_guarantee" when cp.finite_sample_valid_ is True; otherwise it is None. **OK** — the coverage claim is conditional on finite-sample validity, not overstated.
- models/time_series/deep_forecast.py sets "coverage_guaranteed": False and ml_forecast.py:141 says "heuristic bounds, not guaranteed-coverage intervals". **OK** — honest: heuristic forecast bounds are NOT labeled as conformal guarantees.

## Note on ml_forecast.py:123
- k = min(max(ceil((n_cal+1)*(1-alpha)), 1), n_cal) — same correct ceil((n+1)(1-alpha)) rank, clamped to [1, n_cal]. **OK** — consistent with robustness.split_conformal_quantile.

## Ordering
- Fit model on train -> compute calibration nonconformity scores on a HELD-OUT calibration set -> take order statistic. The model is fit BEFORE the calibration scores are computed (scores use the fitted model's predictions on data it did not train on). This is the correct split-conformal data flow; calibration is on held-out data, not training data. **OK** (no in-sample leakage into the quantile).

## Summary
- NO BUGs in the conformal implementation. It uses the authoritative finite-sample split-conformal quantile (Angelopoulos-Bates 2021) and the exact randomized APS score (Romano-Sesia-Candes 2020), supports Mondrian group-conditional coverage, and is honest about when coverage is/is not guaranteed. This is one of the most commonly-misimplemented methods and it is done correctly here.
