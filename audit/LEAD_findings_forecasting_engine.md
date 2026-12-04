# Lead Audit Findings — Forecasting Engine (forecasting/engine.py)

Auditor: lead. File head read (1-210) plus the conformal/interval/consumers cross-referenced. Verified against Diebold-Mariano (1995), Harvey-Leybourne-Newbold (1997), Newey-West (1987), Winkler, MASE (Hyndman-Robinson FPP3), split-conformal.

## _causal_impute_split (29-43)
- Trims leading training NaNs, forward-fills from the PAST only (ffill). Returns raw validation (no imputation of validation). **OK** — "zero look-ahead imputation": only past values are used to fill; validation gaps are NOT forward-filled from the future. Correct causal data flow.

## _forecast_metrics (46-79)
- rmse = sqrt(mean((yt-yp)^2)) — sqrt AFTER mean, correct order. mae, smape (via numeric_metrics, verified OK). MASE = mae / mean(|y_train[h:] - y_train[:-h]|) — the seasonal-naive MASE with the correct in-sample seasonal difference scale (Hyndman-Robinson FPP3 definition). **OK**. Guard scale>1e-9.
- Interval coverage = mean(yt in [lo,hi]) restricted to usable (finite, lo<=hi) points; reports n. **OK**.

## diebold_mariano_test (82-155) — the classic misimplemented test
- Loss differential d_t = e1^2 - e2^2 (squared) or |e1|-|e2| (abs). d_bar = mean(d). **OK**.
- Variance: gamma_0 = autocov(0)=dot(d_c,d_c)/n; gammas[k]=dot(d_c[k:],d_c[:-k])/n for k=1..h_eff-1; var_d = (gamma_0 + 2*sum(gammas))/n. **OK** — this is the HAC variance with h-1 autocovariances (the correct DM variance for h-step forecasts where only lags up to h-1 are nonzero under the null).
- Newey-West fallback: if truncated rectangular var_d<=0, uses Bartlett kernel weights (1 - k/h_eff) summing gammas — the Newey-West (1987) positive-semidefinite estimator. **OK** — correct PSD repair.
- HLN finite-sample correction: hln_num = max(n + 1 - 2*h_eff + h_eff(h_eff-1)/n, 1); dm_hln = dm_raw * sqrt(hln_num/n); p from t.sf(|dm_hln|, df=n-1) two-sided. **OK — CORRECT.** This is the EXACT Harvey, Leybourne & Newbold (1997) correction factor [(n + 1 - h + h(h-1)/n)/n]^(1/2) applied to the DM statistic and referred to Student-t_{n-1}. I verified two cases: h=3 -> n-5+6/n, h=4 -> n-7+12/n (matches HLN). This is one of the most commonly-misimplemented forecast tests and it is done correctly (the plain DM without HLN over-rejects for h>1).
- Constant-diff handling (111-130): gamma_0~0 -> if d_bar!=0 report "no estimable variance" + preferred model; else tie with p=1. **OK** fail-closed.
- preferred_model signed by d_bar sign (model_1 if d_bar<0 i.e. model1 lower loss). **OK**.

## _interval_scores (158-169) / Winkler
- interval score = (hi - lo) + (2/alpha)*(max(0,lo-actual) + max(0,actual-hi)). **OK** — this is the EXACT Winkler (1972) / pinball-based interval score (Gneiting-Raftery). Coverage hit = lo<=actual<=hi. Missing values preserved as NaN (not silently zeroed). **OK**.

## Rolling conformal widths _trailing_quantiles (192-210)
- Rolling window of past errors -> split_conformal_quantile(recent_errors, alpha) per lead. Gate (count+1)*(1-alpha)<=count detects when the finite-sample rank is not estimable (i.e. k>n), in which case the lead is "retained" rather than updated with a non-guaranteed width. **OK** — correctly refuses to emit a conformal width that would not carry the coverage guarantee, consistent with robustness.split_conformal_quantile.

## Summary
- NO BUGs. The Diebold-Mariano test correctly includes the Harvey-Leybourne-Newbold (1997) finite-sample correction + Newey-West PSD fallback (a frequent omission elsewhere). Winkler interval score, MASE (seasonal-naive), and the causal forward-fill-only imputation are all correct and leakage-safe. Interval widths use the exact finite-sample split-conformal quantile and decline to produce a non-guaranteed width when the calibration sample is too small.
