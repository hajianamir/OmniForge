# Part VIII — Reference Compendium

**Chapters 42–48**

This part collects the material an analyst returns to repeatedly: the complete method
reference, threshold compendium, glossary, troubleshooting guide, worked end-to-end examples,
and a practitioner's checklist library.

---

## Chapter 42 — Complete Method Reference

### 42.1 Statistical tests

| Test | Null hypothesis | Assumptions | Reports |
|---|---|---|---|
| Shapiro–Wilk | Sample is normal | Independent observations | $W$, $p$ |
| D'Agostino $K^2$ | Normality (skew + kurtosis) | $n \ge 20$ | $K^2$, $p$ |
| Anderson–Darling | Normality (tail-weighted) | — | $A^2$, critical values |
| Kolmogorov–Smirnov | Two samples share a CDF | Continuous | $D$, $p$ |
| Jarque–Bera | Normality | Large $n$ | $JB$, $p$ |
| Welch's $t$ | Equal means | Independent, unequal variances ok | $t$, $p$, CI |
| Paired $t$ | Zero mean difference | Paired, normal differences | $t$, $p$, CI |
| Mann–Whitney $U$ | Equal distributions | Independent, ordinal | $U$, $p$, location shift CI |
| Wilcoxon signed-rank | Symmetric differences | Paired, ordinal | $W$, $p$ |
| One-way ANOVA | Equal group means | Normal, equal variance | $F$, $p$ |
| Kruskal–Wallis | Equal distributions | Independent, ordinal | $H$, $p$ |
| Levene | Equal variances | Robust to non-normality | $W$, $p$ |
| Bartlett | Equal variances | Normal | $\chi^2$, $p$ |
| Fligner–Killeen | Equal variances | Any distribution | $\chi^2$, $p$ |
| $\chi^2$ independence | No association | Expected freq $\ge 5$ | $\chi^2$, $p$ |
| Fisher's exact | No association | Any counts | $p$ |
| McNemar | No change in paired binary | Paired binary | $\chi^2$, $p$ |
| Friedman | Equal ranks across conditions | Repeated ordinal | $\chi^2$, $F$, $p$ |
| ADF | Unit root (non-stationary) | Time series | statistic, $p$, critical values |
| Ljung–Box | No serial correlation | Time series | $Q$, $p$ |

### 42.2 Effect sizes

| Measure | Formula | Interpretation |
|---|---|---|
| Cohen's $d$ | $(\bar{x}_A - \bar{x}_B)/s_{\text{pooled}}$ | 0.2 / 0.5 / 0.8 |
| Hedges' $g$ | $d$ with small-sample correction | Same bands |
| Pearson $r$ | correlation | 0.1 / 0.3 / 0.5 |
| Cramér's $V$ | $\sqrt{\chi^2/(n \cdot \min(r-1,c-1))}$ | 0.1 / 0.3 / 0.5 |
| Odds ratio | $\frac{odds_1}{odds_2}$ | Distance from 1 |
| Cliff's $\delta$ | $P(X>Y) - P(X<Y)$ | $[-1, 1]$ |

### 42.3 Multiple-testing methods

| Method | Controls | Power | When |
|---|---|---|---|
| Bonferroni | FWER | Lowest | Few tests, confirmatory |
| Holm | FWER | Higher than Bonferroni | Confirmatory default |
| Hochberg | FWER | Slightly higher than Holm | Independent tests |
| Benjamini–Hochberg | FDR | Highest | Screening |
| Benjamini–Yekutieli | FDR | Lower than BH | Dependent tests |

### 42.4 Clustering metrics

| Metric | Direction | Formula |
|---|---|---|
| Silhouette | Higher | $s(i) = (b-a)/\max(a,b)$ |
| Davies–Bouldin | **Lower** | $\frac{1}{k}\sum_i \max_{j \ne i} \frac{\sigma_i + \sigma_j}{d(c_i,c_j)}$ |
| Calinski–Harabasz | Higher | $\frac{\mathrm{tr}(B_k)/(k-1)}{\mathrm{tr}(W_k)/(n-k)}$ |
| Inertia | Lower | $\sum_c \sum_{x \in C_c}\lVert x - \mu_c\rVert^2$ |
| Gap statistic | Max gap | $\mathbb{E}[\log W_k^{\text{ref}}] - \log W_k$ |

### 42.5 Classification metrics

| Metric | Formula | Best for |
|---|---|---|
| Accuracy | $(TP + TN)/N$ | Balanced classes |
| Precision | $TP/(TP + FP)$ | Cost of false positives |
| Recall | $TP/(TP + FN)$ | Cost of false negatives |
| F1 | $2PR/(P+R)$ | Balance |
| Weighted F1 | Support-weighted mean of per-class F1 | **Imbalanced default** |
| ROC AUC | Area under TPR–FPR | Ranking quality |
| PR AUC | Area under precision–recall | Imbalanced ranking |
| MCC | $\frac{TP \cdot TN - FP \cdot FN}{\sqrt{\cdot}}$ | All four quadrants in one number |

### 42.6 Regression metrics

| Metric | Formula | Note |
|---|---|---|
| RMSE | $\sqrt{\frac{1}{n}\sum(\hat{y}-y)^2}$ | Penalizes large errors |
| MAE | $\frac{1}{n}\sum\lvert \hat{y}-y \rvert$ | Robust |
| $R^2$ | $1 - \frac{\sum(\hat{y}-y)^2}{\sum(y-\bar{y})^2}$ | Share of variance explained |
| MAPE | $\frac{100}{n}\sum\lvert (y-\hat{y})/y \rvert$ | Undefined at $y = 0$ |
| sMAPE | symmetric MAPE | Bounded |
| Huber | quadratic near 0, linear in tails | Robust loss |

### 42.7 Forecast metrics

| Metric | Formula | Units |
|---|---|---|
| MASE | $\mathrm{MAE}/$naive MAE | Scale-free |
| sMAPE | symmetric percentage | % |
| WAPE | $\sum\lvert e \rvert / \sum\lvert y \rvert$ | % |
| Diebold–Mariano | loss differential test | $p$-value |
| Interval coverage | share of actuals inside the band | % |

---

## Chapter 43 — The Threshold Compendium

### 43.1 Data quality

| Metric | Acceptable | Investigate | Action |
|---|---|---|---|
| Missing rate per column | $< 5\%$ | $5$–$30\%$ | $> 50\%$ consider dropping |
| Duplicate row rate | $< 1\%$ | $1$–$5\%$ | $> 5\%$ data pipeline check |
| Constant columns | none | — | Drop |
| Identifier cardinality | Excluded | — | Never model |

### 43.2 Outlier detection

| Method | Threshold | Note |
|---|---|---|
| IQR fence | $1.5 \times$ IQR | Tukey's convention |
| Extreme IQR | $3.0 \times$ IQR | Likely true outliers |
| Z-score | $\lvert z \rvert > 3$ | Assumes normality |
| Modified Z (intake) | $\lvert M \rvert > 3.5$ | Robust; Iglewicz–Hoaglin |
| MAD (cleaning) | $t = 1.5$ default | Robust |
| Isolation forest | contamination param | Set from capacity |

### 43.3 Multicollinearity

| VIF | Reading |
|---|---|
| $1$ | No collinearity |
| $1$–$5$ | Low; acceptable |
| $5$–$10$ | Moderate; inspect |
| $\ge 10$ | Severe; act |

### 43.4 Clustering

| Metric | Good | Acceptable | Poor |
|---|---|---|---|
| Silhouette | $\ge 0.5$ | $0.25$–$0.5$ | $< 0.25$ |
| Davies–Bouldin | $< 1.0$ | $1.0$–$2.0$ | $> 2.0$ |
| Calinski–Harabasz | high | — | low |

### 43.5 Statistical significance

| $\alpha$ | Use |
|---|---|
| 0.10 | Exploratory |
| 0.05 | Standard |
| 0.01 | Confirmatory |
| 0.001 | Safety-critical |

### 43.6 Model performance

| Metric | Poor | Acceptable | Good |
|---|---|---|---|
| $R^2$ | $< 0.3$ | $0.3$–$0.7$ | $\ge 0.7$ |
| ROC AUC | $< 0.6$ | $0.6$–$0.8$ | $\ge 0.8$ |
| PR AUC (imbalanced) | $<$ base rate | — | $\gg$ base rate |
| C-index | $< 0.6$ | $0.6$–$0.75$ | $\ge 0.75$ |
| Surrogate fidelity $R^2$ | $< 0.8$ | $0.8$–$0.95$ | $\ge 0.95$ |

### 43.7 Fairness

| Metric | Threshold |
|---|---|
| Disparate impact | $\ge 0.80$ (enforced) |
| Demographic parity difference | $\le 0.10$ |
| Equalized odds difference | $\le 0.10$ |
| Covariate balance (SMD) | $< 0.10$ |

### 43.8 Drift

| PSI | Status |
|---|---|
| $< 0.10$ | Stable |
| $0.10$–$0.25$ | Warning |
| $\ge 0.25$ | Critical |

**Status can also be triggered by the KS test** at the warning level, even when PSI is low.

### 43.9 Supervisory control

| $\lvert z \rvert$ | Status |
|---|---|
| $< 2.0$ | Healthy |
| $2.0$–$3.0$ | Warning |
| $\ge 3.0$ | Critical alarm |

### 43.10 Calibration

| ECE | Reading |
|---|---|
| $< 0.02$ | Well calibrated |
| $0.02$–$0.05$ | Acceptable |
| $> 0.05$ | Miscalibrated; recalibrate |

### 43.11 Green-AI budgets

| Budget | Meaning |
|---|---|
| Carbon (g CO₂e) | Training emission ceiling |
| Latency (ms / 1000 rows) | Inference cost ceiling |

Both are hard constraints: a candidate exceeding either is rejected.

---

## Chapter 44 — Troubleshooting Guide

### 44.1 Data problems

| Symptom | Likely cause | Fix |
|---|---|---|
| All values NaN after load | Wrong delimiter or header row | Re-specify format |
| Numbers loaded as text | Locale decimal separator | Fix type inference |
| Mixed types in one column | Embedded units or currency symbols | Clean before load |
| Duplicate rows appear | Join fan-out | Deduplicate or fix the join |
| Column silently dropped | Above missingness threshold | Lower the threshold or fix data |
| Dates parsed as strings | Non-standard format | Specify the format |

### 44.2 Modeling problems

| Symptom | Likely cause | Fix |
|---|---|---|
| Train score high, holdout poor | Overfitting or leakage | Check Split Lock; regularize |
| All models score the same | Leakage of the target, or a degenerate feature | Inspect feature importance; check target encoding |
| Score worse than baseline | Broken feature or inverted target | Verify target definition |
| Every feature importance is tiny | Too many weak features | Reduce scope; select |
| Model ignores a known-important feature | Encoding or scaling problem | Inspect the transformed feature |
| High variance across CV folds | Small data or unstable model | More data, simpler model, or bagging |

### 44.3 Interpretation problems

| Symptom | Likely cause | Fix |
|---|---|---|
| SHAP values do not sum to the deviation | Estimate not converged | Increase sample size |
| All SHAP importances near zero | Correlated features splitting credit | Group features |
| PDP flat but feature matters | Effect cancels across rows | Read ICE curves |
| LIME fidelity $R^2$ low | Local surrogate does not fit | Do not quote the explanation |
| Counterfactual is physically impossible | No domain bounds set | Provide bounds |
| Global and local importance disagree | Interaction effects | Investigate interactions |

### 44.4 Fairness problems

| Symptom | Likely cause | Fix |
|---|---|---|
| DI below 0.80 | Genuine disparity or proxy feature | Investigate drivers; consider mitigation |
| Equalized odds is NaN | A group has no positives or negatives | Report as not-estimable, not zero |
| Mitigation did not help | Proxy features | Address proxies, not just the attribute |
| Metrics vary between runs | Small subgroup samples | Report confidence intervals |

### 44.5 Drift and monitoring problems

| Symptom | Likely cause | Fix |
|---|---|---|
| Drift flagged, accuracy unchanged | Harmless distribution shift | Monitor only |
| No drift, accuracy degraded | Concept drift | Check $P(Y\mid X)$, not just $P(X)$ |
| Retrain score looks perfect | Retrained on drifted data without re-locking the split | Re-lock and re-baseline |
| Root-cause confidence low everywhere | Weak attribution | Rank, then investigate top candidates |
| Alarm with no input explanation | Sensor fault or model breakdown | Check instrumentation |

### 44.6 Operational problems

| Symptom | Likely cause | Fix |
|---|---|---|
| Session lost after restart | Process-local state | Sticky routing |
| Job stuck in queued | No worker available | Check worker count and timeout |
| Job failed after a long wait | Worker timed out | Raise the timeout |
| Saved model will not load | Keys not carried over | Restore signing/encryption keys |
| Promotion blocked | Fairness gate | Attach current fairness evidence or document an override |
| Cache never hits | Non-deterministic step inputs | Make step inputs content-addressable |

---

## Chapter 45 — Glossary

| Term | Definition |
|---|---|
| **ATE / ATT / ATC** | Average treatment effect on all / treated / control |
| **AIPW** | Augmented inverse-probability weighting; doubly robust |
| **Baseline** | A simple reference model any candidate must beat |
| **Conformal prediction** | Distribution-free interval/set with finite-sample coverage |
| **Concept drift** | Change in $P(Y \mid X)$ |
| **Counterfactual** | Minimal input change that alters the prediction |
| **Covariate drift** | Change in $P(X)$ |
| **Cramér's V** | Association strength for two categorical variables |
| **EDF** | Effective degrees of freedom of a smoother |
| **FDR** | False discovery rate |
| **FWER** | Family-wise error rate |
| **GAM** | Generalized additive model |
| **IPW** | Inverse-probability weighting |
| **ICE** | Individual conditional expectation curve |
| **Leakage** | Information from the evaluation set entering training |
| **Ledoit–Wolf** | Covariance shrinkage estimator |
| **Lift** | Lift over the strongest baseline |
| **MASE** | Mean absolute scaled error |
| **MPC** | Model-predictive control |
| **PAVA** | Pool-adjacent-violators algorithm (isotonic regression) |
| **PDP** | Partial dependence plot |
| **PSI** | Population stability index |
| **PSM** | Propensity-score matching |
| **Q-Q plot** | Quantile-quantile plot |
| **Root cause** | Drifted feature with no drifted upstream ancestors |
| **RV** | Robustness value (Cinelli–Hazlett) |
| **SATE / PATE** | Sample / population average treatment effect |
| **SHAP** | SHapley Additive exPlanations |
| **sMAPE** | Symmetric mean absolute percentage error |
| **Split Lock** | Train-only fitting guarantee |
| **Stock–Yogo** | Weak-instrument critical values |
| **Symptom** | Drifted feature with drifted ancestors |
| **TDD** | Target downside deviation |
| **VIF** | Variance inflation factor |
| **WRAcc** | Weighted relative accuracy |

---

## Chapter 46 — Two Complete Worked Examples

### 46.1 Example A — Customer churn (classification)

**Objective.** Predict which subscribers will cancel next month.

**1. Data.** 18 months of subscriber records: plan, tenure, monthly charge, usage, support
contacts, payment failures. Target `churned`.

**2. Ingestion.** Intake grade B. Grade flags `customer_id` as an identifier (exclude) and
`cancellation_date` as possible leakage (**exclude** — it is only present for churners).

**3. Split Lock.** Stratified at 20%; churn is ~18% of rows.

**4. Cleaning.** Missing `usage` on 4% of rows — impute median with an indicator (missing
usage correlates with churn). Outliers on `monthly_charge` flagged, not removed.

**5. Features.** Ratio `usage / tenure`. Cyclic month encoding. Interaction
`contract_type × support_contacts`. Consensus selection retains 9 of 21.

**6. Diagnostics.** VIF max 3.1. Cohen's $d$ for contract type 0.71.

**7. Modeling.**

| Model | Weighted F1 | ROC AUC | Lift |
|---|---|---|---|
| Majority baseline | 0.498 | 0.500 | — |
| Logistic | 0.712 | 0.811 | $+0.214$ |
| Gradient boosting | 0.754 | 0.856 | $+0.256$ |
| Non-parametric GAM | 0.731 | 0.838 | $+0.233$ |

Paired bootstrap on the gradient-boosting lift: $[+0.239, +0.271]$. Lower bound well above
zero → **credible**.

**8. Responsible AI.** SHAP ranks `contract_type`, `payment_failures`, `usage/tenure` top.
Fairness audit across region: DI 0.94, CI $[0.88, 0.99]$ — passes. ECE 0.019 after
temperature scaling. Model card generated.

**9. Register.** Risk tier medium. Fairness evidence bound to artifact and holdout. Promote to
Production through the gate.

**10. Monitor.** Supervisory rules: sigma-Z 3.0, warning fraction 0.75. Drift on `usage`
appears at week 7 (PSI 0.19) with accuracy unchanged → monitor only.

### 46.2 Example B — Equipment remaining useful life (regression + survival)

**Objective.** Predict days to failure for industrial pumps.

**1. Data.** Sensor telemetry (vibration, temperature, pressure), maintenance log, failure
dates. Two targets: `failure` (event) and `days_to_failure` (duration).

**2. Split Lock.** **By machine**, not by row — otherwise the same pump's rows appear in both
train and holdout. This is the group-disjoint requirement and it is essential here.

**3. Cleaning.** Telemetry gaps filled by forward fill (ordered by timestamp) — never backward
fill, which leaks the future. Vibration outliers retained: high vibration *is* the signal.

**4. Features.** Rolling mean/std over trailing windows; a lag feature set; time-since-last-
maintenance.

**5. Diagnostics.** Ljung–Box highly significant → strong serial dependence. ADF non-significant
→ the series is non-stationary, as expected. Neither invalidates the modeling plan; both
explain why independent-observation assumptions would be wrong.

**6. Modeling.**

| Approach | Metric | Value |
|---|---|---|
| Regression (days to failure) | RMSE | 6.2 days |
| vs mean baseline | lift | $-11.8$ days RMSE |
| Gradient boosting | RMSE | 5.1 days |
| Survival (Cox) | C-index | 0.81 |
| Kaplan–Meier median | — | 214 days |

**7. Responsible AI.** Permutation importance: vibration RMS, temperature, time-since-
maintenance. The GAM's partial effect for temperature shows a threshold above 78 °C where risk
rises sharply — a deployable engineering rule.

**8. Twin control.** A digital twin of the pump drives the controllable parameters (flow,
cooling) to keep predicted RUL above a safety floor, with hard bounds on actuator travel.

**9. Supervisory.** Sigma-Z on the residual with a 3.0 critical limit. On breach, attribution
separates explained (temperature excursion) from unexplained residual (possible sensor fault).

**10. Register.** Risk tier high. Failure prediction drives maintenance scheduling — a wrong
prediction is costly in both directions.

---

## Chapter 47 — The Practitioner's Checklist Library

### 47.1 Before you model

| # | Check |
|---|---|
| 1 | Intake grade reviewed and triaged |
| 2 | Target defined precisely and unambiguously |
| 3 | Leakage-risk columns excluded |
| 4 | Identifiers excluded |
| 5 | Split Lock engaged |
| 6 | Group column set if rows cluster by unit |
| 7 | Temporal gap set for time series |
| 8 | Metric and success threshold defined in advance |
| 9 | Baselines specified |
| 10 | Fairness groups and protected attributes identified |

### 47.2 When evaluating a model

| # | Check |
|---|---|
| 1 | Holdout score reported, not CV |
| 2 | Lift over the **strongest** baseline |
| 3 | Bootstrap lower bound above zero |
| 4 | Metric appropriate to class balance |
| 5 | Errors examined, not just aggregates |
| 6 | Performance stable across subgroups |
| 7 | Calibration checked if probabilities are used |
| 8 | Explanation reviewed for plausibility |

### 47.3 Before you deploy

| # | Check |
|---|---|
| 1 | Fairness gate passed or override documented |
| 2 | Model card generated |
| 3 | Risk tier set |
| 4 | Monitoring thresholds defined |
| 5 | Rollback target identified |
| 6 | Scoring schema tested with edge cases |
| 7 | Invalid-input behavior verified (422, not silent zero) |
| 8 | Audit trail verified |

### 47.4 When monitoring in production

| # | Check |
|---|---|
| 1 | Drift detected and triaged |
| 2 | Root cause distinguished from symptom |
| 3 | Accuracy measured against actuals |
| 4 | Unexplained residual inspected on alarms |
| 5 | Fairness re-audited periodically |
| 6 | Retrain decision documented |
| 7 | Retrain performed with a re-locked split |
| 8 | New version promoted through the gate |

### 47.5 Before you report

| # | Check |
|---|---|
| 1 | Effect sizes reported, not only $p$-values |
| 2 | Multiple testing corrected |
| 3 | Exploratory findings labeled as such |
| 4 | Formulas included for auditable methods |
| 5 | Limitations stated |
| 6 | Uncertainty expressed as intervals |
| 7 | Excluded data documented |
| 8 | Model card referenced |

---

## Chapter 48 — Ethical and Professional Practice

### 48.1 The analyst's responsibilities

| Responsibility | In practice |
|---|---|
| **Honesty about uncertainty** | Report intervals, not point estimates alone |
| **Leakage discipline** | Assume leakage until proven absent |
| **Baseline honesty** | Report when a complex model fails to beat simple |
| **Fairness as a process** | Audit, document, re-audit — not a checkbox |
| **Interpretability where it matters** | Prefer explainable models for consequential decisions |
| **Data minimization** | Collect and use only what the task requires |
| **Reproducibility** | Fix seeds, record versions, log every step |
| **Error humility** | State what the model does not know |

### 48.2 When not to deploy a model

| Condition | Decision |
|---|---|
| Cannot beat the baseline credibly | Do not deploy |
| Fairness gate fails without justification | Do not deploy |
| Explains nothing about consequential decisions | Reconsider |
| Monitoring cannot detect failure | Do not deploy |
| Error cost is asymmetric and unknown | Do not deploy |
| The underlying process is changing faster than retraining | Do not deploy |

### 48.3 The limits of the tooling

| Limitation | Implication |
|---|---|
| PII detection is heuristic | It will miss PII in unexpected formats |
| Fairness is multi-defined and contestable | No single number settles it |
| Drift detection detects $P(X)$, not $P(Y\mid X)$ | Concept drift needs outcome feedback |
| Screening scores are heuristics | Never treat as probabilities |
| Simulation outputs are only as good as inputs | They quantify assumptions, not validate them |
| Surrogate formulas are approximations | Check fidelity before use |
| Heuristic confidence scores rank, not certify | Investigate top candidates |
| The registry stores absolute paths | Migration must preserve paths |

### 48.4 A closing note

The purpose of this platform is not to automate judgment but to **make judgment
auditable**. Every feature described in this book — the Split Lock, the mandatory baselines,
the bootstrap intervals, the fairness gate, the hash-chained audit log — exists to replace
"the model looked good" with a defensible chain of evidence. The tooling cannot decide what is
worth modeling, what counts as fair, or whether a result should be acted on. Those remain the
analyst's responsibility. What the tooling can do is make sure that when those judgments are
made, the reasoning behind them is visible, reproducible, and open to challenge.

---

*End of Part VIII and of the OmniForge reference.*
