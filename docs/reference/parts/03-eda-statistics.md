# Part III — Diagnostics, Exploratory Analysis & Hypothesis Testing

**Chapters 13–17**

Prediction is not the only analytic task. Before modeling, and after, the analyst needs to
know: *what assumptions can I rely on, what relationships exist, and are the effects I
observe real?* This part covers **Studio 03 — Universal Diagnostics & Baselines** and
**Studio 04 — EDA & Hypothesis Lab**. The emphasis throughout is on honest interpretation.

---

## Chapter 13 — The Discipline of Diagnostic Testing

### 13.1 Why diagnose before modeling

Modeling methods carry assumptions. Linear regression assumes residuals are
well-behaved; many hypothesis tests assume normality or equal variance; correlation
coefficients assume a monotone relationship. When an assumption is violated, the method
does not stop working — it keeps producing a number, and that number is quietly wrong.

Diagnostics exist to **catch the wrong tool before it is used**.

### 13.2 The three-tier workflow

| Tier | Question | Tools |
|---|---|---|
| **Assumption** | Can I use the parametric method? | Normality, homoscedasticity, autocorrelation, stationarity tests |
| **Relationship** | Is there a signal, and how big? | Correlation, effect size, hypothesis tests |
| **Risk** | How exposed is this data to extremes? | Tail risk, tail index, structural screening |

OmniForge runs these tiers together in Studio 03 and reports which tests were executed and
which were skipped, with reasons.

---

## Chapter 14 — Assumption Tests

### 14.1 Normality tests

| Test | Statistic | Note |
|---|---|---|
| **Shapiro–Wilk** | correlation-like of ordered sample vs normal order statistics | Most powerful for small samples |
| **D'Agostino $K^2$** | combines skewness and kurtosis | Uses both moments |
| **Anderson–Darling** | weighted integral of $|F_n - \Phi|$ | Weighted more heavily in the tails |
| **Kolmogorov–Smirnov** | $\sup_x \lvert F_n(x) - \Phi(x)\rvert$ | Conservative for estimated parameters |
| **Lilliefors** | KS with estimated parameters | Proper variant when parameters are estimated |
| **Jarque–Bera** | $\frac{n}{6}\bigl(S^2 + \tfrac{(K-3)^2}{4}\bigr)$ | Chi-square-based on skewness and excess kurtosis |

**A caution that matters.** These tests are **sensitive to sample size**. With $n$ in the
thousands, a tiny, practically irrelevant deviation from normality produces a significant
$p$-value. With $n$ under fifty, even large deviations may not be detected. Always pair the
$p$-value with a histogram or Q-Q plot and with skewness/kurtosis statistics.

### 14.2 Stationarity

The **Augmented Dickey–Fuller (ADF)** test examines the null hypothesis of a unit root:

$$
\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{k=1}^{p} \delta_k \Delta y_{t-k} + \varepsilon_t
$$

A unit root implies non-stationarity; rejecting the null implies stationarity. ADF reports
both the test statistic and a critical value; OmniForge also reports the backend used,
which matters because the fallback statistic uses a table approximation.

**Interpretation.** Non-rejection does **not** establish non-stationarity — low power is
common. The correct response to a non-significant ADF is to look at the series, not to
immediately difference it. Over-differencing introduces spurious autocorrelation.

### 14.3 Autocorrelation — Ljung–Box

The Ljung–Box test examines whether the first $h$ autocorrelations are jointly zero:

$$
Q(h) = n(n+2) \sum_{k=1}^{h} \frac{\hat{\rho}_k^2}{n - k}
$$

A significant $Q$ indicates serial dependence. This is essential before fitting a model that
assumes independent errors, and it is the natural complement to ADF in time-series work.

### 14.4 Multicollinearity — VIF and tolerance

The Variance Inflation Factor measures how much a predictor's coefficient variance is
inflated by its correlation with the others:

$$
\mathrm{VIF}_j = \frac{1}{1 - R_j^2},
\qquad
\text{tolerance}_j = 1 - R_j^2
$$

where $R_j^2$ is the $R^2$ from regressing predictor $j$ on all the others.

| VIF | Interpretation |
|---|---|
| $< 5$ | Generally acceptable |
| $5$–$10$ | Moderate; investigate |
| $\ge 10$ | Severe; the coefficient is essentially unidentified |

**What VIF cannot tell you.** VIF detects linear dependence only. It says nothing about a
predictor's relationship with the target, and it can be large for a predictor that is
nevertheless useful. Collinearity harms *interpretation* of coefficients more than it harms
*prediction*.

### 14.5 Structural screening score

Studio 03 includes a **structural screening score** — a single number intended to flag
datasets that need extra care. It is important to understand exactly what it is:

> **The screening score is an uncalibrated heuristic.** It is **not** a probability, and it
> is not a validated threshold for any decision. Its capped contributions come from missing
> rates, duplicate rates, outlier percentages, maximum VIF and the rows-to-columns ratio,
> with fixed caps on each component. The bands it reports are used only to organize
> review.

Do not quote this score to a stakeholder as a probability of anything. It is a
triage device.

---

## Chapter 15 — Correlation and Effect Size

### 15.1 The correlation coefficients

| Coefficient | Measures | Robustness |
|---|---|---|
| **Pearson $r$** | Linear association | Sensitive to outliers; assumes linear monotone relation |
| **Spearman $\rho$** | Rank-order (monotone) association | Robust to outliers and nonlinearity |
| **Kendall $\tau$** | Concordant/discordant pair proportion | Robust; preferred for small samples with ties |
| **Distance correlation** | Any dependence, including nonlinear | Zero only under full independence |

Pearson is

$$
r = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_i (x_i - \bar{x})^2 \sum_i (y_i - \bar{y})^2}}
$$

**Distance correlation is the only one here that is zero precisely when the variables are
independent.** Pearson and Spearman can both be zero for variables with a strong nonlinear
relationship (a U-shape gives $r = 0$).

### 15.2 Cramér's V — and its correction caveat

For two categorical variables, Cramér's V is computed from the Pearson chi-square:

$$
V = \sqrt{\frac{\chi^2}{n \min(r - 1, c - 1)}}
$$

OmniForge uses the **uncorrected** Pearson $\chi^2$ statistic for V — not Yates'
continuity correction, and not the Bergsma bias correction. This means:

- $V$ is directly comparable only across tables of the **same shape**.
- Stacked composition charts may bin or pool levels, so a chart $V$ and a ledger $V$ computed
  on differently-pooled tables are **not** the same number and must not be compared.
- The separate $p$-value shown alongside may use Yates correction for $2 \times 2$ tables,
  while the ledger uses Fisher's exact test for sparse $2 \times 2$ tables.

### 15.3 Cohen's $d$ — the effect size that matters

A $p$-value answers "is there an effect?" It says nothing about **size**. Cohen's $d$
standardizes the mean difference by the pooled standard deviation:

$$
d = \frac{\bar{x}_A - \bar{x}_B}{s_{\text{pooled}}},
\qquad
s_{\text{pooled}} = \sqrt{\frac{(n_A - 1)s_A^2 + (n_B - 1)s_B^2}{n_A + n_B - 2}}
$$

| $\lvert d \rvert$ | Conventional reading |
|---|---|
| $≈ 0.2$ | Small |
| $≈ 0.5$ | Medium |
| $≥ 0.8$ | Large |

**The single most useful habit in this chapter.** Report the effect size first, then the
$p$-value. A statistically significant $d = 0.05$ with $n = 100{,}000$ is real but
worthless. A $d = 1.5$ with $n = 20$ and $p = 0.09$ may be the most important finding in the
study.

---

## Chapter 16 — Hypothesis Testing

### 16.1 The test families

Studio 04 implements the standard families and selects the appropriate non-parametric
alternative:

| Family | Parametric test | Non-parametric alternative |
|---|---|---|
| One-sample normality | Shapiro–Wilk | Anderson–Darling, D'Agostino $K^2$ |
| Two independent groups | Welch's $t$-test | Mann–Whitney $U$ |
| Paired samples | Paired $t$-test | Wilcoxon signed-rank |
| Many groups | One-way ANOVA | Kruskal–Wallis |
| Variance equality | Levene, Bartlett | Fligner–Killeen |
| Goodness of fit | $\chi^2$ | — |
| Independence | $\chi^2$ | Fisher's exact |
| Association | Pearson $r$ | Spearman $\rho$, Kendall $\tau$ |
| Change over two states | — | McNemar |
| Repeated ranks | — | Friedman + Nemenyi post-hoc |

### 16.2 Welch's $t$-test

$$
t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\dfrac{s_1^2}{n_1} + \dfrac{s_2^2}{n_2}}}
$$

Welch's test does **not** assume equal variances, which makes it the sensible default over
Student's $t$-test.

### 16.3 The Mann–Whitney interval — read it carefully

When the non-parametric alternative runs, OmniForge reports a two-sided **Moses normal-rank
confidence interval** for an additive location shift. Two caveats are load-bearing:

1. The interval is reported **even when a one-sided $p$-value was requested**.
2. The cutoffs are normal approximations **without tie adjustment**.

The selected order statistics and the Hodges–Lehmann estimate use all finite observations,
and the response identifies the method used in `details.ci_method`. If the distribution
change is not a common location shift — for example if the groups differ in spread or shape
rather than location — the interval does **not** describe "the difference in medians".

### 16.4 Multiple-testing correction

Testing many hypotheses simultaneously guarantees false positives. With $m$ independent
tests at level $\alpha$, the probability of at least one false positive is
$1 - (1 - \alpha)^m$ — for $m = 100$ and $\alpha = 0.05$, that is $99.4\%$.

| Method | Controls | Strength |
|---|---|---|
| **Bonferroni** | Family-wise error rate | $p_i^{\text{adj}} = \min(1, m p_i)$; most conservative |
| **Holm** | Family-wise error rate | Step-down; uniformly more powerful than Bonferroni |
| **Benjamini–Hochberg** | False discovery rate | Controls the proportion of false discoveries |

**Holm (step-down).** Sort $p$-values ascending and enforce

$$
p_{(i)}^{\text{adj}} = \min\!\left(1, \max_{j \le i} \bigl[ (m - j + 1)\, p_{(j)} \bigr]\right)
$$

**Benjamini–Hochberg (step-up).** Process in descending order with a running minimum:

$$
p_{(i)}^{\text{adj}} = \min_{j \ge i}\!\left(1,\; p_{(j)}\, \frac{m}{j}\right)
$$

**Which to choose.** If a false positive is expensive (a safety claim, a regulatory filing),
control the family-wise rate with **Holm**. If you are screening many features and can
tolerate some false leads, **Benjamini–Hochberg** is more appropriate and more powerful.

### 16.5 The EDA battery is exploratory

Studio 04 runs a battery of tests over the same observations. That sharing means the
**Benjamini–Hochberg adjusted results must be read as exploratory**: the battery has not
been pre-specified, and its dependence structure has not been established. The honest
path for a confirmatory claim is:

1. Specify the hypothesis and the test **before** looking at the data.
2. Run that single test on independent data.
3. Report the effect size and its interval.

Studio 03 offers a Bonferroni correction separately for confirmatory use.

### 16.6 Power and sample size

A test with low power can miss a real effect. For a two-sample comparison at effect size
$d$, the approximate per-group sample size is

$$
n = \frac{2\,(z_{1 - \alpha/2} + z_{1 - \beta})^2}{d^2}
$$

For 80% power and $\alpha = 0.05$, $z_{1-\alpha/2} \approx 1.96$ and
$z_{1-\beta} \approx 0.84$, giving $n \approx 16 / d^2$. A small effect ($d = 0.2$)
requires about **400 per group**. This is why underpowered studies produce noisy,
irreproducible results.

---

## Chapter 17 — Tail Risk

### 17.1 Value at Risk and Expected Shortfall

For a loss distribution, **Value at Risk** at confidence level $\alpha$ is the quantile:

$$
\mathrm{VaR}_\alpha = -Q_\alpha(r)
$$

and **Expected Shortfall** (conditional VaR) is the mean loss beyond that quantile:

$$
\mathrm{ES}_\alpha = -\mathbb{E}\bigl[r \mid r \le -\mathrm{VaR}_\alpha\bigr]
$$

**Why Expected Shortfall is preferred.** VaR says nothing about how bad a breach is. Two
portfolios can have identical VaR and wildly different tail losses. ES is coherent — it is
subadditive — while VaR is not.

### 17.2 Risk-adjusted performance

OmniForge computes risk-adjusted metrics with a specific and deliberate definition of
downside risk. The **Target Downside Deviation** divides by the **full** number of
observations, not just the losing periods:

$$
\mathrm{TDD} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \min(0,\, r_i - r_{\text{MAR}})^2}
$$

This matters. Dividing by the count of losing periods instead inflates the Sortino ratio,
because it ignores the periods at exactly the target return. Using $N$ is the correct,
conservative convention.

The **Sortino ratio** is then

$$
\mathrm{Sortino} = \frac{\bar{r} - r_{\text{MAR}}}{\mathrm{TDD}}
$$

and the **Sharpe ratio** uses total volatility:

$$
\mathrm{Sharpe} = \frac{\bar{r} - r_f}{\sigma_r}
$$

### 17.3 Drawdown and Calmar

**Maximum drawdown** is the largest peak-to-trough decline:

$$
\mathrm{MDD} = \min_{t} \frac{W_t - \max_{s \le t} W_s}{\max_{s \le t} W_s}
$$

The **Calmar ratio** relates return to that worst loss:

$$
\mathrm{Calmar} = \frac{\mathrm{CAGR}}{\lvert \mathrm{MDD} \rvert}
$$

**CAGR** is the constant annual rate that produces the observed final value:

$$
\mathrm{CAGR} = \left( \frac{W_{\text{final}}}{W_{\text{initial}}} \right)^{1/T} - 1
$$

### 17.4 Reading tail metrics honestly

| Caution | Why |
|---|---|
| VaR is not a worst case | It is a quantile; losses beyond it are unbounded |
| Parametric VaR assumes a distribution | Fat tails break it; prefer historical or simulated |
| Sharpe assumes normal-ish returns | Use Sortino or ES for skewed strategies |
| Annualization by $\sqrt{252}$ | Assumes iid returns; serial correlation invalidates it |
| A single bad period dominates MDD | Check the drawdown duration, not just the depth |

The annualization factor $\sqrt{252}$ for daily equity data assumes returns are independent
and identically distributed. With volatility clustering — the norm in financial data — true
annualized volatility is higher, so a Sharpe ratio computed this way is optimistic.

---

*End of Part III. Part IV covers feature engineering, selection and predictive modeling.*
---

## Appendix to Part III — Choosing the Right Test

### A.1 A complete test-selection table

**Comparing means**

| Design | Independent | Paired |
|---|---|---|
| Two groups, normal | Welch's $t$-test | Paired $t$-test |
| Two groups, non-normal | Mann–Whitney $U$ | Wilcoxon signed-rank |
| $k \ge 3$ groups, normal | One-way ANOVA | Repeated-measures ANOVA |
| $k \ge 3$ groups, non-normal | Kruskal–Wallis | Friedman |
| Two groups, binary outcome | $\chi^2$ | McNemar |
| Two groups, small counts | Fisher's exact | — |

**Testing distributions**

| Question | Test |
|---|---|
| Is this sample normal? | Shapiro–Wilk (small $n$), D'Agostino $K^2$, Jarque–Bera |
| Do two samples share a distribution? | Kolmogorov–Smirnov |
| Is this series stationary? | Augmented Dickey–Fuller |
| Is there serial dependence? | Ljung–Box |
| Do variances differ? | Levene (robust), Bartlett (normal), Fligner–Killeen (any) |

### A.2 Why Welch is the default

Student's $t$-test assumes equal variances. That assumption is rarely justified and, when
violated, biases the test. Welch's $t$-test drops it and remains nearly as powerful when
variances genuinely are equal. There is no good reason to prefer Student's test in practice.

### A.3 Parametric versus non-parametric

| Consideration | Parametric | Non-parametric |
|---|---|---|
| Power (if assumptions hold) | Higher | Lower |
| Power (if assumptions violated) | Can be badly wrong | Robust |
| Assumption checking required | Yes | No |
| Effect-size interpretability | Direct (mean difference) | Requires re-expression |

The honest rule: **check the assumptions, then choose.** Using a non-parametric test without
checking is not safer; it simply trades one risk for another (lower power).

### A.4 The relationship test flowchart

1. **Both numeric?** Pearson if linear, Spearman if monotone, distance correlation if any
   dependence.
2. **One numeric, one binary group?** That is a two-group mean comparison.
3. **Both categorical?** Cramér's V with $\chi^2$, or Fisher's exact for sparse $2 \times 2$.
4. **One categorical, one numeric?** ANOVA / Kruskal–Wallis.

---

## Appendix to Part III — Interpretation Discipline

### A.5 The four questions to ask of any $p$-value

| Question | Why |
|---|---|
| What is the effect size? | Significance without magnitude is useless |
| How large is the sample? | Large $n$ makes trivial effects "significant" |
| How many tests were run? | Multiple testing inflates false positives |
| Was the hypothesis pre-specified? | Post-hoc findings are exploratory |

### A.6 Confidence intervals over $p$-values

A confidence interval is strictly more informative than a $p$-value: it reports the range of
plausible effect sizes. A $p = 0.04$ with a 95% CI of $[0.001, 2.3]$ is far less informative
than $p = 0.30$ with a CI of $[0.45, 0.49]$ — the second excludes zero precisely and tells
you the effect is real and small, while the first tells you almost nothing.

OmniForge reports intervals where the holdout design supports them, and honestly reports
their absence when it does not.

### A.7 Statistical vs practical significance

| Finding | Statistical | Practical |
|---|---|---|
| $p = 0.001$, $d = 0.03$, $n = 200{,}000$ | Yes | **No** |
| $p = 0.08$, $d = 0.9$, $n = 25$ | No | Possibly |
| $p = 0.01$, $d = 0.8$, $n = 60$ | Yes | Yes |

Only the third is unambiguously worth acting on.

### A.8 Common interpretive errors

| Error | Description | Correction |
|---|---|---|
| "Accept the null" | Absence of significance is not evidence of no effect | Say "failed to reject"; report power |
| "$p$ is the probability the hypothesis is true" | $p$ conditions on the null | It is $P(\text{data} \mid H_0)$, not $P(H_0 \mid \text{data})$ |
| "A significant result means causation" | Tests measure association | Only a causal design licenses causation |
| "Non-significant means no difference" | Low power | Report the CI; it may include large effects |
| Ignoring effect direction | One-sided tests | Check the sign is plausible |

### A.9 Data snooping

Every exploratory view of the data consumes degrees of freedom and inflates false positives.
The honest response is not to stop exploring — it is to **label the exploration as such**, and
to confirm any hypothesis generated during exploration on **independent** data.

OmniForge enforces this distinction by separating the exploratory EDA battery (which uses a
shared sample and reports adjusted $p$-values as exploratory) from the confirmatory path in
Studio 03, which offers Bonferroni correction for a pre-specified family.

### A.10 Power analysis before, not after

Compute the required sample size **before** collecting data. A post-hoc power calculation
using the observed effect is circular: if the result was non-significant, the observed effect
was small, so post-hoc power will be low — the calculation tells you nothing new.

---

## Appendix to Part III — Tail Risk Case Study

### A.11 Comparing two strategies

**Situation.** Two trading strategies with identical mean return and identical volatility.
Do they have the same risk?

**Data.** Strategy A's worst day loses 3%. Strategy B's worst day loses 12%, occurring once
per quarter.

**Analysis.** Sharpe and Sortino are identical — they summarize the *center* of the
distribution. Only tail metrics reveal the difference:

| Metric | Strategy A | Strategy B |
|---|---|---|
| VaR (95%) | $-0.021$ | $-0.058$ |
| Expected shortfall (95%) | $-0.030$ | $-0.089$ |
| Max drawdown | $-0.09$ | $-0.34$ |
| Calmar | $2.4$ | $0.6$ |

**Conclusion.** Expected shortfall is the decisive metric here. It reports the **mean loss in
the tail**, not just the threshold. A fund that reports only VaR can hide a strategy that
occasionally loses four times the VaR amount. This is the entire reason Basel introduced
expected shortfall.

### A.12 Why Sortino's denominator matters numerically

Two conventions exist for the Sortino denominator:

$$
\mathrm{TDD}_{\text{full}} = \sqrt{\frac{1}{N}\sum \min(0, r_i - r_{\mathrm{MAR}})^2}
\qquad
\mathrm{TDD}_{\text{losing}} = \sqrt{\frac{1}{N_{\text{loss}}}\sum \min(0, r_i - r_{\mathrm{MAR}})^2}
$$

OmniForge uses the **full-count** denominator. Consider $N = 100$ with 20 losing periods,
each at $-2\%$:

- Full-count: $\sqrt{20/100 \times 0.0004} = 0.00283$
- Losing-only: $\sqrt{20/20 \times 0.0004} = 0.02000$

The losing-only convention produces a denominator roughly $\sqrt{N/N_{\text{loss}}}$ times
larger, and therefore a Sortino ratio roughly $7$ times smaller — a **massive** difference
from the same data. The full-count convention is the one recommended by the original
literature, and mixing the two makes ratios incomparable.

### A.13 Annualization and its hidden assumption

$$
\mathrm{Sharpe}_{\text{annual}} = \mathrm{Sharpe}_{\text{period}} \times \sqrt{p_y}
$$

This assumes returns are **independent**. With volatility clustering — where volatility
correlates with itself across periods, which is near-universal in financial data — the true
annualized volatility is higher than $\sigma \sqrt{p_y}$, so the reported annualized Sharpe
is **optimistic**. The error grows with clustering strength.

---

## Appendix to Part III — Report Reading Guide

### A.14 What to check first in a diagnostics report

| Priority | Section | Red flags |
|---|---|---|
| 1 | Normality | $n$ large with significance; histogram/QQ disagree with test |
| 2 | VIF | Any value above 10; a cluster of values above 5 |
| 3 | ADF / Ljung-Box | Serial dependence in a series that will feed a model assuming independence |
| 4 | Effect sizes | No effect size reported at all |
| 5 | Test family | Bonferroni on a screening study (too conservative) or nothing on a confirmatory one |
| 6 | Power | Underpowered comparison reported as "no effect" |

### A.15 When diagnostics and models disagree

A frequent and healthy situation: the diagnostics say residuals are non-normal, but the model
predicts well out of sample. This is common and **does not invalidate the model**. Diagnostics
protect *inference* — coefficient tests and confidence intervals. Prediction accuracy is a
separate property. The rule is:

- **For prediction**: trust the held-out score.
- **For inference about coefficients**: fix the diagnostics.
- **Never**: report coefficient confidence intervals from a model whose diagnostic
  assumptions are violated.
