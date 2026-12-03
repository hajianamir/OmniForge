# Part VI — Decision Intelligence: Forecasting, Causal Inference, Optimization & Simulation

**Chapters 29–33**

Prediction answers "what will happen?" Decision intelligence answers the harder questions:
*what would happen if we acted? and what should we do?* This part covers **Studio 08 —
Forecasting & Decision** and **Studio 09 — Specialized AI**, including the closed-loop
digital twin control capability.

---

## Chapter 29 — Forecasting

### 29.1 The tournament design

No single forecasting method dominates. OmniForge therefore runs a **tournament**: it fits a
family of forecasters on the history and compares them on held-out observations, then
selects a champion. The families are:

| Family | Members |
|---|---|
| **Statistical** | Exponential smoothing (Holt-Winters), ARIMA, Theta, Fourier-Prophet |
| **Machine learning** | Gradient boosting / random forest on lag features |
| **Deep** | N-BEATS, TFT, PatchTST, LSTM |
| **Hierarchical** | Reconciliation across aggregation levels |
| **Foundation** | Probabilistic pre-trained forecasters (when available) |

### 29.2 Forecast metrics

| Metric | Definition | Note |
|---|---|---|
| **RMSE** | $\sqrt{\frac{1}{n}\sum(\hat{y}_t - y_t)^2}$ | Penalizes large errors; target units |
| **MAE** | $\frac{1}{n}\sum\lvert\hat{y}_t - y_t\rvert$ | Robust; target units |
| **sMAPE** | symmetric mean absolute percentage error | Bounded; scale-free |
| **MASE** | $\dfrac{\mathrm{MAE}}{\frac{1}{n-m}\sum\lvert y_t - y_{t-m}\rvert}$ | Compares to a seasonal-naive benchmark |

**MASE is the metric to prefer for comparability.** It divides the model's error by the
error of the naive seasonal forecast. MASE below 1 means the model beats the
seasonal-naive baseline; MASE above 1 means it loses to the simplest possible method.

### 29.3 Diebold–Mariano test

Comparing two forecasters by mean error can be misleading when differences are small.
The Diebold–Mariano test evaluates the loss differential:

$$
d_t = \ell(e_{1,t}) - \ell(e_{2,t})
$$

and tests whether the mean differential is zero, using a heteroskedasticity- and
autocorrelation-consistent variance. OmniForge uses the Harvey–Leybourne–Newbold small-sample
correction, with a truncation lag equal to the forecast horizon:

$$
\widehat{\mathrm{Var}}(\bar{d}) = \frac{\hat{\gamma}_0 + 2\sum_{k=1}^{h-1}\hat{\gamma}_k}{n}
$$

A significant test means one forecaster's loss is genuinely lower, not merely luckier on the
sample.

### 29.4 Interval calibration

Point forecasts are not enough for planning; planners need intervals. Naive intervals from
a statistical model are often wrong for a new horizon. OmniForge therefore calibrates
intervals from **rolling origins**:

1. Select multiple historical cut points.
2. Refit the champion on history up to each cut point.
3. Record the absolute errors by forecast lead.
4. Set the interval half-width per lead from the observed error quantile.

**The surcharge this creates.** For a 95% interval, a quantile estimate needs a minimum
number of observations; the platform requires **at least 19 usable error observations per
lead**. Each evaluation window costs another full forecast horizon of history. This is why
calibrated forecasting needs substantially more data than point forecasting.

**What calibration does not promise.** Measured coverage describes *those historical
dates*. Under drift, coverage changes. The report states observed coverage, not a guarantee.

### 29.5 Native ML bands are heuristic

For the recursive machine-learning forecasters, the platform computes bands by scaling the
one-step residual width:

$$
\sigma_k \approx \sigma_{\text{one-step}} \cdot \min(\sqrt{k}, 3)
$$

These are **heuristic**, not split-conformal. They widen with the horizon and are capped to
avoid absurd widths. Treat them as display guidance, not as statistically valid intervals.

### 29.6 The rolling-versus-fixed comparison

OmniForge can compare fixed calibration widths against rolling widths retrospectively.
Rolling widths use only completed windows and a trailing window of the original calibration
length, so the comparison is honest — the current window's outcomes are not used to set its
own width. The returned forecast continues to use the fixed calibration; the comparison is
diagnostic.

---

## Chapter 30 — Causal Inference

### 30.1 Correlation, prediction, causation

A predictive model exploits association. A causal model answers a counterfactual: *what would
the outcome have been under a different treatment?* The two questions require different
methods and different assumptions, and no amount of predictive accuracy substitutes for a
causal design.

### 30.2 The estimands

| Estimand | Question |
|---|---|
| **ATE** | Average effect across the whole population |
| **ATT** | Average effect on those actually treated |
| **ATC** | Average effect on those not treated |
| **CATE** | Effect conditioned on covariates (heterogeneity) |

### 30.3 The estimators

| Method | Idea | Key assumption |
|---|---|---|
| **IPW** | Weight treated/control by inverse propensity | Positivity, correct propensity model |
| **AIPW** | Combine outcome model + propensity; doubly robust | One of the two models correct |
| **PSM** | Match treated to similar controls | No unmeasured confounding; overlap |
| **DML** | Partial out nuisance functions, estimate on residuals | Neyman orthogonality |
| **IV-2SLS** | Use an instrument that affects treatment but not outcome directly | Exclusion restriction, relevance |
| **DiD** | Compare change in treated vs change in control | Parallel trends |
| **Meta-learners** | Combine models to estimate CATE | Same as underlying nuisance models |

### 30.4 AIPW — why "doubly robust" matters

The augmented inverse-probability-weighted estimator is

$$
\hat{\tau}_{\mathrm{AIPW}} = \frac{1}{n}\sum_i \Bigl[
\hat{\mu}_1(X_i) - \hat{\mu}_0(X_i)
+ \frac{T_i\,(Y_i - \hat{\mu}_1(X_i))}{\hat{e}(X_i)}
- \frac{(1 - T_i)(Y_i - \hat{\mu}_0(X_i))}{1 - \hat{e}(X_i)}
\Bigr]
$$

It combines a regression adjustment with a propensity weighting. If **either** the outcome
model or the propensity model is correct, the estimate is consistent. This is the doubly
robust property, and it is the reason AIPW is the platform's default.

Its standard error comes from the efficient influence function:

$$
\widehat{\mathrm{SE}} = \frac{\operatorname{sd}(\psi_i)}{\sqrt{n}}
$$

Propensity scores are clipped to a safe range. Clipping **caps** extreme weights; it does
not drop rows. The platform reports what share of scores were clipped, because heavy clipping
signals a positivity problem.

### 30.5 PSM and its conservative variance

Propensity-score matching pairs each treated unit with a similar control. OmniForge uses
one-nearest-neighbor matching in both directions and reports ATT and ATC.

**The variance convention.** The reported standard error uses the
**maximum** of the population and sample-average treatment effects' variance floors:

$$
\widehat{\mathrm{SE}} = \sqrt{\max(V_{\mathrm{PATE}},\, V_{\mathrm{SATE}},\, 0)}
$$

This is deliberately conservative, and it deliberately omits the Abadie–Imbens estimated-
propensity correction. In the audited simulation the resulting interval had coverage near
98.5% for a nominal 95% interval — conservative, not exact. Coverage is not guaranteed.

### 30.6 Instrumental variables

IV-2SLS requires an instrument $Z$ that predicts treatment $T$ but affects outcome $Y$ only
through $T$. The platform reports first-stage strength:

$$
F_{\text{first stage}} = \frac{(RSS_{\text{restricted}} - RSS_{\text{full}})/1}{RSS_{\text{full}}/(n - k)}
$$

A partial $F$ below **16.38** — the Stock–Yogo 10% maximal-Wald-size critical value for
**1 endogenous regressor and 1 excluded instrument** — triggers a **weak-instrument warning**. A weak instrument produces biased estimates with
misleadingly narrow intervals; the warning is a substantive red flag, not a formality.

### 30.7 Difference-in-differences

The two-period, two-group estimate is the difference of differences:

$$
\hat{\tau}_{\mathrm{DiD}} = \bigl(\bar{y}^{\text{post}}_{\text{treated}} - \bar{y}^{\text{pre}}_{\text{treated}}\bigr)
- \bigl(\bar{y}^{\text{post}}_{\text{control}} - \bar{y}^{\text{pre}}_{\text{control}}\bigr)
$$

The identifying assumption is **parallel trends**: absent treatment, the groups would have
moved in parallel. This is untestable; pre-trend checks are evidence, not proof.

The **clustered** variant is for studies where treatment is assigned at cluster level, with a
cluster-robust standard error. When there are too few clusters, the platform reports that
clustered uncertainty cannot be estimated rather than producing an unreliable number.

### 30.8 Sensitivity to unmeasured confounding

Every observational estimate could be wrong because of a confounder that was not measured.
The Cinelli–Hazlett approach quantifies how strong that confounder would have to be to
change the conclusion. From the estimate's $t$-statistic and degrees of freedom:

$$
f_y = \frac{t}{\sqrt{\mathrm{dof}}},
\qquad
f_q = q \, f_y
$$

$$
RV_q = \frac{1}{2}\Bigl(\sqrt{f_q^4 + 4 f_q^2} - f_q^2\Bigr)
$$

$RV_q$ is the minimum partial $R^2$ that an unmeasured confounder must share with **both**
treatment and outcome to reduce the point estimate by a fraction $q$. The
**statistical-significance version** subtracts the critical value:

$$
f_{q,\alpha} = \max\!\left(0,\; f_q - \frac{t_{1-\alpha/2,\,\mathrm{dof}}}{\sqrt{\mathrm{dof}}}\right),
\qquad
RV_{q,\alpha} = \frac{1}{2}\Bigl(\sqrt{f_{q,\alpha}^4 + 4 f_{q,\alpha}^2} - f_{q,\alpha}^2\Bigr)
$$

**How to read it.** If $RV_{q,\alpha}$ is large (the platform uses $\ge 0.05$ as the
"robust to moderate confounding" marker), the effect would survive a fairly strong
unmeasured confounder. If it is tiny, a weak unmeasured confounder could explain it away —
and the estimate should not carry a causal claim.

### 30.9 Refutations are not hypothesis tests

OmniForge runs placebo and sensitivity refutations:

- **Placebo treatment** — replace treatment with a permutation and check the effect vanishes.
- **Random common cause** — add a random covariate and check the estimate is stable.
- **Subset** — refit on a random subset and check stability.

Each uses a tolerance based on either a relative fraction of the fitted effect or a multiple
of its standard error. These are **heuristic sensitivity checks, not formal tests**, and the
returned tolerance and its basis are exposed so the decision rule is inspectable.

### 30.10 Covariate balance

A causal estimate is only credible if treated and control units were comparable after
adjustment. The standardized mean difference is

$$
\mathrm{SMD} = \frac{\lvert \bar{x}_1 - \bar{x}_0 \rvert}{\sqrt{\tfrac{1}{2}(v_1 + v_0)}}
$$

Balance is conventionally declared at $\max \mathrm{SMD} < 0.10$. Reporting balance per
covariate is more informative than a single yes/no flag.

---

## Chapter 31 — Optimization

### 31.1 Markowitz portfolio optimization

The classic mean–variance problem allocates weights to maximize risk-adjusted return:

$$
\min_w \; -\Bigl( w^{\top}\mu - \frac{\gamma}{2}\, w^{\top}\Sigma\, w \Bigr)
\quad \text{subject to} \quad
\mathbf{1}^{\top} w = 1, \quad w_{\min} \le w \le w_{\max}
$$

where $\mu$ is the expected-return vector, $\Sigma$ the covariance matrix, and $\gamma$ the
risk-aversion coefficient.

**Covariance estimation.** Sample covariance is noisy and can be ill-conditioned. OmniForge
offers **Ledoit–Wolf shrinkage**, which pulls the sample covariance toward a structured
target:

$$
\Sigma^{\mathrm{LW}} = \delta \, \Sigma_{\text{target}} + (1 - \delta)\, S
$$

The shrinkage intensity $\delta$ is estimated from the data. A manual identity shrinkage is
also available:

$$
\Sigma \leftarrow (1 - \alpha)\Sigma + \alpha\frac{\operatorname{tr}(\Sigma)}{n}I
$$

**Positive-semidefiniteness.** A covariance matrix must be PSD to define a valid quadratic
form. The platform symmetrizes, eigendecomposes, and clips negative eigenvalues to zero,
reconstructing a PSD matrix. It raises an error if the negative eigenvalue is substantial
rather than silently "fixing" a badly broken input.

### 31.2 The other solvers

| Problem | Method |
|---|---|
| Linear programming | HiGHS simplex/interior point |
| Mixed-integer programming | HiGHS branch-and-cut |
| 0-1 knapsack | Mixed-integer formulation |
| Assignment | Hungarian algorithm |
| Transportation | LP with supply/demand constraints |
| Vehicle routing (CVRP) | Clarke–Wright savings + 2-opt improvement |
| General nonlinear | Sequential least squares (SLSQP) |

The routing solver is a **heuristic** and reports its status as such. It finds good routes
quickly; it does not certify optimality.

---

## Chapter 32 — Simulation

### 32.1 Monte Carlo with dependence

Independent sampling is easy; correlated inputs are the hard case. OmniForge uses a
**Gaussian copula**:

1. Build the correlation matrix, symmetrize and project to PSD.
2. Draw $z \sim \mathcal{N}(0, \Sigma)$.
3. Convert to uniforms $u = \Phi(z)$.
4. Map each $u$ through that input's inverse marginal CDF: $x_k = F_k^{-1}(u_k)$.

This preserves the specified marginal distributions **and** the dependence structure.

**Spearman inputs.** When correlations are supplied as Spearman rank correlations, they are
converted to the Gaussian scale using

$$
\rho_G = 2 \sin\!\left(\frac{\pi \rho_S}{6}\right)
$$

This identity is **exact for Gaussian marginals**; it is an approximation when the true
(not Gaussian) copula differs.

**Latin hypercube sampling** is available when no correlation matrix is supplied. It
stratifies each input into $n$ equal-probability strata and shuffles independently, which
reduces the variance of estimated outputs for the same number of draws:

$$
u_{ij} = \frac{i + \xi_j}{n}, \qquad \xi_j \sim U(0,1)
$$

### 32.2 Discrete-event simulation

Queueing systems are simulated with a priority queue of events. For an M/M/c system,
inter-arrival times are exponential with rate $\lambda$ and service times exponential with
rate $\mu$. Reported outputs include utilization

$$
\rho = \frac{\text{busy server time}}{c \cdot T}
$$

and high-percentile wait times. Utilization approaching 1 produces queueing delays that grow
nonlinearly — the practical lesson of most DES studies.

### 32.3 Agent-based simulation

Diffusion and contagion processes are simulated on a small-world network
(Watts–Strogatz). With a transmission probability per contact, a recovery probability, and
an initial active fraction, the model produces adoption curves. It is the right tool when
**network structure** drives the outcome and aggregate models cannot capture it.

### 32.4 Sensitivity analysis

Simulation output depends on many inputs. A **tornado chart** ranks inputs by the rank
correlation between the input sample and the output:

$$
s_j = \operatorname{Spearman}\bigl(X_{\cdot j},\, Y\bigr)
$$

This is a global, model-free sensitivity measure. It measures monotone influence; a strong
non-monotone effect can have near-zero rank correlation, so pair it with a scatter plot when
in doubt.

---

## Chapter 33 — Specialized AI and Closed-Loop Twin Control

### 33.1 Natural language

| Task | What it produces |
|---|---|
| Classification | Labels or zero-shot category assignment |
| Question answering | Extractive answer spans |
| Topic modeling | Latent topics over a corpus |
| Named-entity recognition | Entity spans and types |
| Sentiment | Polarity scores |
| PII redaction | Masked text |
| Summarization | Condensed text |

When pretrained backends are unavailable, native deterministic fallbacks provide
reduced-capability results rather than failing. The response identifies which backend
produced the result.

### 33.2 Computer vision

Classification, detection (YOLO-family), segmentation, and image embedding (CLIP/DINOv2)
are available when the optional backends are installed. Offline, the platform provides
native fallbacks and reports the backend used.

### 33.3 Graph analytics

Link prediction uses reciprocal-rank fusion of multiple predictors plus a graph autoencoder.
Node classification uses GCN, GAT or GraphSAGE (Chapter 22). Graph models are the right
choice when the relationships are the signal — fraud rings, lateral movement, molecular
structure.

### 33.4 Recommender systems

A hybrid recommender combines collaborative signals (user–item interactions) with content
features. It handles the cold-start case by falling back to content similarity when
interaction history is sparse.

### 33.5 Survival analysis

**Kaplan–Meier** estimates the survival function non-parametrically:

$$
\hat{S}(t) = \prod_{t_i \le t}\left(1 - \frac{d_i}{n_i}\right)
$$

where $d_i$ is the number of events at time $t_i$ and $n_i$ the number at risk.

**Cox proportional hazards** models the hazard as a baseline multiplied by a covariate
factor:

$$
h(t \mid x) = h_0(t)\,\exp(\beta^{\top}x)
$$

Discrimination is measured by Harrell's concordance index:

| C-index | Reading |
|---|---|
| $\ge 0.75$ | Strong discrimination |
| $0.65$–$0.75$ | Useful |
| $\le 0.55$ | Near random |

The proportional-hazards assumption — that hazard ratios are constant over time — is
untestable from the fit alone and must be checked separately.

### 33.6 Closed-loop digital twin control

This is OmniForge's most advanced operational capability. A **digital twin** is a state-space
model of a physical process. **Model-predictive control** uses that model to choose actions
that steer the process toward a target while respecting limits.

**The optimization problem.** At each control step, solve over a horizon $H$:

$$
\min_{\{u_k\}} \; \sum_{k=0}^{H-1}
\Bigl[ \lVert x_{k+1} - r_k \rVert_Q^2 + \lVert u_k \rVert_R^2 \Bigr]
$$

subject to

$$
\begin{aligned}
u_{\min} &\le u_k \le u_{\max} && \text{(hard actuator limits)} \\
x_{\min} &\le x_{k+1} \le x_{\max} && \text{(state safety bounds)} \\
x_{k+1} &= A x_k + B u_k && \text{(twin dynamics)}
\end{aligned}
$$

**The receding-horizon principle.** Only the **first** control action is applied. The state
is then measured, assimilated by a Kalman filter, and the whole problem is solved again from
the new state. This feedback makes the controller robust to model error — which is the
entire reason the approach works in practice.

**The three-stage solver.** Constrained optimization can fail. OmniForge degrades
gracefully in three stages:

| Stage | Approach | Meaning |
|---|---|---|
| 1 | Hard constraints | Exact feasibility |
| 2 | Soft state bounds with penalty | Near-feasible; reports slack used |
| 3 | Bounded relaxation | Last resort; relaxed by at most 1.2× |

Stage 2 introduces non-negative slack that allows controlled violation of **state** bounds
(never actuator limits) with a heavy penalty:

$$
J_{\text{soft}} = J + \rho \Bigl(\sum_j s_j + \sum_j s_j^2\Bigr)
$$

The platform reports the maximum slack used, so an operator knows when the bounds were too
tight for the physics.

**Why the bound on relaxation matters.** Relaxing safety bounds is dangerous. Capping the
relaxation at 1.2× prevents the solver from "succeeding" by wandering far outside the safe
region — a failure mode that would look like a solution.

**Session persistence.** Twin state and controller warm-start can be checkpointed and
restored, so a control session survives across separate calls and can be resumed without
losing its trajectory.

**What the controller cannot do.** It cannot compensate for a wrong twin model, for
unmeasured disturbances beyond the Kalman filter's capability, or for actuator dynamics
absent from the model. A controller is only as good as its model — which is precisely why
the twin is identified from data and why closed-loop monitoring exists.

---

*End of Part VI. Part VII covers MLOps, supervisory control, reporting, the Copilot, and
provides a playbook for each of the eighteen industry domains.*
---

## Appendix to Part VI — Forecasting in Practice

### A.1 Choosing a forecast horizon

The horizon determines everything: which models are viable, how much history is needed, and
how wide intervals become.

| Horizon | Suitable models | Interval reliability |
|---|---|---|
| 1 step | Anything; even naive | High |
| 2–12 steps | Statistical, ML recursive | Moderate |
| 12–48 steps | Statistical, deep | Degrading |
| $> 48$ steps | Foundation, hierarchical, structural | Low |

Every additional step compounds uncertainty. A common error is to report a 52-week forecast
from a model validated at 4 weeks.

### A.2 The data requirement for interval calibration

To calibrate a 95% interval by rolling origins, each lead needs at least 19 usable error
observations — the quantile estimator needs that many points to place a 95% bound with any
reliability. For a 12-step-ahead forecast, that means at least 12 × 19 = 228 steps of
history **beyond** what the model needs for fitting. This is why calibrated intervals are
expensive and why many production forecasts skip them.

### A.3 MASE versus RMSE for benchmark comparison

RMSE is in target units and incomparable across series. MASE divides by the naive
seasonal error, producing a scale-free ratio:

$$
\mathrm{MASE} = \frac{\mathrm{MAE}}{\frac{1}{n-m}\sum_{t=m+1}^{n}\lvert y_t - y_{t-m} \rvert}
$$

| MASE | Reading |
|---|---|
| $< 0.8$ | Substantially better than naive |
| $0.8$–$1.0$ | Marginal improvement |
| $> 1.0$ | **Worse than naive** |
| $> 1.5$ | The model is adding noise |

Any model with MASE above 1 is worse than "repeat last season's value". This is a
surprisingly common outcome for over-parameterized forecasters on short series.

### A.4 A worked forecasting review

**Situation.** Monthly retail demand, 4 years of history, 6-step horizon.

| Candidate | RMSE | MASE | Note |
|---|---|---|---|
| Seasonal naive | 1,420 | 1.00 | Reference |
| ETS (Holt-Winters) | 1,180 | 0.83 | Beats naive |
| ARIMA | 1,210 | 0.85 | Comparable to ETS |
| Gradient boosting (recursive) | 1,240 | 0.87 | Heuristic bands only |
| N-BEATS | 1,050 | 0.74 | Best |

**Analysis.** N-BEATS wins on point accuracy. But its calibrated interval requires 6 × 19 =
114 months of history — the dataset has 48. **It cannot be interval-calibrated.** ETS can be,
because its intervals are derived analytically. The correct choice depends on whether the
planner needs intervals:

- If only the point forecast drives decisions, choose N-BEATS.
- If inventory buffers depend on the interval, choose ETS with calibrated bands.

This is why the tournament reports MASE **and** interval capability rather than a single
winner.

### A.5 The rolling-versus-fixed interval comparison

| Setting | Width behavior | Coverage behavior |
|---|---|---|
| **Fixed** | Set once from the calibration window | Degrades as the world drifts |
| **Rolling** | Recomputed as new windows complete | Tracks recent error levels |

Rolling widths adapt to drift but introduce their own variance and use more data. OmniForge's
diagnostic comparison shows both side by side on completed windows, without using the current
window's outcomes to set its own width.

### A.6 Why native ML bands are capped

Recursive ML forecasters scale their one-step residual width by
$\min(\sqrt{k}, 3)$. The square-root scaling reflects how errors compound under
recursion; the **cap at 3** prevents absurdly wide intervals at long horizons. The result is
honest but crude: treat these bands as display guidance, never as a statistical guarantee.
They are **not** split-conformal intervals.

---

## Appendix to Part VI — Causal Inference Case Studies

### A.7 Case: a marketing promotion with staggered rollout

**Design.** A promotion rolled out to regions over three months; not randomized.

**Method choice.** Difference-in-differences compares the change in treated regions to the
change in untreated regions across the rollout.

**The identifying assumption is parallel trends.** Before the rollout, treated and control
regions must have been trending together. OmniForge supports pre-trend inspection: plot the
outcome by group over the pre-period.

**Diagnostic.** If the pre-periods diverge, DiD is biased. The platform reports the estimate
with a sensitivity to unmeasured confounding so the analyst can see how much violation the
conclusion can tolerate.

**Result interpretation.** An estimate of $+8.4\%$ with a Cinelli–Hazlett $RV_{q,\alpha}$ of
$0.12$ is robust: an unmeasured confounder would need to explain at least 12% of the
treatment-outcome variation in **both** to overturn the significance. A result with
$RV_{q,\alpha} = 0.01$ means a very weak confounder could explain it away.

### A.8 Case: estimating a drug effect with confounding

**Design.** Observational; treated patients were sicker, so naive comparison shows the drug
*hurting*.

| Method | Estimate | Why |
|---|---|---|
| Naive difference | $-0.31$ | Confounded by indication |
| IPW (Hájek) | $+0.12$ | Weights by inverse propensity |
| AIPW | $+0.18$ | Doubly robust |
| PSM | $+0.15$ | Conservative SE |

**Reading.** The naive estimate has the wrong sign entirely. Adjusting for the propensity
flips it — a textbook example of why confounding by indication dominates observational health
data. AIPW is preferred because it is consistent if *either* the outcome model or the
propensity model is correct. The PSM interval is wider because its variance uses the
conservative SATE floor.

**Sensitivity.** Report $RV_{q,\alpha}$ alongside. If it is small, the causal claim is fragile
even though all three estimators agree on sign.

### A.9 Case: a weak instrument

**Design.** Estimate the effect of education on earnings using distance-to-college as an
instrument.

**Diagnostic.** The first-stage partial $F$ is 11.4, below the Stock–Yogo threshold of 16.38.
The platform raises a **weak-instrument warning**.

**Why this matters.** A weak instrument biases 2SLS toward the OLS estimate and produces
confidence intervals that are far too narrow — so the analyst gets a confident, wrong answer.
The warning is the difference between a defensible result and an indefensible one. The correct
response is to find a stronger instrument, not to report the estimate with a caveat.

### A.10 Propensity overlap — the diagnostic that kills analyses

| Propensity range | Implication |
|---|---|
| Overlaps well across $[0.05, 0.95]$ | Balanced; estimators agree |
| Treated concentrated above 0.7 | Poor overlap; extrapolation |
| Near 0 or 1 | Positivity violated; IPW unstable |

When propensities cluster near the boundaries, inverse-probability weights explode. Clipping
prevents instability but introduces bias. The platform reports the clipped share — a high
share means the analysis is fragile regardless of how clean the estimate looks.

---

## Appendix to Part VI — Optimization and Simulation Practice

### A.11 When to use which optimization method

| Problem | Method | Guarantee |
|---|---|---|
| Linear objective, linear constraints | LP (HiGHS) | **Global optimum** |
| Integer decisions | MILP (HiGHS) | Global optimum (may be slow) |
| Quadratic convex (portfolio) | SLSQP | Global if convex |
| Non-convex | SLSQP | **Local only** |
| Routing | Clarke–Wright + 2-opt | **Heuristic** |

The distinction between "global optimum" and "heuristic" is not academic. A portfolio
optimizer returns a mathematically optimal allocation; a routing heuristic returns a good
route. Reporting the latter as optimal would be wrong.

### A.12 Reading a portfolio result

| Output | Meaning |
|---|---|
| Weights | The allocation |
| Expected return $w^{\top}\mu$ | Predicted return |
| Portfolio volatility $\sqrt{w^{\top}\Sigma w}$ | Risk |
| Sharpe $(w^{\top}\mu - r_f) / \sqrt{w^{\top}\Sigma w}$ | Risk-adjusted return |

**The input quality dominates everything.** $\mu$ and $\Sigma$ are estimates from data.
Estimation error in $\mu$ is amplified by the optimizer — the "error maximization" problem of
Markowitz. Shrinkage (Ledoit–Wolf) reduces this, and is why OmniForge defaults to it.

### A.13 Simulation: choosing the number of draws

Monte Carlo error decreases as $1/\sqrt{N}$:

| Draws $N$ | Relative error |
|---|---|
| 100 | $\pm 10\%$ |
| 1,000 | $\pm 3\%$ |
| 10,000 | $\pm 1\%$ |
| 100,000 | $\pm 0.3\%$ |

Quadrupling draws halves the error. There is no benefit in running 1,000,000 draws if the
input distributions themselves are uncertain by 20% — match the simulation precision to the
input uncertainty.

### A.14 Latin hypercube versus simple random sampling

Latin hypercube sampling stratifies each input dimension into $N$ equal-probability intervals
and samples once from each. This reduces the variance of estimated means for the same $N$ —
roughly the effect of a several-fold increase in draws for smooth outputs. Use it whenever
you are estimating a mean or a percentile rather than a full distributional shape.

### A.15 A worked simulation

**Situation.** Estimate the probability that a project exceeds its budget.

**Inputs.** Labor cost (triangular 80–120), material cost (normal 200 ± 20), delay risk
(Bernoulli 15% adding 30 days × $12k/day).

**Correlation.** Labor and material costs are positively correlated
(Spearman 0.4): in tight markets both rise together. The Gaussian copula preserves this
dependence — modeling them as independent would understate tail risk.

**Result.** With 10,000 correlated draws, the probability of exceeding the budget is 23%, with
a 95th-percentile overrun of 31%. The tornado chart shows delay risk contributes most to
output variance.

**Interpretation.** The 23% figure is an output of the **assumed** input distributions. If
those are wrong, the number is precisely wrong. Simulation quantifies the consequence of
assumptions; it does not validate them.

---

## Appendix to Part VI — Specialized AI Practice

### A.16 Survival analysis: why the median matters

The Kaplan–Meier estimate $\hat{S}(t)$ gives the probability of surviving beyond $t$. The
**median survival time** is where $\hat{S}(t) = 0.5$ — often more interpretable than any
single hazard ratio. If the curve never reaches 0.5, the median is undefined, and reporting a
mean would be misleading.

### A.17 Reading a C-index

| C-index | Interpretation |
|---|---|
| 0.5 | Random (no discrimination) |
| 0.55–0.65 | Weak |
| 0.65–0.75 | Useful |
| $\ge 0.75$ | Strong |

C-index is a **ranking** measure. A model can have a strong C-index and still be
miscalibrated — ranking patients correctly without producing usable absolute risks. For
clinical decisions about *when*, calibration matters as much as ranking.

### A.18 The proportional hazards assumption

Cox PH assumes the hazard ratio between two patients is constant over time. When it is not,
a single $\beta$ misrepresents the effect. Check with Schoenfeld residuals or by fitting
time-varying coefficients. A model that fits well overall can misrepresent a treatment effect
that wanes over time.

### A.19 Recommender cold start

| Situation | Strategy |
|---|---|
| New user, no history | Content-based: recommend by item attributes |
| New item, no interactions | Content-based: recommend by attribute similarity |
| Established user and item | Collaborative filtering |
| Both new | Popularity-based fallback |

A hybrid recommender blends these and falls back gracefully. The cold-start problem is not a
bug; it is the structurally hardest part of recommendation.
