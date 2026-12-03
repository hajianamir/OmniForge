# Part IV — Feature Engineering, Selection & Predictive Modeling

**Chapters 18–23**

This part covers the transition from prepared data to a fitted, defensible predictive
model: creating engineered features, selecting among them without leaking, and then
comparing three modeling families — multi-backend AutoML, non-parametric analytical
models, and deep learning — always against mandatory baselines.

---

## Chapter 18 — Feature Engineering

### 18.1 Why engineer features

A model can only express what its inputs permit. Feature engineering supplies
transformations that make the signal easier to express: removing skew so linear models
behave, encoding cycles so time is represented correctly, and exposing interactions so
trees and linear models can both use them.

Every engineered feature in OmniForge carries **provenance**: it is tagged as engineered,
its source columns are recorded, and preview shows the encoded result before commit.

### 18.2 Skew correction — Yeo–Johnson

Yeo–Johnson is a power transformation that handles both positive and negative values:

$$
\psi(y, \lambda) =
\begin{cases}
\dfrac{(y + 1)^{\lambda} - 1}{\lambda}, & y \ge 0 \\[6pt]
-\dfrac{(-y + 1)^{2 - \lambda} - 1}{2 - \lambda}, & y < 0
\end{cases}
$$

with the continuous limit $\psi(y, 0) = \ln(y + 1)$ for $y \ge 0$. The parameter
$\lambda$ is estimated by maximum likelihood. The transformation reduces the skewness that
distorts linear models, distance metrics and correlation estimates.

### 18.3 Interactions and polynomials

A pairwise interaction multiplies two predictors; a polynomial expansion raises one
predictor to a power. Both let a linear model express curvature and joint effects:

$$
\hat{y} = \beta_0 + \sum_j \beta_j x_j + \sum_{j<k} \beta_{jk} x_j x_k
+ \sum_j \beta_{j2} x_j^2
$$

The cost is dimensionality: $p$ predictors with degree-2 expansion produce
$O(p^2)$ columns. Expand only when the sample size supports it and when the model family
cannot learn interactions itself.

### 18.4 Cyclical time encoding

Calendar features — hour of day, day of week, month — are cyclic. Encoding them as integers
tells a model that hour 23 is far from hour 0, which is false. OmniForge encodes cycles
with sine and cosine:

$$
x_{\sin} = \sin\!\left(\frac{2\pi t}{T}\right),
\qquad
x_{\cos} = \cos\!\left(\frac{2\pi t}{T}\right)
$$

where $T$ is the period (24 for hours, 7 for weekdays, 12 for months). The pair preserves
adjacency across the cycle boundary.

### 18.5 Lag and rolling features for time series

For ordered observations, lag features supply the value at a previous step and rolling
features supply a moving statistic over a trailing window. Both strictly **look backward**.
Any backward-looking window is forbidden for causal forecasting because it leaks the future
into the present.

### 18.6 The leakage rule for engineered features

Engineered features are fit on the training partition only when a Split Lock is active.
This applies to:

- the $\lambda$ of the power transformation,
- the quantiles used for binning,
- target-derived encodings,
- the parameters of any lag/rolling statistic.

A common mistake is to compute a target-mean encoding over the whole dataset. That leaks
the holdout target into the training feature. OmniForge computes such encodings within the
training partition.

---

## Chapter 19 — Feature Selection

### 19.1 Why select

More features is not better. Irrelevant and redundant predictors:

- increase variance and overfitting risk,
- inflate multicollinearity and destabilize coefficients,
- obscure interpretation,
- slow training and scoring.

Selection identifies a subset that retains signal while dropping noise.

### 19.2 The eight selectors

| Selector | Criterion | Family | Notes |
|---|---|---|---|
| **Variance threshold** | Drop near-constant columns | Filter | Fastest; no target used |
| **Correlation filter** | Drop one of a highly correlated pair | Filter | Reduces redundancy |
| **Mutual information** | $I(X;Y)$ with the target | Filter | Detects nonlinear dependence |
| **Chi-square** | $\chi^2$ association | Filter | Categorical targets |
| **ANOVA F** | Between/within variance ratio | Filter | Continuous targets |
| **Lasso (L1)** | $\lVert \beta \rVert_1$ sparse fit | Embedded | Selection is a side effect of fitting |
| **Tree importance** | Impurity reduction | Embedded | Nonlinear, correlated features share credit |
| **Recursive elimination (RFE)** | Iteratively drop the weakest | Wrapper | Accurate but expensive |

### 19.3 Mutual information

$$
I(X;Y) = \iint p(x,y) \log\!\left(\frac{p(x,y)}{p(x)\,p(y)}\right) dx\,dy
$$

Mutual information is zero if and only if $X$ and $Y$ are independent. Unlike correlation,
it captures any functional dependence. It is estimated non-parametrically, so results
carry sampling noise on small data.

### 19.4 Lasso and standardized predictors

The Lasso objective adds an $\ell_1$ penalty to least squares:

$$
\hat{\beta} = \arg\min_\beta \lVert y - X\beta \rVert_2^2 + \lambda \lVert \beta \rVert_1
$$

The $\ell_1$ penalty drives some coefficients exactly to zero, selecting a sparse subset.
**Predictors must be standardized** before Lasso, because the penalty is not scale-invariant
— otherwise the model simply penalizes whichever features have the largest units.

### 19.5 Four-method consensus

Single selectors disagree, and the disagreement is informative. The **4-method consensus**
selector scores every feature under four base selectors, min-max normalises each method's
scores (pinning perfect-separation features to 1.0), and takes the **mean normalised score
across the four methods**; the top-$k$ features by that consensus score are selected. The
four methods therefore *vote with weights* rather than intersecting: a feature absent from
one method's top-$k$ is not excluded, it is simply scored lower. Agreement across filter,
embedded and wrapper families still produces a stronger signal than any one ranking.

The trade-off is conservatism: a feature only one method ranks highly will score low on the
mean and may not clear the top-$k$.

### 19.6 Leakage-safe ranking

When a Split Lock is active, all selection is performed on the **training partition**. The
holdout is never touched during selection. Selecting features using holdout information is
selection leakage and produces optimistic holdout estimates.

### 19.7 Commit versus non-mutating scope

Studio 05 distinguishes two outcomes:

- **Commit** — the selection becomes part of the session's active feature scope.
- **Non-mutating run scope** — the selection applies to one model run without changing the
  session.

The engine rejects a request that tries to do both at once, because the resulting state
would be ambiguous.

---

## Chapter 20 — AutoML: Multi-Backend Model Search

### 20.1 The baseline-first principle

OmniForge will not present a winner without a reference. Before any sophisticated model is
considered, strong baselines are fitted and scored on the same partition. The reported
outcome is always the **lift over the strongest baseline**, not raw performance.

The rise of a complex model that fails to beat a simple baseline is itself the finding, and
it is reported as such.

### 20.2 The four native engines

| Engine ID | Strategy | When it excels |
|---|---|---|
| `omniforge_native` | Sequential multi-family search with budget phases | General default |
| `multi_layer_stacker` | Out-of-fold stacking with a meta-learner plus greedy weighted ensemble | When diverse base learners exist |
| `evolutionary` | Genetic search over pipeline genomes | Non-obvious hyperparameter interactions |
| `meta_bayesian` | Meta-feature-driven warm start plus Bayesian optimization | Repeated runs on similar datasets |

### 20.3 Optional external adapters

Five external AutoML backends can be plugged in when installed: **FLAML**, **AutoGluon**,
**H2O**, **TPOT** and **Auto-Sklearn**. Each contributes its own search strategy. Their
internal search tables are **not** comparable cross-backend tournament scores — they reflect
each tool's own internal objective. Only the platform's own scoring on the common holdout is
used for the leaderboard.

### 20.4 Budget phasing

A time budget is not spent uniformly. The native search allocates phases:

| Phase | Approximate share of budget |
|---|---|
| Classical model fitting | up to ~55% |
| Deep model exploration | entry ~50%, cut-off ~75–80% |
| Hyperparameter optimization | entry ~85% |

Each phase has a hard cut-off so a slow phase cannot starve the rest of the search.

### 20.5 Bayesian hyperparameter optimization

For the strongest tree candidates, the search tunes:

| Model | Parameters searched |
|---|---|
| Random Forest / Extra Trees | `n_estimators` 50–220, `max_depth` 3–12 |
| Gradient Boosting | `n_estimators` 50–220, `learning_rate` 0.02–0.2 (log scale), `max_depth` 3–8 |

Trials run with inner cross-validation on a withheld portion of the training data. On large
data, gradient boosting is automatically upgraded to the histogram-based implementation for
speed.

### 20.6 Green-AI budget constraints

Two operational budgets can be imposed:

| Budget | Meaning |
|---|---|
| **Carbon budget** | Maximum grams CO₂-equivalent a candidate may emit during fitting |
| **Latency budget** | Maximum inference latency per 1,000 rows |

A candidate that violates either budget is **rejected**, not merely penalized. Selection
then uses a three-dimensional Pareto objective — primary metric, latency and carbon — with
strict domination. The result is a frontier of models that are good *and* affordable, rather
than a single winner that ignores cost.

This matters when deploying to constrained edge hardware or when an organization has an
emissions commitment.

### 20.7 The metrics

| Task | Primary metric | Secondary |
|---|---|---|
| Classification | Weighted F1 | Accuracy, per-class F1 |
| Regression | RMSE | MAE, R² |

Weighted F1 weights each class by its support, so it accounts for imbalance. RMSE penalizes
large errors more than MAE and is in the target's units.

### 20.8 Lift and its confidence interval

Lift is reported with the correct sign convention per task:

$$
\text{lift} =
\begin{cases}
s_{\text{model}} - s_{\text{baseline}}, & \text{classification (higher better)} \\[4pt]
s_{\text{baseline}} - s_{\text{model}}, & \text{regression (lower better)}
\end{cases}
$$

A lift number alone is not an acceptance decision: a positive lift on a small holdout can be
noise. OmniForge reports a **paired bootstrap confidence interval** on the lift:

- 2,000 bootstrap resamples of the aligned holdout predictions,
- a Bonferroni-adjusted tail across the comparisons being made,
- acceptance requires the **lower bound of the interval to exceed zero**.

The interval is only produced when the holdout is large enough and the split strategy is
random or stratified. Small, dependent or unspecified designs correctly report **no
interval**, because a row bootstrap would be invalid.

---

## Chapter 21 — The Five Non-Parametric Analytical Models

### 21.1 What "non-parametric analytical" means here

These five models are chosen for **transparency and closed-form derivation** rather than
raw accuracy. Each has a mathematical form that can be written down, audited and exported.
They are the right choice when a regulator, an engineer or a domain expert must be able to
inspect the relationship.

All five obtain hyperparameters from an independent inner validation split, so their
reported performance is not inflated by tuning on the evaluation data.

### 21.2 Penalized B-Spline GAM

A generalized additive model decomposes the prediction into one smooth function per feature:

$$
\hat{y}(x) = \beta_0 + \sum_{j=1}^{p} f_j(x_j)
$$

Each $f_j$ is expanded in a B-spline basis:

$$
f_j(x_j) = \sum_{m=1}^{M_j} w_{jm}\, B_{jm}(x_j)
$$

and the weights are fit with a smoothness penalty:

$$
\hat{w} = \arg\min_w \; \lVert y - B w \rVert_2^2 + \alpha \lVert w \rVert_2^2
$$

**Implementation details.** Splines use **quantile knots**, linear extrapolation, and no
intercept term. The knot count is guarded: with $n$ rows, the effective knots are capped at
$\min(\text{requested}, \max(3, n/10))$ so small data does not produce an
over-parameterized basis. The penalty $\alpha$ is selected from a discrete grid on the inner
split.

**Effective degrees of freedom** quantify the model's real complexity:

$$
\mathrm{EDF} = \operatorname{tr}\!\Bigl( B\bigl(B^{\top}B + \alpha I\bigr)^{-1}B^{\top} \Bigr)
$$

Reporting EDF alongside $alpha$ lets the analyst see how much flexibility the smoother
actually used — far more informative than the nominal basis count.

Classification wraps the same basis in penalized logistic regression.

**When to use it.** Curved, non-Gaussian relationships when per-feature transparency is
required. The per-feature partial effect $f_j$ can be plotted and interpreted directly.

### 21.3 Nadaraya–Watson kernel smoother

The kernel smoother estimates the conditional expectation as a locally weighted average:

$$
\hat{y}(x) = \frac{\sum_{i=1}^{n} K_h(x - x_i)\, y_i}{\sum_{i=1}^{n} K_h(x - x_i)},
\qquad
K_h(u) = \exp\!\left(-\frac{\lVert u \rVert_2^2}{2 h^2}\right)
$$

**Bandwidth selection.** The bandwidth $h$ controls the bias–variance trade-off: small $h$
overfits, large $h$ oversmooths. OmniForge starts from the Silverman multivariate
rule-of-thumb:

$$
h_0 = \max\!\left(0.25,\; n^{-1/(d+4)} \sqrt{\max(d, 1)}\right)
$$

then refines on a multiplicative grid of $\{0.35, 0.6, 1.0, 1.6, 2.5\}$ scored by holdout
performance.

**Engineering for scale.** Exact kernel regression costs $O(n)$ per query. The
implementation caps reference anchors at 800 rows using a deterministic seeded subsample,
and computes weights in log-sum-exp form to prevent underflow. Distances use the algebraic
identity $\lVert a - b \rVert^2 = \lVert a \rVert^2 + \lVert b \rVert^2 - 2a^{\top}b$.

**When to use it.** Low-dimensional ($p < 15$) distribution-free smoothing when the
relationship has no assumed functional form.

### 21.4 RBF kernel ridge regression

Kernel ridge regression fits a nonlinear function in a reproducing-kernel Hilbert space via
the closed-form dual solution:

$$
\hat{y}(x) = \sum_{i=1}^{n} \alpha_i \, \exp\!\bigl(-\gamma \lVert x - x_i \rVert^2\bigr),
\qquad
\boldsymbol{\alpha} = (K + \lambda I)^{-1} y
$$

The Gaussian (RBF) kernel width $\gamma$ defaults to $1/d$; both $\gamma$ and the ridge
penalty are tuned on a small grid on the inner split. The same 800-anchor cap applies.

**When to use it.** Smooth nonlinear response surfaces with multi-way interactions on
moderate data. It interpolates gracefully and has a single global smoothness parameter.

### 21.5 Distance-weighted k-nearest neighbors

Predictions average the $k$ nearest training observations, weighting each by inverse
distance:

$$
\hat{y}(x) = \frac{\sum_{i \in \mathcal{N}_k(x)} w_i\, y_i}{\sum_{i \in \mathcal{N}_k(x)} w_i},
\qquad
w_i = \frac{1}{\lVert x - x_i \rVert_2 + \varepsilon}
$$

The number of neighbors $k$ is selected from $\{3, 5, 9, 15\}$ on the inner split when not
supplied. Standardization matters here: Euclidean distance is scale-sensitive, so features
are standardized first.

**When to use it.** Multimodal local structure with no global shape assumption. It is the
most assumption-free of the five.

### 21.6 Isotonic monotonic regression

Isotonic regression fits the best monotone step function by pool-adjacent-violators (PAVA).
Given a set of points, PAVA merges adjacent violators of monotonicity until the fitted
sequence is monotone non-decreasing (or non-increasing).

**A deliberate restriction.** OmniForge fits isotonic regression on the **single column most
strongly rank-correlated with the target**:

$$
j^* = \arg\max_j \bigl\lvert \operatorname{Spearman}(x_j, y) \bigr\rvert
$$

The direction is set by the sign of that rank correlation. This is a design choice: a
multi-column isotonic model is not well-defined, so the implementation commits to the
strongest monotone signal rather than pretending otherwise.

**When to use it.** When physics or domain knowledge guarantees monotonicity —
dose–response curves, sensor calibration, temperature–yield relationships. The guarantee is
the point: a monotonic model cannot predict a physically impossible reversal.

### 21.7 Choosing among the five

| Situation | Recommended |
|---|---|
| Need per-feature effect curves | Penalized B-Spline GAM |
| Low-dimensional, no shape assumption | Nadaraya–Watson |
| Smooth multi-way interactions | RBF Kernel Ridge |
| Local, multimodal, assumption-free | Distance-weighted kNN |
| Known monotone relationship | Isotonic |

---

## Chapter 22 — Deep Learning

### 22.1 The architectures

| Architecture | Inductive bias | Strength |
|---|---|---|
| **FT-Transformer** | Feature tokenization + self-attention | Learns feature interactions explicitly |
| **TabNet** | Sequential sparse attention masks | Interpretable feature selection |
| **ResNet-Tabular** | Residual blocks | Deep tabular training without degradation |
| **MLP** | Dense nonlinearity | Simple, fast baseline |
| **CNN-1D** | Local receptive fields | Ordered or sequential tabular inputs |
| **GCN / GAT / GraphSAGE** | Graph message passing | Relational data |

### 22.2 TabNet's sparse attention

TabNet learns a sequence of **sparse masks** over features. Each decision step selects a
subset of features, and the masks accumulate across steps to give a per-sample feature
importance. The sparsity is enforced with an entropy penalty on the masks:

$$
m_{\text{loss}} = \frac{1}{S} \sum_{s=1}^{S} \mathbb{E}\bigl[-m_s \log(m_s + 10^{-10})\bigr]
$$

so the total objective is

$$
\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda_{\text{sparse}}\, m_{\text{loss}}
$$

This is why TabNet is described as *interpretable*: the masks are inspectable, unlike the
weights of a dense network.

### 22.3 Graph neural networks

Graph models propagate information along edges. The normalized adjacency used by GCN is

$$
\hat{A} = D^{-1/2}(A + I)D^{-1/2}
$$

and a layer computes $H' = \sigma(\hat{A} H W)$. GraphSAGE uses mean aggregation with a
self-concatenation, and GAT learns attention weights over neighbors. For link prediction, a
variational graph autoencoder reconstructs the adjacency from latent embeddings and is
trained on the evidence lower bound:

$$
\mathcal{L} = \mathbb{E}_{q(Z \mid X, A)}\bigl[\log p(A \mid Z)\bigr]
- \mathrm{KL}\bigl(q(Z \mid X, A) \,\Vert\, p(Z)\bigr)
$$

### 22.4 Training discipline

The deep benchmark is held to the same leakage standard as everything else:

- It uses the active Split Lock, or creates a **separate holdout before fitting its input
  schema**.
- Deep candidates and baselines are scored on **identical holdout rows**.
- The response records the partition source and the fitted predictor schema.

This is the point where many platforms accidentally leak: the encoder is fit before the
split, so the holdout has already influenced preprocessing. OmniForge fits the schema after
the split.

### 22.5 Cost and prudence

Deep models need more data, more compute and more tuning than classical models, and they
are harder to explain. The correct sequence is: strong baselines first, then non-parametric
analytical models if transparency matters, then classical ensembles, and deep learning only
when the evidence shows the earlier families fall short. OmniForge's baseline-first design
enforces that sequence rather than leaving it to discipline.

---

## Chapter 23 — Scoring and Export

### 23.1 The fitted input schema

A trained model is not just weights: it is weights plus a fitted **input schema** recording
the expected columns, their types, the encoding applied to categorical values, and the
imputation values for missing inputs. OmniForge saves this schema with the workspace.

### 23.2 Single-row and batch scoring

Both scoring paths apply the identical preparation used in training:

| Input situation | Behavior |
|---|---|
| Columns present, correct types | Scored directly |
| Blank or omitted numeric value | Imputed with the fitted median |
| Unknown category | Handled by the trained encoder's policy |
| Invalid numeric or datetime text | **Rejected with HTTP 422** |

That last row is deliberate. Silently coercing `"n/a"` to `0` produces a confident wrong
prediction; refusing the request surfaces the data problem immediately.

Older saved workspaces that predate the fitted schema retain legacy numeric scoring until
they are retrained.

### 23.3 The external deployment formula kit

After a model is trained, OmniForge extracts the governing relationship and emits it in
deployable forms:

| Artifact | Use |
|---|---|
| **Standalone Python** | A zero-dependency scoring function |
| **Excel formula** | A spreadsheet formula mapped to columns |
| **SQL SELECT expression** | PostgreSQL, SQL Server, DuckDB, Snowflake, SQLite |
| **MATLAB / C / PLC** | Embedded controllers, Simulink, engineering scripts |
| **LaTeX** | Publication-ready notation |

Every artifact carries a **surrogate fidelity** measure: the $R^2$ of the simplified
expression against the real model on reserved reference rows.

$$
R^2_{\text{fidelity}} = 1 - \frac{\sum (y_i - \hat{y}^{\text{surr}}_i)^2}{\sum (y_i - \bar{y})^2}
$$

**How to read fidelity.** A tree ensemble cannot be expressed exactly as a linear formula;
the export is therefore a surrogate. Fidelity at or above $0.80$ means the surrogate is
usable for inspection. Below $0.80$ the platform labels it **weak surrogate fidelity**, and
an unverifiable fidelity is labelled **inspection only**. A surrogate must never be
deployed to make operational decisions without this check.

---

*End of Part IV. Part V covers responsible AI, interpretability and governance.*
---

## Appendix to Part IV — The Modeling Decision Framework

### A.1 A complete model-selection procedure

1. **Define success before modeling.** Which metric, what threshold, what baseline must be
   beaten. Deciding the metric after seeing results is the definition of overfitting to
   evaluation.
2. **Fit baselines.** A majority-class predictor for classification, a mean or median for
   regression. These establish the floor.
3. **Fit a simple interpretable model.** Linear or logistic regression, a single tree. This
   establishes what a transparent model can achieve.
4. **Fit classical ensembles.** Random forest, gradient boosting. Usually the strongest
   tabular performers.
5. **Fit non-parametric analytical models** if transparency or monotonicity is required.
6. **Fit deep models** only if steps 3–5 fall short and data is sufficient.
7. **Select on the holdout**, not on cross-validation during selection.
8. **Require the lower bound of the lift interval to exceed zero.**

### A.2 The model family comparison

| Family | Tabular (small) | Tabular (large) | Image / text / graph | Interpretability | Data need |
|---|---|---|---|---|---|
| Linear / logistic | Good | Good | — | **High** | Low |
| Tree ensemble | **Excellent** | **Excellent** | — | Medium | Medium |
| GAM / kernel | Good | Good | — | **High** | Medium |
| Deep (tabular) | Good | Good | **Excellent** | Low | High |
| Deep (perceptual) | — | — | **Excellent** | Low | Very high |

For **tabular** data, tree ensembles remain the strongest practical default. Deep models
dominate only when the data has strong structure — images, sequences, graphs — that
architectures can exploit.

### A.3 Reading a leaderboard honestly

| Artifact | Real meaning |
|---|---|
| Cross-validation mean score | Model-selection signal; **not** the reported performance |
| Holdout score | The only unbiased estimate |
| Lift over baseline | What actually matters |
| Paired bootstrap CI lower bound | Whether the lift is credible |
| External adapter's internal score | That tool's own objective; **not** comparable across backends |

A leaderboard sorted by cross-validation score is a **model-selection** artifact. Once a
model is selected, only its holdout score counts.

### A.4 When a complex model barely wins

A frequent and important outcome: the gradient-boosted model beats the logistic baseline by
$0.5\%$ with a bootstrap CI of $[-0.3\%, +1.2\%]$. The correct conclusion is that the
complex model is **not credibly better**, and the interpretable baseline should be preferred.
The bootstrap interval is what licenses this conclusion — and it is why the platform reports
it rather than only the point estimate.

### A.5 Overfitting: the diagnostic signs

| Sign | Interpretation |
|---|---|
| Train score far above CV score | Overfitting |
| CV score varies wildly across folds | High variance; unstable model |
| Adding features improves train, hurts CV | Overfitting from feature bloat |
| Model performance degrades over time | Drift, not overfitting |

### A.6 Regularization in one table

| Method | What it penalizes | Effect |
|---|---|---|
| Ridge ($\ell_2$) | $\lVert \beta \rVert_2^2$ | Shrinks coefficients toward zero; keeps all |
| Lasso ($\ell_1$) | $\lVert \beta \rVert_1$ | Drives some coefficients exactly to zero |
| Elastic net | Both | Handles correlated groups |
| Early stopping | Training duration | Limits capacity growth |
| Dropout | Random unit deactivation | Reduces co-adaptation |
| Bagging | Variance across resamples | Reduces variance directly |

### A.7 Hyperparameter search in practice

| Strategy | Pros | Cons |
|---|---|---|
| Grid search | Exhaustive; reproducible | Exponential in dimensions |
| Random search | Covers more dimensions; better per budget | Non-deterministic |
| Bayesian | Efficient; learns from prior trials | Surrogate overhead; harder to parallelize |
| Meta-learning | Warm-starts from similar tasks | Needs a meta-feature library |
| Genetic | Discovers non-obvious interactions | Many trials; population management |

For tree ensembles with a modest budget, random search is a strong default. Bayesian search
pays off when trials are expensive and the space is continuous.

### A.8 The Green-AI trade-off in concrete terms

Two models with near-identical accuracy can differ by an order of magnitude in training
carbon and inference latency. Choosing the cheaper one is not a compromise — it is the
correct engineering decision when the accuracy difference is inside the noise. The Pareto
frontier makes the trade explicit: the analyst sees what accuracy is "cost" by choosing a
cheaper model.

**A worked choice.** Suppose model A achieves weighted F1 of 0.842 at 40 g CO₂e and model B
0.845 at 220 g CO₂e. The paired CI on that 0.003 difference almost certainly includes zero.
Model A is the correct choice: it is not credibly worse and costs a fifth as much.

---

## Appendix to Part IV — Non-Parametric Models: Deep Practice

### A.9 Why bandwidth is the whole story in kernel regression

The Nadaraya–Watson estimator is a weighted average. The bandwidth $h$ controls how sharply
weights fall off:

| $h$ | Behavior | Bias | Variance |
|---|---|---|---|
| Small | Very local; few neighbors dominate | Low | High |
| Large | Nearly global; weights even out | High | Low |

This is the bias–variance trade-off in its purest form. The Silverman rule provides a
sensible starting point, and the refinement grid searches around it. **Never** accept a
kernel-smoother result without knowing which bandwidth produced it — the same data with
$h$ halved or doubled can look like an entirely different function.

### A.10 Why the 800-anchor cap is a sound engineering compromise

Exact kernel regression costs $O(n)$ per prediction. At 100,000 training rows, each query
evaluates 100,000 kernel weights. The deterministic seeded subsample of 800 anchors reduces
this to 800 evaluations per query — a 125× speedup — while retaining a representative
reference set. The subsample is **deterministic** (seeded), so results are reproducible, and
the cap is large enough that the smoother still captures the local structure.

### A.11 GAM partial effects — the killer feature

A GAM decomposes the prediction into one smooth function per feature:

$$
\hat{y}(x) = \beta_0 + f_1(x_1) + f_2(x_2) + \cdots + f_p(x_p)
$$

Plotting $f_j$ against $x_j$ shows **exactly how that feature acts**, on any scale, without
assuming a shape. A GAM can reveal a U-shaped or threshold effect that a linear model would
average into a single coefficient of near-zero. This is interpretability of a depth that tree
importances cannot match.

**The additive assumption is the price.** A GAM cannot express interactions between features.
If a genuinely multiplicative relationship exists, the GAM will fit a smooth average effect
and miss it. Check for interactions before choosing a GAM.

### A.12 Effective degrees of freedom, read correctly

$$
\mathrm{EDF} = \operatorname{tr}\!\Bigl( B(B^{\top}B + \alpha I)^{-1}B^{\top} \Bigr)
$$

| EDF | Meaning |
|---|---|
| $\approx 1$ | Nearly linear (a straight line) |
| $2$–$4$ | Gentle curvature |
| $> 6$ | Strongly nonlinear; check for overfitting |

A GAM reporting EDF of 12 on a small dataset has likely fit noise. EDF is more informative
than the nominal basis count because it accounts for the smoothing penalty — the model has
*basis functions* but only *EDF effective degrees of freedom*.

### A.13 Isotonic regression — when monotonicity is a guarantee

Some relationships are known **a priori** to be monotone:

| Domain | Relationship |
|---|---|
| Engineering | Load vs deflection |
| Medicine | Dose vs response |
| Instrumentation | Input vs sensor reading |
| Credit | Balance vs risk |

Forcing a flexible model onto such a relationship invites non-physical reversals — a fitted
curve that says increasing dose **decreases** response in some region. Isotonic regression
eliminates this class of error by construction.

### A.14 Why only one column

Multi-column isotonic regression is not well-defined: there is no unique monotone ordering in
multiple dimensions. OmniForge therefore commits to the single column with the strongest rank
correlation with the target and fits a monotone function on it. This is a **deliberate
restrictive design**, disclosed rather than hidden: it is better to have a guaranteed-monotone
model on one strong predictor than a non-monotone model that pretends to use many.

### A.15 Cross-validation discipline for these models

All five non-parametric models select hyperparameters on an **inner validation split**, not on
the data used to report performance. This is what distinguishes a leak-free pipeline from one
that reports inflated numbers. The chain is:

$$
\text{train} \to \text{inner-val (tuning)} \to \text{holdout (reporting)}
$$

Three distinct partitions. A single split used for both tuning and reporting inflates the
result.

---

## Appendix to Part IV — Deep Learning Practice for Tabular Data

### A.16 When deep models are worth it for tabular data

| Evidence needed | Why |
|---|---|
| A tree ensemble already fits well and is fast | **Do not** use deep learning |
| Large data ($> 100$k rows) | Deep models need it |
| Complex feature interactions | Architectures can exploit them |
| Multi-modal inputs (text + tabular) | Requires deep models |
| Need learned embeddings for high-cardinality categoricals | A genuine deep advantage |

### A.17 Categorical embeddings

A deep model represents a categorical variable as a learned dense vector rather than a
one-hot vector. This has a decisive advantage for **high-cardinality categoricals**: a column
with 10,000 distinct values produces a 10,000-column one-hot matrix (sparse and unusable for
many models) but a learned embedding of, say, 32 dimensions. This is the single strongest
reason to consider deep learning on tabular data with many categorical levels.

### A.18 Transfer learning and the data requirement

| Data size | Recommendation |
|---|---|
| $< 1$k rows | Do not train deep models; use baselines and ensembles |
| $1$k–$10$k | Deep models may work; compare against ensembles rigorously |
| $10$k–$100$k | Deep models competitive on complex data |
| $> 100$k | Deep models often win on interaction-heavy problems |

Below roughly a thousand rows, a deep model will almost always lose to a tree ensemble. This
is a data-availability limit, not a tuning failure.

### A.19 Reproducibility in deep training

Deep training involves random initialization, batching order and dropout. Reproducibility
requires fixing seeds for all three. OmniForge fixes the random seed (default 42) throughout,
and records it with the model. Two runs with the same seed and the same data should produce
the same model; small numeric differences may remain due to parallelism.

---

## Appendix to Part IV — Feature Engineering Case Study

### A.20 Case: a churn model

**Starting features.** `tenure_months`, `monthly_charge`, `total_charges`, `contract_type`,
`payment_method`, `support_tickets`, `last_login_days`.

**Step 1 — Diagnose skew.** `total_charges` is right-skewed (skewness 2.1). Apply Yeo–Johnson;
skewness after transformation is $-0.04$.

**Step 2 — Engineer a ratio.** `total_charges / tenure_months` = average monthly spend.
This is more informative than either raw feature because it normalizes for tenure.

**Step 3 — Encode cycles.** `last_login_days` interacts with day-of-week. Encode weekday
cyclically as $\sin(2\pi d/7)$ and $\cos(2\pi d/7)$ so that day 7 is adjacent to day 1.

**Step 4 — Interactions.** `contract_type × support_tickets`: contract changes after
complaints are a strong churn signal that neither feature captures alone.

**Step 5 — Select.** Run the 4-method consensus. Suppose it retains 7 of 22 candidate
features. The dropped 15 are either near-constant or redundant; committing the smaller scope
reduces overfitting risk and speeds scoring.

**Step 6 — Validate leakage.** Check that no feature uses information unavailable at scoring
time. `total_charges` computed at cancellation time would be leakage; computed at the
monthly snapshot, it is legitimate. This check is a **human** responsibility.

**Step 7 — Model.** Compare a logistic baseline, gradient boosting, and a GAM. If the GAM's
partial effect for `last_login_days` shows a sharp jump beyond 30 days, that is a
deployable, explainable rule that a tree's feature importance would only hint at.
