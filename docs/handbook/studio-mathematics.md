# OmniForge Studio Mathematics Handbook

**Version:** 4.0.0 | **Schema:** 2.0 | **Python:** ≥ 3.12 (CI-validated on 3.12 and 3.13; containers built on 3.12)

This handbook gives the **verified** mathematical definitions actually implemented in
OmniForge, one section per studio, plus the API precision notes required to reproduce
each result. Every formula below is drawn from source; the "Source" tags give the exact
implementation site so readers can audit any claim. Where the marketing-facing guide and
the code disagree, **this handbook follows the code** and the discrepancy is recorded in
[verification-report.md](verification-report.md).

Conventions:

- Vectors are column vectors; $\|\cdot\|$ is the Euclidean norm unless noted.
- $\hat{\cdot}$ marks a quantity estimated from data.
- "Fit on train" means fit on the training partition only when a Split Lock is active.
  Without a lock, statistics are computed on the full Active Data (this is the analyst's
  leakage responsibility — see Studio 00).
- Defaults below are the code defaults, not optional recommendations.

---

## Table of Contents

1. [Studio 00 — Ingestion & Intake Audit](#studio-00--ingestion--intake-audit)
2. [Studio 01 — Cleaning](#studio-01--cleaning)
3. [Studio 02 — Clustering, Anomaly & Mining](#studio-02--clustering-anomaly--mining)
4. [Studio 03 — Universal Diagnostics & Baselines](#studio-03--universal-diagnostics--baselines)
5. [Studio 04 — EDA & Hypothesis Lab](#studio-04--eda--hypothesis-lab)
6. [Studio 05 — Feature Engineering & Selection](#studio-05--feature-engineering--selection)
7. [Studio 06 — AutoML, Non-Parametric & Deep Learning](#studio-06--automl-non-parametric--deep-learning)
8. [Studio 07 — Responsible AI](#studio-07--responsible-ai)
9. [Studio 08 — Forecasting, Causal, Optimization & Simulation](#studio-08--forecasting-causal-optimization--simulation)
10. [Studio 09 — Specialized AI & C7 Twin MPC](#studio-09--specialized-ai--c7-twin-mpc)
11. [Studio 10 — DAG Pipeline](#studio-10--dag-pipeline)
12. [Studio 11 — MLOps, Drift & C5 Root-Cause](#studio-11--mlops-drift--c5-root-cause)
13. [Studio 12 — Reporting](#studio-12--reporting)
14. [Studio 13 — Copilot](#studio-13--copilot)
15. [Studio 14 — Supervisory Control & Signed Attribution](#studio-14--supervisory-control--signed-attribution)
16. [Threshold Compendium](#threshold-compendium)

---

## Studio 00 — Ingestion & Intake Audit

### 6-Dimension Data Quality Score

The profiler scores six dimensions on a 0–100 scale and renormalizes user weights.

**Default weights** (`DataQualityProfiler.DEFAULT_WEIGHTS`):

$$
\begin{aligned}
w_{\text{completeness}}&=0.25,\quad
w_{\text{uniqueness}}=0.15,\quad
w_{\text{validity}}=0.20,\\
w_{\text{consistency}}&=0.15,\quad
w_{\text{accuracy}}=0.15,\quad
w_{\text{timeliness}}=0.10
\end{aligned}
$$

Weights are renormalized before use:

$$
\tilde{w}_k = \frac{w_k}{\sum_j w_j}
$$

The **effective weights** returned in the report reflect the renormalized weights after
dropping any dimension that is not evaluable (e.g. timeliness requires an evaluable
timestamp; reference accuracy requires observed matches). The final score is

$$
Q = 100 \cdot \frac{\sum_{k \in E} \tilde{w}_k s_k}{\sum_{k \in E} \tilde{w}_k}
$$

where $E$ is the set of evaluable dimensions and $s_k \in [0,1]$ is the raw dimension score.

**Reference accuracy.** Only (row, column) pairs where both the dataset and the trusted
reference have two observed (non-null) values enter the exact-match comparison:

$$
s_{\text{accuracy}} = \frac{\lvert \{(i,c): D_{ic} = R_{ic},\; D_{ic},R_{ic} \text{ observed}\}\rvert}{\lvert \{(i,c): D_{ic},R_{ic} \text{ observed}\}\rvert}
$$

Keyed reference accuracy joins rows by `reference_key_columns` before the pair match and
requires unique column labels on both sides (raises `DataValidationError` otherwise).

### Intake Modified Z-Score

The Initial Intake Auditor flags outliers with the **Iglewicz–Hoaglin modified Z-score**
(`data/intake_audit.py:175-178`):

$$
M_i = \frac{0.6745\,(x_i - \operatorname{median}(x))}{\operatorname{MAD}(x)},
\qquad \operatorname{MAD}(x) = \operatorname{median}\bigl(\lvert x - \operatorname{median}(x)\rvert\bigr)
$$

A row is flagged when $\lvert M_i \rvert > 3.5$. The constant $0.6745$ is the 75th percentile
of the standard normal, so $1.4826 \cdot \operatorname{MAD}$ is a consistent estimator of the
standard deviation for normal data. The audit reports the **count** of flagged rows; it does
not delete them.

**Leakage warning.** The intake auditor raises leakage alerts for columns that are perfect
post-outcome functions of the target (e.g. `target`-derived KPIs). Alerts are advisory:
analysts must mask these in **Targets & Exclusions** before Studio 06.

---

## Studio 01 — Cleaning

### 11-Stage Pipeline

The cleaner applies eleven named stages in a fixed order, identically in `fit()` and
`transform()`, so that the test partition can be transformed without refitting:

1. `clean_strings` — HTML stripping, whitespace normalization
2. `standardize_missing_tokens` — `{"N/A","NA","null","","?"}` → `NaN`
3. `infer_and_cast_types`
4. `replace_nonfinite_with_nan` — $\{+\infty, -\infty\} \to \text{NaN}$
5. `apply_domain_bounds`
6. `drop_high_missing_columns` — drop columns with missing fraction
   $> \theta_{\text{miss}}$ (default $0.95$)
7. `drop_exact_duplicates`
8. `fuzzy_deduplicate` — near-duplicate threshold (default $0.97$ similarity)
9. `add_missing_indicators` — adds `_is_missing` flags (audit-only in Workbench)
10. `outliers`
11. `impute_missing`

### Outlier Fences (fit on train, applied to both partitions)

**IQR fence** (`data/cleaning.py:306-307`):

$$
[L, U] = \bigl[Q_1 - t \cdot \mathrm{IQR},\; Q_3 + t \cdot \mathrm{IQR}\bigr],
\qquad \mathrm{IQR} = Q_3 - Q_1
$$

**Z-score fence** (`data/cleaning.py:314-315`):

$$
[L, U] = \bigl[\bar{x} - t\,\sigma_x,\; \bar{x} + t\,\sigma_x\bigr]
$$

**MAD / scaled modified Z fence** (`data/cleaning.py:318-325`):

$$
\sigma_{\text{robust}} = 1.4826 \cdot \operatorname{MAD}(x),\qquad
[L, U] = \bigl[\operatorname{median}(x) \pm t \cdot \sigma_{\text{robust}}\bigr]
$$

The fence parameter $t$ (`outlier_threshold`) defaults to **1.5** for IQR/Z and is reused
as-is for MAD in `CleaningConfig`. Note the **asymmetry** with the intake audit: Studio 00's
intake uses $t = 3.5$ on the 0.6745-scaled score (a different constant), so a MAD fence at
$t=1.5$ in Studio 01 is much tighter than the intake flag. `CleaningConfig` also accepts
`"modified_zscore"` / `"robust_zscore"` as aliases mapped to `"mad"`.

`"percentile"` mode uses `lower_percentile` / `upper_percentile` quantiles directly.

**Action.** `CleaningConfig.outlier_action` controls clipping vs flagging. The Workbench
Studio 01 `Auto` / `Complete` modes flag for review; the SDK default is IQR with clipping.

---

## Studio 02 — Clustering, Anomaly & Mining

### Internal Validity Metrics (`evaluation/metrics.py::clustering_metrics`)

Noise labels ($-1$, produced by DBSCAN/OPTICS) are removed before metric computation.
The assigned submatrix must have between 2 and $n-1$ groups **and** at least one feature
with positive range; otherwise all three metrics return `None` rather than a fake value.

**Silhouette coefficient** (sampled to `SILHOUETTE_SAMPLE_LIMIT = 4000` rows):

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \in [-1, 1]
$$

where $a(i)$ is the mean intra-cluster distance and $b(i)$ the mean nearest-cluster distance.
When subsampling, at least one member of every cluster is retained so rare clusters are not
lost from the measured geometry; the sampler is seeded with `default_rng(42)`.

**Calinski–Harabasz index:**

$$
\mathrm{CH} = \frac{\mathrm{tr}(B_k) / (k-1)}{\mathrm{tr}(W_k) / (n-k)}
$$

where $B_k$ and $W_k$ are the between- and within-cluster scatter matrices. Reported only
when at least one row has positive distance to its centroid (else `None`).

**Davies–Bouldin index** (computed directly, not via sklearn):

$$
\mathrm{DB} = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i}
\frac{\sigma_i + \sigma_j}{\lVert c_i - c_j \rVert_2}
$$

with cluster scatter $\sigma_i$ = mean distance of members to centroid $c_i$. Returns
`None` if any two centroids coincide.

**Auto-$k$ selection** ranks candidate $k \in [k_{\min}, k_{\max}]$ by maximizing the
silhouette; the full curve (silhouette, CH, DB, inertia) is returned for review. Inertia
(`est.inertia_`) is populated only for centroid methods that expose it.

### Anomaly Detectors (`models/anomaly/detector.py`)

| Method | Score | Decision rule |
|---|---|---|
| `isolation_forest` | $s(x) = 2^{-E[h(x)]/c(n)}$ | contamination quantile |
| `lof` | local reachability density ratio | contamination quantile |
| `ocsvm` | signed distance to RBF boundary | `decision_function < 0` |
| `pca_recon` | $\lVert x - P x \rVert_2^2$ | reconstruction-error quantile |
| `mad` | $\lvert x - \operatorname{median}\rvert / (1.4826\,\mathrm{MAD})$ | $\lvert z \rvert > $ threshold |
| `zscore` | $(x - \bar{x})/\sigma_x$ | $\lvert z \rvert > $ threshold |
| `ensemble` | rank-average of the above | combined quantile |

The `ensemble` default combines `["isolation_forest", "lof", "pca_recon", "mad"]`.

### Data Mining

**Apriori lift:**

$$
\mathrm{lift}(A \Rightarrow B) = \frac{P(A \cap B)}{P(A)\,P(B)}
$$

**Subgroup WRAcc:**

$$
\mathrm{WRAcc}(S) = \frac{\lvert S \rvert}{N}\bigl(p_S - p_0\bigr)
$$

with $p_S$ the positive rate inside subgroup $S$ and $p_0$ the base rate.

---

## Studio 03 — Universal Diagnostics & Baselines

### Variance Inflation Factor

$$
\mathrm{VIF}_j = \frac{1}{1 - R_j^2}
$$

where $R_j^2$ is from regressing predictor $j$ on the remaining predictors. \Thresholds: $< 5$ acceptable, $5$–$10$ regularize, $> 10$ severe. \`compute_vif_diagnostics` reports per-predictor tolerance ($1 - R_j^2$) and condition
indicators alongside VIF.

### Tail Risk (`evaluation/metrics.py::financial_metrics`)

All risk metrics operate on **signed one-period returns**; VaR and expected shortfall
represent losses as positive numbers.

**Historical VaR / CVaR (expected shortfall):**

$$
\mathrm{VaR}_{\alpha} = -Q_{\alpha}(r), \qquad
\mathrm{CVaR}_{\alpha} = -\mathbb{E}\bigl[r \mid r \le -\mathrm{VaR}_{\alpha}\bigr]
$$

**Sortino ratio** uses the authoritative **Target Downside Deviation** (Sortino & Price 1994;
Rollinger & Hoffman 2013), dividing squared shortfalls by the **full** observation count $N$,
not the count of losing periods:

$$
\mathrm{TDD} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \bigl(\min(0, r_i - \mathrm{MAR})\bigr)^2},
\qquad
\mathrm{Sortino} = \frac{\bar{r} - \mathrm{MAR}}{\mathrm{TDD}} \cdot \sqrt{p_y}
$$

**Sharpe** uses $\sigma_r$ with Bessel correction ($\mathrm{ddof}=1$) and the same annualization:

$$
\mathrm{Sharpe} = \frac{\bar{r} - r_f}{\sigma_r} \cdot \sqrt{p_y}
$$

**Max drawdown** is computed in log space from $W_0 = 1$:

$$
\mathrm{DD}_t = 1 - \exp\bigl(\ell_t - \max_{s \le t} \ell_s\bigr),
\quad \ell_t = \textstyle\sum_{i \le t} \log(1 + r_i)
$$

A return $r_i \le -1$ (total wipe-out) forces $\mathrm{MaxDD} = -1$ and $\mathrm{CAGR}=-1$.

**Exact geometric CAGR:**

$$
\mathrm{CAGR} = \exp\!\Bigl(\frac{p_y}{T}\,\ell_T\Bigr) - 1
$$

**Calmar** (Young 1991): $\mathrm{Calmar} = \mathrm{CAGR} / \lvert \mathrm{MaxDD} \rvert$.

---

## Studio 04 — EDA & Hypothesis Lab

### Multiple-Testing Corrections (`eda/statistics.py::adjust_p_values`)

Given observed finite $p$-values $p_{(1)} \le \cdots \le p_{(m)}$:

**Bonferroni** (family-wise error control):

$$
p^{\text{adj}}_i = \min(1,\; m\, p_i)
$$

**Holm** (step-down; monotone enforced in ascending order):

$$
p^{\text{adj}}_{(i)} = \min\Bigl(1,\; \max_{j \le i}\bigl[(m-j+1)\,p_{(j)}\bigr]\Bigr)
$$

**Benjamini–Hochberg** (FDR step-up):

$$
p^{\text{adj}}_{(i)} = \min_{j \ge i}\Bigl(1,\; \min\bigl(1,\; p_{(j)}\, m / j\bigr)\Bigr)
$$

implemented as a running minimum from $i=m$ down to $1$. Non-finite or out-of-range inputs
return `NaN` and do not participate in $m$.

### Effect Size

**Cohen's $d$** with pooled SD (`cohens_d`):

$$
d = \frac{\bar{x}_A - \bar{x}_B}{s_{\text{pooled}}}, \qquad
s_{\text{pooled}} = \sqrt{\frac{(n_A-1)s_A^2 + (n_B-1)s_B^2}{n_A + n_B - 2}}
$$

Requires $n_A, n_B \ge 2$; returns $0$ when $s_{\text{pooled}} = 0$.

**Interpretation bands:** $\lvert d \rvert \ge 0.8$ large, $0.5$ medium, $0.2$ small.

### Correlation

Pearson $r$, Spearman $\rho$, Kendall $\tau$ and **distance correlation**
(`distance_correlation`) are available. **Cramér's $V$** for categorical pairs uses the
*uncorrected* Pearson $\chi^2$ (`cramers_v_pearson`) — no Yates correction, no Bergsma bias
correction. Compare $V$ only across identical contingency tables; the stacked-composition
chart may bin or pool levels. Its separate $p$-value uses Yates correction on $2 \times 2$
tables, while sparse $2 \times 2$ tables fall back to Fisher's exact test in the ledger.

### Power / Sample Size

`two_sample_power_sample_size` uses the normal approximation

$$
n = \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2}{d^2}
$$

**only as a starting guess** for the per-group sample size at a given effect size $d$.
It then finds the smallest integer $n \ge 2$ satisfying the **exact non-central-$t$ power**
$P\bigl(\lvert T_{2n-2,\,\delta} \rvert > t_{1-\alpha/2,\,2n-2}\bigr) \ge$ power with
$\delta = d\sqrt{n/2}$. Both are returned: `n_per_group` (the exact non-central-$t$
solution) and `normal_approx_n_per_group` (the formula above). The normal form
systematically under-sizes at moderate-to-large $d$.

---

## Studio 05 — Feature Engineering & Selection

### Yeo–Johnson Transformation

For $\lambda \neq 0$:

$$
\psi(y, \lambda) =
\begin{cases}
\dfrac{(y+1)^{\lambda} - 1}{\lambda}, & y \ge 0 \\
-\dfrac{(-y+1)^{2-\lambda} - 1}{2-\lambda}, & y < 0
\end{cases}
$$

$\lambda$ is estimated by maximum likelihood (scikit-learn `PowerTransformer`).

### Mutual Information

$$
I(X;Y) = \iint p(x,y) \log \frac{p(x,y)}{p(x)\,p(y)}\, dx\, dy
$$

estimated non-parametrically; the F-test uses

$$
F = \frac{\mathrm{SS}_{\text{between}} / (k-1)}{\mathrm{SS}_{\text{within}} / (N-k)}
$$

### Selectors

Variance threshold, correlation filter, mutual information, $\chi^2$, ANOVA $F$, L1-Lasso
(with standardized predictors so $\lVert \beta \rVert_1$ penalizes all coefficients equally),
tree importance, RFE, plus **4-Method Consensus** (intersection of the top-$k$ sets from
four base selectors). When a Split Lock is active, ranking runs on the training partition.

---

## Studio 06 — AutoML, Non-Parametric & Deep Learning

### Five Non-Parametric Analytical Models (`models/nonparametric.py`)

**1. Penalized B-Spline GAM.** Additive decomposition

$$
\hat{y}(x) = \beta_0 + \sum_{j=1}^{p} f_j(x_j),
\qquad
f_j(x_j) = \sum_{m=1}^{M_j} w_{jm} B_{jm}(x_j)
$$

with $B$-spline basis $B_{jm}$ over **quantile** knots (`SplineTransformer(knots="quantile")`,
`extrapolation="linear"`, `include_bias=False`). Fitted by penalized ridge:

$$
\hat{w} = \arg\min_w \lVert y - B w \rVert_2^2 + \alpha \lVert w \rVert_2^2
$$

Defaults: `n_knots=5`, `degree=3`, `alpha=2.0` (floored at $10^{-4}$).
Guards: `effective_knots = min(n_knots, max(3, n//10))` and
`effective_degree = min(degree, max(1, effective_knots - 1))`. The penalty $\alpha$ is
selected from $\{0.2, 1.0, 5.0, 20.0\}$ by inner-holdout MSE, only for regression and
$n \ge 25$; classification wraps the basis in penalized logistic regression with
$C = 1/\max(\alpha, 0.05)$, `max_iter=1000`.

**Effective degrees of freedom** (reported as `effective_df_`):

$$
\mathrm{EDF} = \operatorname{tr}\!\Bigl( B \bigl(B^{\!\top} B + \alpha I\bigr)^{-1} B^{\!\top} \Bigr),
\qquad \text{floored at } 1.0
$$

with fallback to the raw basis count $\lvert B \rvert$ (basis columns) if the trace is unavailable.

**2. Nadaraya–Watson Gaussian kernel smoother:**

$$
\hat{y}(x) = \frac{\sum_{i=1}^{n} K_h(x - x_i)\, y_i}{\sum_{i=1}^{n} K_h(x - x_i)},
\qquad
K_h(u) = \exp\Bigl(-\frac{\lVert u \rVert_2^2}{2 h^2}\Bigr)
$$

Computed in **standardized** space. Bandwidth default is the Silverman multivariate
rule-of-thumb on standardized $X$:

$$
h_0 = \max\!\Bigl(0.25,\; n^{-1/(d+4)}\sqrt{\max(d, 1)}\Bigr)
$$

then refined on the grid $h_0 \cdot \{0.35, 0.6, 1.0, 1.6, 2.5\}$, scored by holdout
$R^2$ (regression) or weighted-F1 (classification), and finally rounded to 4 decimals.
Auto-tuning runs only when `bandwidth=None` and $n \ge 20$; an explicit
`bandwidth > 0` bypasses tuning entirely.

Inference caps reference anchors at `max_anchors = 800` (min 50, deterministic
pre-scaling subsample) for $O(N)$ prediction. Kernel weights are computed in
**log-sum-exp stabilized** form to avoid underflow, with
$\text{denom} = \max(2h^2, 10^{-8})$ and the degenerate-denominator guard
$\sum_i w_i \le 10^{-12} \Rightarrow \sum_i w_i := 1$. The pairwise squared distance uses
the algebraic identity
$\lVert a-b \rVert^2 = \lVert a \rVert^2 + \lVert b \rVert^2 - 2 a^{\!\top} b$.

**Effective degrees of freedom** of the smoother. The code reports

$$
\mathrm{EDF} = \sum_{i=1}^{N} \frac{1}{\max\bigl(\sum_{j=1}^{N} K_h(x_i - x_j),\; 1\bigr)}
$$

i.e. each anchor's row sum is **floored at $1$** before inversion, so $\mathrm{EDF} \le N$ and
terminates at $N$ in the sparse/degenerate regime. This is **not** the raw smoother trace
$\sum_i 1/S_{ii}$ (which would diverge as $N$ grows); it is the floored variant implemented in
`models/nonparametric.py` and is reported as a bounded complexity diagnostic. Fallback to
$\sqrt{N_{\text{anchors}}}$ (minimum $1$) if the trace computation raises.

Classification uses the normalized-weight class mass
$p(c \mid x) = \sum_i \bar{w}_i \, \mathbf{1}[y_i = c]$.

**3. RBF Kernel Ridge (RKHS):**

$$
\hat{y}(x) = \sum_{i} \alpha_i \exp(-\gamma \lVert x - x_i \rVert^2),
\qquad
\boldsymbol{\alpha} = (K + \alpha \lambda I)^{-1} y
$$

Defaults: `alpha=0.5` (floored $10^{-4}$), $\gamma = 1/d$ when not supplied.
When `gamma is None` and $n \ge 25$, $\gamma$ is selected from
$(1/d) \cdot \{0.25, 1, 3\}$ crossed with $\alpha \in \{0.05, 0.5, 2.0\}$ by holdout MSE.
Anchors are capped at `max_anchors = 800`; the kernel and its solve are delegated to
`sklearn.kernel_ridge.KernelRidge(kernel="rbf")`.

**4. Distance-Weighted $k$-NN.** Delegates to
`sklearn.neighbors.KNeighborsClassifier/Regressor(weights="distance")` on standardized $X$
— i.e. inverse-distance weighting with sklearn's own convention:

$$
\hat{y}(x) = \frac{\sum_{i \in \mathcal{N}_k(x)} y_i / d(x, x_i)}{\sum_{i \in \mathcal{N}_k(x)} 1 / d(x, x_i)},
\qquad d(x, x_i) = \lVert x - x_i \rVert_2
$$

When `n_neighbors=None` (default 11 at the suite level), $k$ is selected from
$\{3, 5, 9, 15\}$ on the inner split ($n \ge 25$); the fitted default is
`fitted_k_ = 5`, floored at $\max(1, n-1)$.

**5. Isotonic Monotonic (PAVA).**
`IsotonicRegression(increasing=sign(\rho^*), out_of_bounds="clip")` is fit on the
**single strongest-Spearman column**:

$$
j^* = \arg\max_{j} \bigl\lvert \operatorname{Spearman}(x_j, y) \bigr\rvert,
\qquad \text{direction} = \operatorname{sign}(\rho^*_{j^*})
$$

Constant columns (std $\le 10^{-12}$) are skipped; up to 12 representative
`X_thresholds_` / `y_thresholds_` steps are returned.

### CV Harness

`NonParametricAnalyticalSuite.run` uses `cv_folds` collapsed to
$k = \max(2, \min(\text{cv}, 5, n/4))$ (else 2) with the leakage-safe splitter.
The leaderboard primary metric is weighted-F1 (classification) or $R^2$ (regression).
Lift over the parametric reference uses `cv_lift_threshold = 0.015`.
Classification excludes RBF kernel ridge and isotonic (both are regression-only here).

### Leakage Discipline

All five models obtain hyperparameters from an **independent inner validation split**
(`_ValidationData`, `_leak_free_val_split`); scalers and basis/knots are fit on inner-train
only. The selection score and the reported `effective_df_` come from that inner split. This
is the fix for the historical "fit preprocessing before the evaluation split" defect.

### Mandatory Baselines & Lift

Every comparison path reports lift over the strongest baseline:

$$
\mathrm{lift} = \frac{\text{score}_{\text{model}} - \text{score}_{\text{best baseline}}}{|\text{score}_{\text{best baseline}}|}
$$

Primary metric: **weighted F1** for classification, **RMSE** for regression. Optional
adapters' internal search tables are **not** cross-backend tournament scores.

### Deep Benchmark (`models/deep/*.py`)

All Torch trainers use `AdamW` + `CosineAnnealingLR(T_max=epochs)` unless noted.

| Model | Loss | Optimizer | Key hard-coded constants |
|---|---|---|---|
| **TabularTransformer (FT-Transformer)** | CE / MSE | AdamW(lr=$10^{-2}$, wd=$10^{-4}$), cosine | `d_model=32, n_heads=4, n_layers=2, epochs=50`; grad-clip **2.0**; attn scale $1/\sqrt{d_{\text{head}}}$; Pre-Norm GEGLU FFN width $4 d_{\text{model}}$, dropout 0.1; batch $\min(128, \max(16, n))$ |
| **TabNet** | CE/MSE $+ \lambda_{\text{sparse}} m_{\text{loss}}$ | AdamW(lr=$1.5{\times}10^{-2}$, wd=$10^{-4}$), cosine, clip 2.0 | mask entropy $m_{\text{loss}} = \frac{1}{S}\sum_s \mathbb{E}[-m_s \log(m_s + 10^{-10})]$, `lambda_sparse = 10^{-3}`, `gamma = 1.5`, Sparsemax; NumPy fallback has **no** mask loss |
| **ResNet-Tabular** | CE / MSE | AdamW(lr=$3{\times}10^{-3}$, wd=$10^{-4}$), cosine, clip 2.0 | `d_main=256, d_hidden=256, n_blocks=10`, dropouts (0.2, 0.1), epochs 50, batch 128; residual block BN→Linear→SiLU→Drop→Linear→Drop |
| **MLP** | CE / MSE | AdamW(lr=$10^{-2}$, wd=$10^{-4}$); **no grad-clip** | `hidden=(64,32)`, dropout 0.1 (inverted), epochs 80, batch 64 |
| **CNN-1D** | CE / MSE | Torch: plain `Adam(lr=$10^{-2}$)`, **no wd / scheduler / clip** | epochs 40; NumPy multi-kernel `Conv→ReLU→{GAP,GMAX}` + MLP head `hidden=(32,)` |
| **GNN (GCN / GraphSAGE / GAT)** | CE / MSE | AdamW(lr=$10^{-2}$, wd=$5{\times}10^{-4}$), 60 epochs, no scheduler | `hidden=32, n_heads=4`; GCN norm $\hat{A}=D^{-1/2}(A+I)D^{-1/2}$; GraphSAGE $\hat{A}=D^{-1}A$ with $\mathrm{relu}([h \Vert \hat{A}h]W)$; kNN graph symmetrized $\max(A, A^{\!\top})$ |

**Variational Graph Autoencoder** (link prediction) maximizes the ELBO

$$
\mathcal{L} = \underbrace{\|A\|_0 \cdot \mathrm{BCE}(\sigma(Z Z^{\!\top}), A)}_{\text{reconstruction}}
\; - \; \underbrace{\frac{\mathrm{KL}(q(Z \mid X, A) \,\Vert\, p(Z))}{N^{2}}}_{\text{regularizer}}
$$

with `hidden=32, embedding=32, epochs=80` and a Watts–Strogatz fallback when no adjacency
is supplied.

### Mandatory Baselines & Lift

Every comparison path reports lift over the strongest baseline
(`BaselineBenchmarkSuite` / `strongest_scored_reference`):

$$
\mathrm{lift} =
\begin{cases}
\text{score}_{\text{model}} - \text{score}_{\text{best baseline}}, & \text{classification (higher better)} \\
\text{score}_{\text{best baseline}} - \text{score}_{\text{model}}, & \text{regression / RMSE (lower better)}
\end{cases}
$$

Primary metric: **weighted F1** for classification, **RMSE** for regression (hard-coded in
`AutoMLPipelineSearch`).

**Paired confidence interval for lift** (`evaluation/paired_comparison.py`): percentile
bootstrap with **2000 draws** and a Bonferroni tail
$= (1 - \text{conf}) / (2 \cdot \text{comparisons})$; `supports_improvement` requires
the lower bound $> 0$. It is gated to $20 \le n \le 10\,000$ aligned holdout predictions
and `split_strategy \in \{\text{random}, \text{stratified}\}`; weighted-F1 needs at least
two classes with $\ge 3$ observed rows each. Small, dependent, or unspecified holdout
designs return **no** row-bootstrap interval. Stratified classification resamples within
classes.

### AutoML Search Budget & Backends

Native search splits the `time_budget_seconds` budget (default 90 s in the search class,
60 s at the hub): classical cut-off **0.55·B**, deep entry **0.50·B**, deep cut-offs
**0.75·B** then **0.80·B**, HPO entry **0.85·B**, HPO sub-budget $\max(5, 0.2 B)$.
Registered native engine IDs are `omniforge_native`, `multi_layer_stacker`,
`evolutionary`, `meta_bayesian`; optional adapters: AutoGluon, TPOT, H2O, Auto-sklearn,
FLAML.

**C3 Green-AI Pareto budgets.** `max_carbon_grams_co2e` and `max_inference_latency_ms`
reject a candidate when measured
$\text{carbon}\_{\text{gco2e}} > \text{max}$ or
$\text{latency}\_{\text{ms/1k}} = (\text{elapsed\_s}/n) \times 10^{6} > \text{max}$
(measured on $\le 1000$ validation rows). The selection objective is 3-D Pareto
$(\text{metric}, -\text{latency}, -\text{carbon})$ with strict domination.

Bayesian HPO space (top-$k$ trees): RF/ET `n_estimators \in [50, 220]`,
`max_depth \in [3, 12]`; GBM `n_estimators \in [50, 220]`,
`learning_rate \in [0.02, 0.2]` (log), `max_depth \in [3, 8]`;
`max_trials = tune_trials` on inner CV $\max(2, \min(3, \text{cv}))$ at
`test_size = 0.20`. Gradient-boosting candidates auto-upgrade to
`HistGradientBoosting(max_iter=100)` when $n > 3000$ and no HPs are set.

Ensembling: top-3 deep-cloned candidates → soft/hard **Voting** ensemble (only when
`enable_ensembling` and $\ge 2$ fitted).

**Multi-layer stacking** (`multi_layer_stacker`): layer-1 GBM/LightGBM folds; layer-2
`LogisticRegression(C=0.5, max_iter=500)` on out-of-fold predictions, combined by
**Caruana greedy weighted ensemble**.

**Evolutionary search**: `population_size=10, generations=4, cv_folds=3`; genome
$\text{param\_strength} \sim U(0.15, 0.95)$; HGB `max_iter = 50 + 120 s`,
`lr = 0.03 + 0.15 s`; LogReg $C = 0.1 + 5 s$; Ridge $\alpha = 0.1 + 10 s$;
PCA `n_components = 0.95`; mutation probabilities 0.25 / 0.20.

**Meta-Bayesian warm start**: 14 meta-features (including
`mean_abs_skewness > 1.5 \Rightarrow\ \text{RobustScaler}`); landmarking via
`cross_val_score(cv=2)` on a decision-tree stump; a 2-model portfolio
(HistGBM Fast 120/0.08 and Deep 200/depth-8/0.05).



### Single-Row & Batch Scoring

Trained models retain a fitted input schema with the workspace. Both scoring endpoints
apply the identical preparation and encoder policy used in training; blank/omitted numeric
inputs follow the model's fitted median; unknown categories follow the trained encoder's
policy. Invalid numeric/datetime values return **HTTP 422**, never a silent zero.

### Background AutoML Jobs

`async_job: true` on `POST /s06/automl` returns a job id; poll
`GET /jobs/{job_id}` or cancel via `POST /jobs/{job_id}/cancel`. Queued jobs cancel
immediately; running jobs that opt into cooperative cancellation return **202**
(`cancelling`) and stop at the next checkpoint. Once publication begins, the endpoint
returns **409**. A full queue returns **429** with `Retry-After`. State is per-process:
multi-worker deployments need sticky routing or a shared workspace implementation.

---

## Studio 07 — Responsible AI

### SHAP Values

Shapley attribution for feature $j$ in feature set $F$:

$$
\phi_j = \sum_{S \subseteq F \setminus \{j\}}
\frac{\lvert S \rvert!\,(\lvert F \rvert - \lvert S \rvert - 1)!}{\lvert F \rvert!}
\bigl[f(S \cup \{j\}) - f(S)\bigr]
$$

OmniForge uses a Monte-Carlo / KernelSHAP approximation with reported fidelity; per-row
local SHAP is sampled (`local_shap_sample_0`).

### Permutation Importance

$$
\mathrm{PI}_j = \frac{1}{B}\sum_{b=1}^{B}
\bigl[ \mathcal{L}^{(b)}_{\text{perm}(j)} - \mathcal{L}^{(b)} \bigr]
$$

with $B$ repeats; features are permuted independently and the metric degradation is averaged.

### Fairness Metrics

**Disparate Impact (4/5ths rule):**

$$
\mathrm{DI} = \frac{\min_g r_g}{\max_g r_g}, \qquad r_g = P(\hat{Y}=1 \mid A = g)
$$

so $\mathrm{DI} \le 1$ by construction. The four-fifths (80%) rule is an adverse-impact
**screen on the lower bound**: the auditor raises a violation **only** when
$\mathrm{DI} < 0.80$ (`evaluation/fairness.py`; `disparate_impact_min = 0.80`). There is
**no upper bound** — $\mathrm{DI} = 1$ (parity) is never flagged. The customary
$[0.80, 1.25]$ band quoted in policy documents refers to the reciprocal orientation
$P(\hat{Y}=1\mid A=\text{unprivileged}) / P(\hat{Y}=1\mid A=\text{privileged})$, which can
exceed 1; it is a reference convention, **not** an enforced threshold here.

**Demographic Parity difference:**
$\Delta_{\text{DP}} = P(\hat{Y}=1 \mid A=a) - P(\hat{Y}=1 \mid A=b)$.

**Equalized Odds** requires equal true-positive **and** false-positive rates across groups:
$P(\hat{Y}=1 \mid Y=y, A=a) = P(\hat{Y}=1 \mid Y=y, A=b)$ for $y \in \{0,1\}$.

Mitigation guidance is available but not automatically applied:

**Kamiran–Calders reweighing** (`evaluation/fairness.py`):

$$
w_{s,y} = \frac{P(s)\,P(y)}{P(s, y)}
$$

**Auditor thresholds** (defaults): `disparate_impact_min = 0.80`,
`demographic_parity_max = 0.10`, `equalized_odds_max = 0.10`. The implemented DI is the
**ratio of min to max group selection rate**, $\mathrm{DI} = \min_g r_g / \max_g r_g$
(returning **1.0** when $\max_g r_g \le 10^{-12}$, following Fairlearn parity). It has
**no upper bound**: DI $> 1$ is not flagged. Demographic-parity difference is
$\max_g r_g - \min_g r_g$; equalized-odds difference is
$\max\bigl(\max_g \mathrm{TPR}_g - \min_g \mathrm{TPR}_g,\
\max_g \mathrm{FPR}_g - \min_g \mathrm{FPR}_g\bigr)$ and is deliberately **NaN** when any
group lacks positives or negatives.

**Statistical parity test.** Two groups use Fisher's exact test; three or more use Pearson
$\chi^2$ (uncorrected) with a Monte-Carlo fallback
(`n_resamples = 9999`, `seed = 42`) when any expected frequency is $< 5$; significance at
$p < 0.05$.

**Group threshold post-processing.** DP: quantile threshold at $1 -$ target rate
(target $\in [0.05, 0.95]$). Equalized odds / equal opportunity: grid
`linspace(0.02, 0.98, 193)` refined on an $18 \times 14$ TPR/FPR lattice with loss
$\lvert \mathrm{TPR} - \text{target} \rvert + \lvert \mathrm{FPR} - \text{target} \rvert
+ 0.05\,\text{err}$ (equalized odds); equal opportunity drops the FPR term. Selection-rate
confidence intervals use Bonferroni Clopper–Pearson (unclustered) or Bonferroni weighted
Hoeffding (clustered).

### Friedman–Nemenyi (`eda/statistics.py::friedman_nemenyi_test`)

Omnibus decision uses the **Iman–Davenport** approximation:

$$
F = \frac{(N-1)\,\chi^{2}_{F}}{N(k-1) - \chi^{2}_{F}}
\;\sim\; F\bigl(k-1,\ (k-1)(N-1)\bigr),
\qquad \text{significant iff } p_F < \alpha
$$

Average ranks come from `rankdata(-row)`. The **Nemenyi critical difference**:

$$
CD = q_{\alpha} \sqrt{\frac{k(k+1)}{6N}},
\qquad
q_{\alpha} = \frac{\Phi^{-1}_{\text{studentized-range}}(1 - \alpha,\, k,\, \infty)}{\sqrt{2}}
$$

A pairwise difference is flagged only when the omnibus is significant **and**
$\lvert \Delta \bar{R} \rvert > CD$. Ordinary overlapping CV folds are **not** independent
benchmark datasets — treat flags as post hoc indications, not confirmatory tests.

### Interpretability (`evaluation/interpretability.py`)

| Method | Estimator | Defaults |
|---|---|---|
| Permutation importance | $\text{imp}_j = \text{mean}_r\,[s(X) - s(X_{\pi_j})]$, std `ddof=1` | `n_repeats=5`, `random_seed=42` |
| Monte-Carlo Shapley (local) | $\hat{\phi}_j = \tfrac{1}{n}\sum_s \bigl[f(z^{(s, \pi_j \le j)}) - f(z^{(s, \pi_j < j)})\bigr]$ | `n_samples=64`, background $\min(N, 50)$ |
| LIME | $z = \sigma \odot \epsilon$, $\epsilon \sim \mathcal{N}(0, 0.35^2)$; $w = \sqrt{\exp(-\lVert z \rVert^2 / \sigma_w^2)}$, $\sigma_w = 0.75\sqrt{p}$; weighted ridge in standardized coords | `n_perturbations=200` (min 10), `ridge_alpha=1.0` |
| PDP / ICE | grid `linspace(q05, q95, res)`; $\text{pdp} = \mathbb{E}_{\text{rows}} f(x_{-j}, g)$, std = ICE dispersion | `grid_resolution=15`, capped at first **200** rows |
| Counterfactual (Wachter/DiCE) | $\min \sum_j \lvert \Delta_j \rvert / \mathrm{MAD}_j$ with $\mathrm{MAD}_j = 1.4826 \cdot \text{median}(\lvert x_j - m_j \rvert)$; tie-break $L_1 + 0.01 \cdot \text{sparsity}$ | `n_candidates=400`, half masked to $\le \min(1, 2/p)$ non-zero edits |
| Attributions diff | paired sign-flip permutation test on $\bar{\Delta} = \text{mean}_j (\phi^A_j - \phi^B_j)$ | `n_permutations=500`, $\alpha = 0.05$ |

**Calibration** (`evaluation/metrics.py`): ECE $= \sum_b \frac{n_b}{n}
\lvert \overline{\text{acc}}_b - \overline{\text{conf}}_b \rvert$ and
MCE $= \max_b \lvert \cdot \rvert$ over $b = \max(2, \text{n\_bins})$ quantile bins;
Brier decomposition = reliability − resolution + uncertainty
($\text{uncertainty} = p(1-p)$). Calibrators: **temperature scaling** by bounded scalar
minimization of NLL on `bounds=(-3.0, 3.5)`; **Platt** = LR on log-odds `[-0.5, 0.5]`;
**isotonic** on `[10^{-6}, 1 - 10^{-6}]`. Conformal explanation clips
`alpha \in [10^{-6}, 0.999999]`.

---

## Studio 08 — Forecasting, Causal, Optimization & Simulation

### Causal ATE — AIPW (Doubly Robust)

$$
\hat{\tau}_{\text{AIPW}} = \frac{1}{n}\sum_{i=1}^{n}
\Bigl[
\hat{\mu}_1(X_i) - \hat{\mu}_0(X_i)
+ \frac{T_i\,(Y_i - \hat{\mu}_1(X_i))}{\hat{e}(X_i)}
- \frac{(1-T_i)(Y_i - \hat{\mu}_0(X_i))}{1 - \hat{e}(X_i)}
\Bigr]
$$

Its SE is $\mathrm{sd}(\psi_i,\ \mathrm{ddof}{=}1)/\sqrt{n}$ over the fitted efficient
influence scores — a normal approximation with **different inferential assumptions** from
the bootstrap intervals used by IPW and the meta-learners; the two are not interchangeable.

**Cross-fitting.** AIPW cross-fits with `StratifiedKFold(n_splits=min(5, max(2, min_arm/3)))`
when the smaller arm has $\ge 4$ rows, else uses in-sample nuisance predictions. Outcome
models are `Ridge(alpha=1)` on standardized $X$; the propensity model is
`LogisticRegression(C=1.0, max_iter=500)`.

**Propensity handling.** IPW, AIPW, PSM and the X-learner clip raw propensities to
$[0.05, 0.95]$ (`_PROPENSITY_CLIP_BOUNDS`) and report `propensity_clipped_share` for the
scores actually used (out-of-fold when AIPW cross-fits). Clipping caps scores; it does not
drop rows.

**IPW** is the Hájek / stabilized form
$\hat{\mu}_1 = \frac{\sum T_i Y_i / \hat{e}_i}{\sum T_i / \hat{e}_i}$,
$\hat{\mu}_0 = \frac{\sum (1 - T_i) Y_i / (1 - \hat{e}_i)}{\sum (1 - T_i) / (1 - \hat{e}_i)}$,
with effective sample size $\mathrm{ESS} = (\sum w)^2 / \sum w^2$ and a **non-parametric
bootstrap** SE (`bootstrap_rounds = 40`, ddof=1).

**DML** is Robinson partialling-out on 5-fold (or $\min(5, n/10)$) KFold with
`GradientBoostingRegressor(max_depth=3, n_estimators=60)` nuisances:

$$
\hat{\theta} = \frac{\langle \tilde{T}, \tilde{Y} \rangle}{\langle \tilde{T}, \tilde{T} \rangle},
\qquad
\mathrm{SE} = \sqrt{\frac{n}{n-1} \sum_i (\tilde{T}_i \varepsilon_i)^2}\, /\, \langle \tilde{T}, \tilde{T} \rangle
$$

(HC1 Neyman-orthogonal). **IV-2SLS** reports the first-stage partial $R^2$ and partial $F$,
uses HC1 structural residuals on the **actual** treatment, and warns of a weak instrument
when partial $F <$ **16.38** (Stock–Yogo 10% maximal-IV-size critical value, for
**1 endogenous regressor and 1 excluded instrument**; the critical value changes with the
number of instruments). Meta-learners
(S/T/X) use `RandomForestRegressor(n_estimators=80, max_depth=6)`; the X-learner
propensity-weights $ps \cdot \tau_0 + (1 - ps) \tau_1$ with a bootstrap SE.

**Covariate balance** uses the standardized mean difference
$\mathrm{SMD} = \lvert \bar{x}_1 - \bar{x}_0 \rvert / \sqrt{0.5 (v_1 + v_0)}$ (weighted for
IPW/AIPW); balance is declared achieved when $\max \mathrm{SMD} < 0.10$. The overlap
diagnostic reports unclipped in-sample propensity ranges per arm without claiming positivity.

**PSM variance** uses the one-nearest-neighbour Abadie–Imbens population variance expression
with a **conditional SATE floor**:

$$
\mathrm{SE}_{\text{reported}} = \sqrt{\max(V_{\text{PATE}},\; V_{\text{SATE}},\; 0)}
$$

This is conservative (98.5% coverage for a nominal 95% interval in the audited simulation)
but does not apply the Abadie–Imbens (2016) estimated-propensity correction; coverage is
not guaranteed.

**Cinelli–Hazlett (2020) OVB robustness values:**

$$
t = \frac{\lvert \hat{\tau} \rvert}{\mathrm{SE}}, \quad
R^2_{Y \sim T \mid X} = \frac{t^2}{t^2 + \mathrm{dof}}, \quad
f_y = \frac{t}{\sqrt{\mathrm{dof}}}, \quad
f_q = q f_y
$$

$$
RV_q = \frac{1}{2}\Bigl(\sqrt{f_q^{4} + 4 f_q^{2}} - f_q^{2}\Bigr)
$$

$$
RV_{q,\alpha} = \frac{1}{2}\Bigl(\sqrt{f_{q,\alpha}^{4} + 4 f_{q,\alpha}^{2}} - f_{q,\alpha}^{2}\Bigr),
\quad
f_{q,\alpha} = \max\Bigl(0,\; f_q - \frac{t_{1-\alpha/2,\,\mathrm{dof}}}{\sqrt{\mathrm{dof}}}\Bigr)
$$

$RV_q$ is the minimum partial $R^2$ an unobserved confounder must share with **both**
treatment and outcome to reduce the estimate by fraction $q$; $RV_{q,\alpha}$ the minimum to
render it statistically insignificant. "Robust to moderate confounding" is reported when
$RV_{q,\alpha} \ge 0.05$.

**Refutations** are heuristic sensitivity checks, not hypothesis tests. Their tolerances use
$\max(\text{relative fraction of the fitted effect},\ \text{multiple of its SE})$; when no
positive SE exists the scale is $\sigma_y / \sqrt{n}$. The returned `tolerance` and
`tolerance_scale_basis` expose the decision rule.

**DiD (clustered):** for two-period designs with treatment fixed within cluster $g$,

$$
\hat{\tau}_{\text{DiD}} = (\bar{y}^{\text{post}}_{T} - \bar{y}^{\text{pre}}_{T})
- (\bar{y}^{\text{post}}_{C} - \bar{y}^{\text{pre}}_{C})
$$

with cluster-robust variance; the result flags when clustered uncertainty cannot be
estimated.

### Markowitz Mean–Variance (`optimization/solvers.py::optimize_portfolio`)

Minimizer of the negated risk-adjusted objective

$$
\min_{w} \; -\Bigl( w^{\!\top} \mu - \frac{\gamma}{2}\, w^{\!\top} \Sigma \, w \Bigr)
\quad \text{s.t.} \quad \mathbf{1}^{\!\top} w = 1, \;\; w_{\min} \le w \le w_{\max}
$$

with analytic gradient $-(\mu - \gamma \Sigma w)$, solved by
`scipy.optimize.minimize(method="SLSQP", ftol=10^{-12}, maxiter=500)` from an equal-weight
clipped start. Realized Sharpe $= (w^{\!\top}\mu - r_f) / \sqrt{w^{\!\top} \Sigma w}$
(`None` when volatility is zero or non-finite). Feasibility tolerance is
$10^{-9}$ (`_PORTFOLIO_FEASIBILITY_TOLERANCE`).

**Covariance estimators.** `covariance_estimator="ledoit_wolf"` is the default in
`OptimizationEngine.optimize_portfolio` (sample covariance in
`optimize_portfolio_history`): `sklearn.covariance.LedoitWolf()` yields
$\Sigma^{\text{LW}}$ and its shrinkage intensity $\delta$, tagged `ledoit_wolf_2004`.
A manual identity shrinkage is available via `shrinkage_alpha \in [0, 1]`:

$$
\Sigma \leftarrow (1 - \alpha)\,\Sigma + \alpha \cdot \frac{\operatorname{tr}(\Sigma)}{n}\, I
$$

**PSD projection:** symmetrize $0.5(\Sigma + \Sigma^{\!\top})$, eigendecompose, raise an
error if $\lambda_{\min} < -10^{-8}$, else clip $\lambda \leftarrow \max(\lambda, 0)$,
reconstruct $V \operatorname{diag}(\lambda) V^{\!\top}$ and re-symmetrize.

Other solvers: LP / MILP via HiGHS (`linprog` / `milp`, integrality codes 0 cont / 1 int /
2 semi-cont / 3 semi-int, feasibility $10^{-7}$ / $10^{-6}$); 0-1 knapsack via MILP
($x > 0.5$ selects); assignment via `linear_sum_assignment` ("scipy_hungarian");
transportation via LP supply/demand equalities; VRP via Clarke–Wright savings + 2-opt
(status `heuristic_feasible`); non-linear via SLSQP. `PortfolioHistory` converts prices
to simple returns $v[1:]/v[:-1] - 1$ (arithmetic, not annualized) and needs $\ge 2$
comparable intervals.

### Forecasting Tournament (`forecasting/engine.py`)

Entrants: baselines + `StatisticalForecaster` (ETS / Holt-Winters, ARIMA, Theta,
FourierProphet), `MLForecaster`, `DeepForecaster`, `FoundationForecaster`
(quantiles at $(\text{tail}, 0.5, 1-\text{tail})$), with `seasonal_period`,
`confidence_level = 0.95` and `gap`.

**Point metrics:** RMSE, MAE, sMAPE, and MASE

$$
\mathrm{MASE} = \frac{\mathrm{MAE}}{\text{mean}\bigl(\lvert y_t - y_{t-m} \rvert\bigr)}
$$

computed on `y_train_ref` only when $\text{len} > m$ and scale $> 10^{-9}$.

**Interval coverage:** $\hat{c} = \text{mean}[\mathbf{1}(lo \le y \le hi)]$ over rows
where both bounds are finite and $lo \le hi$.

**Diebold–Mariano (Harvey–Leybourne–Newbold 1997).** With loss differential
$d_t = \ell(e_{1,t}) - \ell(e_{2,t})$ and autocovariances
$\hat{\gamma}_k = \frac{1}{n}\sum_t d^c_t d^c_{t+k}$, lag truncation
$h = \min(\max(1, \text{horizon}), \max(1, n/2))$:

$$
\widehat{\mathrm{Var}}(\bar{d}) = \frac{\hat{\gamma}_0 + 2\sum_{k=1}^{h-1} \hat{\gamma}_k}{n}
$$

falling back to Newey–West Bartlett weights $\sum_k (1 - k/h)\hat{\gamma}_k$ (floored at
$\gamma_0 / (100 n)$) when the estimate is non-positive. The HLN corrected statistic is

$$
t_{\text{HLN}} = \sqrt{\frac{n + 1 - 2h + h(h-1)/n}{n}} \cdot \frac{\bar{d}}{\sqrt{\widehat{\mathrm{Var}}(\bar{d})}}
$$

with two-sided $p = 2\, t_{n-1}.\text{sf}(\lvert t \rvert)$.

**Rolling-origin interval calibration.** For each of up to **40** calibration origins the
champion is refit on `history[:origin]`, errors recorded by lead, and per-lead half-widths
frozen at the split-conformal quantile `widths[\text{lead}] = Q_{1-\text{conf}}(\text{err})`.
Calibration is **insufficient** when $(\text{counts} + 1) \cdot \text{conf} > \text{counts}$
— at the 95% level this requires **≥ 19** finite errors per lead.

**Interval score.** Miss $= \max(0, lo - y) + \max(0, y - hi)$; per-origin calibrated vs
native coverage and mean interval score with paired masking.

**Rolling-vs-fixed comparison** replays trailing-window quantiles (window = calibration
origins) without using the current window's outcomes; widths floor at
$\max(0.1 \times \text{initial}, \varepsilon)$ with EMA update
$\text{scale} \leftarrow 0.7\,\text{scale} + 0.3\,\text{score}$.

**Ensemble interval:** inverse-sMAPE-weighted top-3 point ensemble with approximate-normal
moment bounds $\sigma^{\text{lo}}_k = \max(\mu_k - lo_k, 0)/z$,
$\sigma^{\text{hi}}_k = \max(hi_k - \mu_k, 0)/z$, and
$\alpha_{\text{CI}} = \text{clip}(1 - \text{conf}, 10^{-4}, 0.5)$.

**Rolling CV** uses expanding-window `TimeSeriesSplit` on the top-3 by sMAPE (filtering
non-finite sMAPE) and reports `cv_rmse_std` (ddof=1), `cv_smape_mean/std`.

Native recursive ML forecast bands remain **heuristic**: one-step residual width scaled by
$\min(\sqrt{\text{step}}, 3)$ around a full-data refit — they are not split-conformal.

### Monte Carlo with Gaussian Copula (`simulation/engines.py`)

Per-input marginals are inverted through `stats.<dist>.ppf(u)` on
$u \in [10^{-9}, 1 - 10^{-9}]$; supported: normal, lognormal, uniform, triangular,
Poisson, beta. Defaults `n_simulations = 5000`, `random_seed = 42`.

**Gaussian copula.** Correlation is symmetrized and clipped
$R \leftarrow \text{clip}(0.5(R + R^{\!\top}), -1, 1)$ with unit diagonal. When inputs are
Spearman-correlated the Gaussian equivalent is

$$
\rho_G = 2 \sin\!\Bigl(\frac{\pi \rho_S}{6}\Bigr)
$$

This identity is **exact for Gaussian marginals**; it is an approximation when the true
(not Gaussian) copula differs (Kruskal 1958 / Clemen–Reilly 1999).

(Kruskal 1958 / Clemen–Reilly 1999). PSD is enforced by eigendecomposition with
$\lambda \leftarrow \max(\lambda, 10^{-6})$ and re-standardization to unit diagonal;
then $z \sim \mathcal{N}(0, \Sigma)$ and $u = \Phi(z)$.

**Latin-Hypercube strata** (no correlation matrix):
$u_{ij} = (i + \xi)/n$, $\xi \sim U(0,1)$, columns shuffled independently.

**Risk & sensitivity:** empirical tail risk (p05, CVaR95); tornado = per-input
$\operatorname{Spearman}(\text{sample}, \text{outcome})$ (0 if constant).

**Discrete-event (M/M/c):** priority-queue simulation with $\text{Exp}(1/\lambda)$
inter-arrivals and $\text{Exp}(1/\mu)$ service, utilisation
$\text{busy\_area}/(c \cdot T)$ and p95 wait; `horizon = 500`,
`end_policy \in \{\text{censor}, \text{drain}\}`.

**Agent-based diffusion:** Watts–Strogatz graph (`n=200, k, p=0.15`),
`initial_active = 0.05`, `transmission = 0.15`, `recovery = 0.05`.

**Digital twin:** Kalman predict/update with symmetrized posterior covariance
$0.5(P + P^{\!\top})$.

---

## Studio 09 — Specialized AI & C7 Twin MPC

### C7 Constrained Receding-Horizon MPC

The decision problem (`simulation/closed_loop.py`, docstring verified against code):

$$
u^{*}_{t:t+H} = \arg\min_{\{u_k, x_k\}}
\sum_{k=0}^{H-1}
\Bigl[ \lVert x_{k+1|t} - r_{t+k} \rVert^{2}_{Q}
     + \lVert u_{k} \rVert^{2}_{R} \Bigr]
$$

subject to

$$
\begin{aligned}
u_{\min} &\le u_k \le u_{\max} && \text{(hard input limits)}\\
x_{\min} &\le x_{k+1|t} \le x_{\max} && \text{(soft state bounds)}\\
x_{k+1|t} &= A\, x_{k|t} + B\, u_k, \qquad x_{0|t} = x_0 &&
\end{aligned}
$$

The **independent decision coordinates** are $(U, X)$ — the state trajectory is part of the
decision vector, and dynamics appear as $H$ equality constraints. Cost:

$$
J = \sum_{k} (x_{k+1} - r_k)^{\!\top} Q \,(x_{k+1} - r_k)
  + u_k^{\!\top} R\, u_k
$$

**Exact analytic gradient** (`_objective_grad`):

$$
\nabla_{X} J = 2\,(X - r)\,(Q + Q^{\!\top}), \qquad
\nabla_{U} J = 2\, U\,(R + R^{\!\top})
$$

**Stage 1 — hard-feasible QP.** SLSQP with dynamics equality constraints and their analytic
Jacobian; input limits are box bounds. Success requires convergence, dynamics residual
$\le 10^{-6}$ and state excess $\le 10^{-6}$.

**Stage 2 — soft state feasibility.** If Stage 1 fails, non-negative slack
$s_{k,j} \ge 0$ softens state bounds
($x_{\min} - s \le x_{k+1} \le x_{\max} + s$) with penalty

$$
J_{\text{soft}} = J + \rho \Bigl( \sum_j s_j + \sum_j s_j^2 \Bigr),
\qquad \rho = \texttt{slack\_penalty} \; (\text{default } 10^4)
$$

with gradient $\partial J_{\text{soft}} / \partial s_j = \rho (1 + 2 s_j)$. The objective
is rescaled by $\max(1, \lVert \nabla J_{\text{soft}}(z_0) \rVert_{\infty})$ to keep
SLSQP's line search numerically well-conditioned.

**Stage 3 — bounded relaxation.** If Stage 2 still fails, input/state bounds are relaxed by
at most **1.2×** (never beyond).

**Default twin** (`build_default_twin`) is the discretized double integrator:

$$
A = \begin{bmatrix} 1 & dt \\ 0 & 1 \end{bmatrix}, \quad
B = \begin{bmatrix} 0.5\,dt^{2} \\ dt \end{bmatrix}, \quad
C = \begin{bmatrix} 1 & 0 \end{bmatrix}
$$

Measurement assimilation uses the twin's Kalman filter. `stage_cost_state` is
`"prior_state"`: the reported stage cost uses the **prior** predicted state at each step.

### Survival

**Kaplan–Meier:** $\hat{S}(t) = \prod_{t_i \le t} \bigl(1 - d_i / n_i\bigr)$

**Cox proportional hazards:** $h(t \mid x) = h_0(t)\,\exp(\beta^{\!\top} x)$;
discrimination via Harrell's $C$-index ($\ge 0.75$ strong, $\le 0.55$ near-random).

### Graphs & RecSys

Link prediction: ensemble **RRF** (reciprocal-rank fusion) and GAE/VGAE. Graph neural
networks: GCN, GAT, GraphSAGE. RecSys: hybrid collaborative + content scoring.

---

## Studio 10 — DAG Pipeline

Topological ordering is **Kahn's algorithm** (`PipelineDAG`); `validate()` runs that
ordering to detect cycles, and `execution_levels()` groups steps by dependency level.

**Content-addressed, tenant-scoped, signed cache.** Each step's cache key is

$$
\text{digest} = \mathrm{sha256}\bigl( \text{state snapshot} \,\Vert\, \text{step code} \,\Vert\,
\text{build identity} \bigr)_{[:24]}
$$

where the state snapshot is the full readable/writable bus (pickled protocol 5), the step
code is the `marshal` digest of the callable, and the build identity is a SHA-256 over
Python + package source digests combined with `(__version__, sys.implementation.cache_tag,
\_cache\_build\_identity(), OMNIFORGE\_PIPELINE\_CACHE\_NAMESPACE)`. The cache filename is
`{safe\_pipe}\_{safe\_step}\_{digest}.cache-v4`, confined to `cache_dir`, and the payload is
**HMAC-signed** with `ArtifactSigner().sign_bytes(payload,
\_CACHE\_HMAC\_CONTEXT + path.name.encode())` under context
`b"omniforge:pipeline-cache:v4:"`. A rejected signature logs a warning and recomputes
rather than trusting the artifact. Code export is CWE-94-safe (no `eval` of pipeline YAML).

---

## Studio 11 — MLOps, Drift & C5 Root-Cause

### Drift Metrics (`mlops/drift.py`)

**Population Stability Index** (`compute_psi`) with open outer bins and a $10^{-6}$
probability floor, renormalized so both distributions sum to 1 (guaranteeing non-negativity):

$$
\mathrm{PSI} = \sum_{b=1}^{B} (q_b - p_b) \ln \frac{q_b}{p_b}
$$

Bin edges are **quantiles of the reference** distribution; a constant reference falls back
to a two-bin constant-vs-shifted comparison, and a two-value numeric feature is split at the
midpoint so shifts remain detectable.

**Wasserstein-1** (earth-mover) distance:

$$
W_1(P, Q) = \int_{-\infty}^{\infty} \lvert F_P(x) - F_Q(x) \rvert\, dx
$$

**Jensen–Shannon divergence** (Lin 1991, base-2, bounded $[0,1]$):

$$
\mathrm{JS}(P \parallel Q) = \tfrac{1}{2} \, \mathrm{KL}(P \parallel M) + \tfrac{1}{2}\,\mathrm{KL}(Q \parallel M),
\qquad M = \tfrac{1}{2}(P + Q)
$$

Computed on the same outlier-resilient quantile bins; categorical JS clips frequencies at
$10^{-6}$.

**Chi-square** $p$-value for categorical drift uses `scipy.stats.chi2_contingency`.

**Status decision:** `CRITICAL` when $\mathrm{PSI} \ge \theta_{\text{crit}}$ (0.25);
`WARNING` when $\mathrm{PSI} \ge \theta_{\text{warn}}$ (0.10) **or**
KS $p <$ `ks_alpha`; else `HEALTHY`.

**ADWIN** (`detect_concept_drift_adwin`) uses window variance in the leading term and the
observed range in the linear term; each side of a cut needs at least
`min_window_length` finite observations. It is scale-equivariant but makes no
false-alarm-rate promise on unbounded streams.

### C5 Root-Cause Attribution

Pipeline: drift detection → **Delta attribution** per drifted feature → structural DAG
traversal.

**Delta attribution** measures each feature's contribution to the prediction shift by
replacing its live values with reference values (and vice versa), then averaging the two
antithetic orderings (`analyze_study_cohorts`, shared with Studio 14):

$$
\phi_j = \tfrac{1}{2}\Bigl[
f\bigl(x_{\text{ref}}[j \leftarrow x_{\text{live},j}]\bigr) - f(x_{\text{ref}})
+ f(x_{\text{live}}) - f\bigl(x_{\text{live}}[j \leftarrow x_{\text{ref},j}]\bigr)
\Bigr]
$$

The **antithetic pairing** cancels first-order interaction bias. Total attribution is
$\sum_j \lvert \phi_j \rvert$; net signed shift is $\sum_j \phi_j$.

**PC-style skeleton** drops edge $X - Y$ when $X \perp Y \mid S$ at
partial-correlation level $\alpha = 0.05$ (default $\alpha \in [0.001, 0.2]$,
`max_cond_set_size \le 4`). **Orientation** priority chain: temporal drift onset →
drift magnitude → naming heuristics → column order (deterministic tiebreak). DFS cycle
detection breaks cycles on the weakest-orientation edge
($\min \lvert \text{drift}_a - \text{drift}_b \rvert$).

**Confidence scoring** (with $d = \min(\lvert \mathrm{PSI} \rvert, 1)$ and
$a = \min(\lvert \phi_j \rvert, 1)$):

| Classification | Confidence |
|---|---|
| Root cause with descendants | $\min(0.5 + 0.3 d + 0.2 a,\ 1.0)$ |
| Isolated root cause | $\min(0.4 + 0.3 d + 0.2 a,\ 1.0)$ |
| Symptom | $\min(0.5 + 0.2\, \min(n_{\text{anc}}, 3)/3 + 0.2 d,\ 1.0)$ |
| Unclassified | $0.0$ |

`root_cause_score_method` is declared as a heuristic ranking score — it is **not** a
probability. `graph_method` is
`pooled_partial_correlation_with_temporal_onset_hypotheses`.

**Fairness promotion gate.** Promotion to **Production** is blocked when
`fairness_passed is False` or (when the gate is enabled) no current fairness evidence is
bound to the artifact **and** holdout. An `override_reason` records an audited override;
without one the transition raises with remediation guidance (NIST AI RMF MANAGE 2.2).

---

## Studio 12 — Reporting

The 14 report sections (verified `REPORT_SECTIONS_CATALOG`):

| # | `section_id` | Category |
|---|---|---|
| 1 | `executive_summary` | Executive |
| 2 | `analyses_performed` | Audit & Governance |
| 3 | `data_exclusions` | Audit & Governance |
| 4 | `intake_audit` | Data & Statistics |
| 5 | `quality_diagnostics` | Data & Statistics |
| 6 | `clustering_anomalies` | Data & Statistics |
| 7 | `eda_hypothesis` | Data & Statistics |
| 8 | `feature_engineering` | Data & Statistics |
| 9 | `modeling_leaderboard` | Modeling |
| 10 | `mathematical_equations` | Modeling |
| 11 | `future_predictions` | Decision |
| 12 | `responsible_ai_governance` | Governance |
| 13 | `decision_intelligence` | Decision |
| 14 | `recommendations` | Decision |

Exports: PDF, XLSX, DOCX, PPTX, HTML, Markdown, CSV, JSON, LaTeX, Jupyter (`.ipynb`),
Docker microservice bundle. `max_table_rows` defaults to 100 (range 10–500). The
`mathematical_equations` section auto-builds the formula catalog from the
`FormulaRuleRecord` records (mathematical expression + variables + computational rule +
explanation + scope).

---

## Studio 13 — Copilot

The local planner is **deterministic**: English keywords route to tools; there is no LLM in
the loop. Route-to-studio mapping (verified `copilot/tools.py::tool_list_studios`) is listed
in [verification-report.md](verification-report.md); the canonical names differ from the
endpoints used by the SPA in several places, and the discrepancy is recorded there. Tool
execution is also available directly:

```python
from omniforge.copilot import CopilotToolRegistry, CopilotMemory
registry = CopilotToolRegistry(CopilotMemory())
registry.invoke("root_cause_diagnosis", {"reference_dataset": "ref", "current_dataset": "cur"})
```

---

## Studio 14 — Supervisory Control & Signed Attribution

### Tolerance Rules (verified `supervisory_monitor.py`)

**Max % Error** uses the magnitude of the **observed outcome** as denominator and is
*defined only where magnitude > 0* — undefined rows are set to `NaN`, not infinity:

$$
e^{\%}_i = \frac{\lvert y_i - \hat{y}_i \rvert}{\lvert y_i \rvert} \times 100,
\qquad \text{eligible iff } \lvert y_i \rvert > 0
$$

**Max absolute error:** $e^{\text{abs}}_i = \lvert y_i - \hat{y}_i \rvert$.

**Sigma-Z (SPC):** $z_i = (y_i - \hat{y}_i)/\sigma_{\text{train}}$.

**Baseline ratio envelope:**
$R_i = y_i / \hat{y}^{\text{base}}_i \in [R_{\min}, R_{\max}]$
(defaults $0.85$–$1.15$).

**Warning fraction** $\varphi$ (default 0.75): triggers WARNING at
$\varphi \times$ critical limit. **Batch breach rate** default 5%; **min classification
accuracy** default 85%.

**Status LEDs:** HEALTHY ($\lVert z \rVert < 2$), WARNING ($2 \le \lVert z \rVert < 3$),
CRITICAL_ALARM ($\lVert z \rVert \ge 3$).

### Signed Antithetic Root-Cause Attribution

Identical to the C5 $\phi_j$ above, applied live:
$\phi_j = \frac{1}{2}[(f(x_{\text{ref}}[j \leftarrow x_{\text{live},j}]) - f(x_{\text{ref}})) + (f(x_{\text{live}}) - f(x_{\text{live}}[j \leftarrow x_{\text{ref},j}]))]$.

The report separates **increase drivers** ($+\phi$ above baseline) from **decrease drivers**
($-\phi$ below), quantifies the **unexplained residual**
$y_{\text{actual}} - \hat{y}_{\text{champion}}$ to distinguish measured input shifts from
unmeasured faults or sensor drift, and emits a prioritized **P1..P6** remediation playbook.

Feature-deviation hints flag any input whose live value lies
$\ge 2\sigma$ from its reference mean:
$\lvert (x_{jc} - \bar{x}_j) / \sigma_j \rvert \ge 2$.

---

## Threshold Compendium

| Metric | Green / Healthy | Caution | Critical |
|---|---|---|---|
| Missing rate / column | $< 5\%$ | $5$–$30\%$ (KNN/MICE + indicator) | $> 40$–$50\%$ (drop unless mandated) |
| Skewness $\lvert \gamma_1 \rvert$ | $< 0.5$ | $0.5$–$1.0$ | $> 1.0$ (Yeo–Johnson / non-parametric) |
| IQR / MAD / Z fences | in bounds | Studio 01 cleaning fences (default $t = 1.5$): $1.5\times$IQR, $1.5\times(1.4826\,\mathrm{MAD})$, $\lvert z \rvert > 1.5$. Intake screen (Studio 00): $\lvert M_i \rvert > 3.5$ on the $0.6745$-scaled modified Z, report-only | $3\times$IQR, $\lvert z \rvert > 4$ (extreme) |
| Silhouette | $\ge 0.50$ | $0.25$–$0.50$ | $< 0.25$ |
| VIF | $< 5$ | $5$–$10$ | $> 10$ (prune / PCA) |
| Significance $\alpha$ | 0.05 | 0.01 | 0.001 |
| Cohen's $d$ / $\lvert r \rvert$ | $d \ge 0.8$ / $\lvert r \rvert \ge 0.5$ | $d = 0.5$ / $\lvert r \rvert = 0.3$ | $d \le 0.2$ / $\lvert r \rvert \le 0.1$ |
| Apriori lift | $\ge 1.5$ | $1.1$–$1.5$ | $\le 1.0$ |
| PSI drift | $< 0.10$ | $0.10$–$0.25$ (WARNING also raised by KS $p < 0.05$ even when PSI $< 0.10$) | $\ge 0.25$ (retrain) |
| Disparate Impact | $\ge 0.80$ (enforced; $\mathrm{DI}\le 1$ by construction) | $0.80$–$1.00$ borderline | $< 0.80$ (adverse — enforced); no upper bound |
| SPC residual $\lvert z \rvert$ | $< 2.0$ | $2.0$–$3.0$ | $\ge 3.0$ (alarm) |
| Survival $C$-index | $\ge 0.75$ | $0.65$–$0.75$ | $\le 0.55$ |
| Surrogate fidelity $R^2$ | $\ge 0.80$ | $0.80$ down to unverified | unverified → inspection only |
| Cinelli–Hazlett $RV_{q,\alpha}$ | $\ge 0.05$ (robust to moderate) | — | $< 0.05$ (fragile) |

---

*Every formula above was read from source. Corrections or clarifications are recorded in
[verification-report.md](verification-report.md). For API route contracts see
[../api_reference.md](../api_reference.md).*
