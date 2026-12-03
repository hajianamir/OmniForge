# Part II — Unsupervised Learning, Clustering & Data Mining

**Chapters 9–12**

Unsupervised analysis answers a different question from prediction: *what structure exists
in this data without a labeled outcome?* OmniForge groups these capabilities in **Studio 02
— Clustering, Anomaly Screening & Data Mining**. This part covers when each algorithm is
appropriate, the mathematics each implements, and how to read the results honestly.

---

## Chapter 9 — Clustering

### 9.1 The problem

Given $n$ observations with $p$ features and no outcome labels, clustering seeks a partition
(or soft assignment, or density-based labeling) that groups observations which are similar
in a meaningful sense. "Meaningful" is the analyst's responsibility: every clustering
algorithm will produce clusters on any data. The algorithm does not tell you they are real.

### 9.2 The seven algorithms

| Algorithm | Family | Scaling | Best for | Main caution |
|---|---|---|---|---|
| **K-Means** | Centroid | $O(nki)$ per iteration | Fast, roughly spherical, similar-sized clusters | Assumes convex, isotropic clusters; requires $k$ |
| **MiniBatch K-Means** | Centroid (approximate) | Sublinear per pass | Large $n$, streaming or repeated use | Slightly worse objective than full K-Means |
| **Agglomerative** | Hierarchical | $O(n^2)$ memory | Nested structure, dendrogram interpretation, small $n$ | Infeasible beyond a few thousand rows |
| **Gaussian Mixture (GMM)** | Probabilistic | $O(n k d^2)$ per iteration | Overlapping, elliptical clusters of differing size | Needs many samples per component |
| **DBSCAN** | Density | $O(n \log n)$ with an index | Arbitrary shapes, explicit noise | One global density threshold |
| **OPTICS** | Density | $O(n \log n)$ | Clusters of varying density | Produces an ordering, not a partition |
| **BIRCH** | Tree | Near-linear | Very large $n$, incremental | Coarse; assumes spherical sub-clusters |

### 9.3 K-Means objective

K-Means minimizes the within-cluster sum of squared distances:

$$
J = \sum_{c=1}^{k} \sum_{x \in C_c} \lVert x - \mu_c \rVert_2^2,
\qquad
\mu_c = \frac{1}{\lvert C_c \rvert} \sum_{x \in C_c} x
$$

The algorithm alternates assignment (each point to its nearest centroid) and update (each
centroid to its cluster mean) until assignment stabilizes. It converges to a **local**
minimum, so OmniForge runs multiple initializations and keeps the best objective.

### 9.4 Gaussian mixtures

A GMM models the data as a weighted sum of multivariate Gaussians:

$$
p(x) = \sum_{c=1}^{k} \pi_c \, \mathcal{N}\bigl(x \mid \mu_c, \Sigma_c\bigr),
\qquad \sum_c \pi_c = 1
$$

Parameters are estimated by expectation–maximization. Unlike K-Means, GMM returns a
**posterior probability** of membership in each component, which makes it the right choice
when clusters genuinely overlap or when the downstream model needs soft assignments.

### 9.5 Density-based clustering

DBSCAN labels a point as **core** if at least `min_samples` points lie within radius
$\varepsilon$; core points within $\varepsilon$ of each other are connected; connected
components form clusters; unreachable points are labeled **noise** (label $-1$).

Two consequences follow and both matter:

1. **Noise is explicit.** Unlike K-Means, DBSCAN can decline to assign a point. The
   workbench reports assigned coverage separately so the analyst can see how much data was
   left out.
2. **Metrics exclude noise.** Internal validity metrics are computed on assigned rows only.

### 9.6 Choosing the number of clusters

OmniForge supports **auto-$k$ selection**, which evaluates each candidate $k$ in a range
and returns the full curve, not just a winner. The default ranking criterion is the
**silhouette** coefficient. The curve reports silhouette, Calinski–Harabasz,
Davies–Bouldin and inertia so the analyst can look for agreement across criteria.

**The gap statistic** is also available. It compares the observed within-cluster dispersion
to that expected under a reference (uniform) distribution:

$$
\mathrm{Gap}(k) = \mathbb{E}[\log W_k^{\text{ref}}] - \log W_k
$$

A large positive gap indicates the clustering explains structure beyond what random data
would produce.

### 9.7 Guard rails in the cascade

Clustering at scale is expensive, so the workbench applies deliberate engineering:

- Many algorithms are evaluated in **PREVIEW** mode first. Nothing changes the active
  dataset until the analyst commits.
- Algorithms that do not scale (agglomerative) are gated by row count.
- The silhouette computation subsamples above a row cap, retaining at least one member of
  every cluster so rare clusters remain represented in the measured geometry.

---

## Chapter 10 — Measuring Cluster Quality

### 10.1 Why internal metrics are necessary and insufficient

Internal validity metrics judge a partition using only the data and the labels — no ground
truth. They are the only option in unsupervised work, and they are systematically biased
toward the algorithm that produced the labels. Use them to **compare candidate solutions
on the same data with the same metric**, never as proof that clusters are real.

### 10.2 Silhouette coefficient

For a point $i$ assigned to cluster $C_i$, let

- $a(i)$ = mean distance from $i$ to the other members of $C_i$ (cohesion),
- $b(i)$ = mean distance from $i$ to the members of the nearest other cluster (separation).

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \in [-1, 1]
$$

| Range | Reading |
|---|---|
| $s \ge 0.50$ | Strong structure |
| $0.25 \le s < 0.50$ | Moderate; usable with caution |
| $0 < s < 0.25$ | Weak; overlapping clusters |
| $s \le 0$ | Point is closer to another cluster than its own |

The reported score is the mean over the (possibly subsampled) rows.

### 10.3 Calinski–Harabasz index

The ratio of between-cluster to within-cluster dispersion, normalized by degrees of
freedom:

$$
\mathrm{CH} = \frac{\operatorname{tr}(B_k) / (k - 1)}{\operatorname{tr}(W_k) / (n - k)}
$$

where $B_k$ is the between-cluster scatter and $W_k$ the within-cluster scatter. Higher is
better. It scales with the number of clusters and is not comparable across datasets.

### 10.4 Davies–Bouldin index

The average, over clusters, of the worst-case similarity to another cluster:

$$
\mathrm{DB} = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i}
\frac{\sigma_i + \sigma_j}{\lVert c_i - c_j \rVert_2}
$$

with $\sigma_i$ the mean distance of members to centroid $c_i$. **Lower is better**; a
value near zero indicates compact, well-separated clusters.

### 10.5 When a metric is legitimately null

A metric returning **null is not a failure**; it signals an ineligible geometry. The
platform returns null rather than a fake number when:

- fewer than 2 or at least $n$ groups exist (nothing to compare),
- every feature is constant across the data (no geometry to measure),
- two centroids coincide (Davies–Bouldin is undefined),
- no assigned row has a positive distance to its centroid (Calinski–Harabasz undefined).

The workbench surfaces the reason alongside the null, so a blank cell is read as
"not evaluable", not "zero quality".

---

## Chapter 11 — Anomaly Detection

### 11.1 The problem

Anomaly detection identifies observations that deviate from the bulk of the data. In
operational settings — fraud, intrusion, equipment failure, clinical deterioration — the
anomalies are the point of the analysis, are rare, and are often unavailable as labeled
examples.

### 11.2 Available detectors

| Detector | Score or rule | Best for |
|---|---|---|
| **Isolation Forest** | $s(x,n) = 2^{-E[h(x)]/c(n)}$ | Fast, high-dimensional tabular anomalies |
| **Local Outlier Factor** | local reachability density ratio | Varying-density data |
| **One-Class SVM** | signed distance to a learned boundary | Tight boundary around normal data |
| **PCA reconstruction** | $\lVert x - P x \rVert_2^2$ | Anomalies in correlated linear structure |
| **MAD** | $\lvert x - \operatorname{median} \rvert / (1.4826\,\mathrm{MAD})$ | Robust univariate deviation |
| **Z-score** | $(x - \bar{x})/\sigma_x$ | Approximately Gaussian data |
| **Ensemble** | mean of per-detector training-ECDF percentile calibrations (rank-equivalent) | Default; robust to any single detector's failure |

### 11.3 Contamination

Most detectors require a **contamination** parameter: the expected proportion of anomalies.
It is a prior, not a discovered quantity. Setting it too high manufactures false alarms;
too low and real anomalies are missed. The default is 5%.

The ensemble detector combines several base detectors by ranking each observation and
averaging the ranks. This is more robust than any single detector because different
detectors fail on different structures.

### 11.4 Preview-then-commit

Anomaly screening is **advisory until committed**. The workbench computes the screen in
PREVIEW mode and shows which rows would be flagged. The analyst may then:

- **Attach** an `is_anomaly` flag column, or
- **Remove** the flagged rows.

Both paths are logged. The flag column is audit-only by the same rule as missing
indicators: it is visible but excluded from modeling.

---

## Chapter 12 — Association Rules, Subgroups & Manifold Learning

### 12.1 Association rules

Association-rule mining finds co-occurrence patterns in categorical or discretized data.
For itemsets $A$ and $B$:

$$
\text{support}(A \Rightarrow B) = P(A \cap B)
$$

$$
\text{confidence}(A \Rightarrow B) = P(B \mid A) = \frac{P(A \cap B)}{P(A)}
$$

$$
\text{lift}(A \Rightarrow B) = \frac{P(A \cap B)}{P(A)\,P(B)}
$$

| Measure | Interpretation |
|---|---|
| Support | How common the pattern is |
| Confidence | How reliable the rule is when $A$ occurs |
| **Lift** | How much more likely $B$ is given $A$ than by chance |

Lift is the measure to prioritize. Lift $= 1$ means independence; lift $< 1$ means the
items co-occur **less** than chance, which is often the more interesting finding. The
workbench filters rules by minimum support, confidence and lift, and reports the surviving
rules with their exact statistics.

### 12.2 Subgroup discovery

Subgroup discovery searches for interpretable subsets where a target deviates from the
base rate. The weighted relative accuracy criterion is

$$
\mathrm{WRAcc}(S) = \frac{\lvert S \rvert}{N} \bigl(p_S - p_0\bigr)
$$

where $p_S$ is the positive rate inside subgroup $S$ and $p_0$ the overall base rate. The
first factor rewards coverage, the second rewards deviation — a subgroup must be both large
and different to score well.

### 12.3 Manifold learning

When $p$ is large, distances concentrate and clustering degrades. Dimensionality reduction
projects to a lower-dimensional representation:

| Method | Type | Preserves | Use when |
|---|---|---|---|
| **PCA** | Linear | Global variance | Fast preprocessing; linear structure |
| **SVD** | Linear | Global variance | Same as PCA; sparse-friendly |
| **t-SNE** | Non-linear | Local neighborhoods | Visualization only |
| **Isomap** | Non-linear | Geodesic distances | Curved manifolds |
| **MDS** | Non-linear | Pairwise distances | Interpretable distance preservation |

> **Critical caution.** t-SNE and Isomap are **visualization** tools. Cluster sizes,
> inter-cluster distances and gaps in a t-SNE plot are not meaningful and must never be
> used to justify a cluster count.

### 12.4 Using projections as features

PCA and SVD components can serve as preprocessed predictors for downstream modeling.
Projections are fit on the training partition when a Split Lock is active, so the
holdout is projected using training-fitted components. t-SNE and Isomap should not be used
as model features: they are non-parametric, unstable across samples, and unsuitable for
transformation of new data.

### 12.5 Choosing a mining strategy

| Goal | Start with |
|---|---|
| Segment customers | K-Means with silhouette-based auto-$k$, then profile centroids |
| Find unusual operating regimes | Isolation Forest or the ensemble detector |
| Discover co-purchase patterns | Association rules, ranked by lift |
| Find a high-risk subpopulation | Subgroup discovery with WRAcc |
| Compress many correlated predictors | PCA, fit on training |
| Visualize high-dimensional structure | PCA first, then t-SNE for display |

---

*End of Part II. Part III covers diagnostics, exploratory analysis and hypothesis testing.*
---

## Appendix to Part II — Algorithm Selection in Depth

### A.1 A decision procedure for clustering

1. **Scale the features.** Almost every clustering algorithm uses a distance, and distance is
   scale-sensitive. Standardization is the default; robust scaling is better when outliers
   are present.
2. **Reduce dimensionality if $p$ is large.** Above roughly ten dimensions, distances
   concentrate and every point looks equidistant. Project with PCA first.
3. **Establish a baseline $k$.** Run auto-$k$ selection and read the full curve, not just the
   winner.
4. **Check agreement across metrics.** If silhouette, Calinski–Harabasz and Davies–Bouldin
   disagree about the best $k$, the structure is probably weak. Disagreement is information.
5. **Test on a held-out sample.** Refit on a subsample and check that cluster profiles are
   stable. Unstable clusters are artifacts.
6. **Profile and interpret.** A cluster is only useful if it corresponds to something a
   domain expert can name.

### A.2 Scale sensitivity, concretely

Consider two features: annual income in dollars (values around 50,000) and age in years
(values around 40). Euclidean distance is dominated entirely by income — a one-dollar
difference contributes as much as a one-year difference. Without standardization, K-Means
would effectively cluster on income alone. This is the most common clustering error and it is
completely silent.

### A.3 Choosing among the density methods

| Situation | Method |
|---|---|
| One density threshold suffices | DBSCAN |
| Clusters of very different density | OPTICS |
| Noise must be explicit and isolated | Either |
| Need a partition (every point assigned) | Neither — use K-Means or GMM |

DBSCAN's single global density parameter is its limitation. On data with dense and sparse
regions, no single $\varepsilon$ works for both, and OPTICS exists precisely to expose that
structure as an ordering rather than forcing a partition.

### A.4 What cluster profiles should contain

A useful cluster profile reports, per cluster:

| Element | Why |
|---|---|
| Size and share | Establishes materiality |
| Centroid (original units) | Interpretable center |
| Feature means vs global | Which features distinguish it |
| Spread | Whether the cluster is tight or diffuse |
| Example records | Grounds the abstraction |

A cluster of 3% of the data is different from one of 40%. Always report size.

### A.5 Common clustering mistakes

| Mistake | Consequence | Remedy |
|---|---|---|
| No scaling | Clustering driven by units | Standardize |
| Choosing $k$ from a single metric | Artifact | Compare metrics, check stability |
| Reading t-SNE gaps as structure | Phantom clusters | Never cluster on a t-SNE embedding |
| Ignoring noise labels | Metrics computed on a biased subset | Report assigned coverage |
| Interpreting centroids as "typical" members | Centroids may lie outside the data | Inspect medoid or exemplar rows |
| Clustering on the target | Circular analysis | Exclude the outcome from clustering |

---

## Appendix to Part II — Anomaly Detection Practice

### A.6 The base-rate problem

Anomaly detection is a needle-in-haystack problem. If 1% of records are anomalous and a
detector has a 5% false-positive rate, then for every 1 true anomaly it will flag roughly 5
false ones. The **precision** is about 17%, even though the detector "works". This arithmetic
is why anomaly alerts must be triaged, not actioned automatically.

| Base rate | False-positive rate | Precision |
|---|---|---|
| 10% | 5% | $\approx 0.69$ |
| 1% | 5% | $\approx 0.17$ |
| 0.1% | 5% | $\approx 0.02$ |

### A.7 Unsupervised versus supervised anomaly detection

| Approach | Requires labels | Adapts to new anomalies | Precision |
|---|---|---|---|
| **Unsupervised** (isolation forest, LOF) | No | Yes — detects anything unusual | Lower; flags legitimate novelty |
| **Supervised** (classifier on labeled incidents) | Yes | No — only known patterns | Higher on known patterns |

The practical pattern is **both**: unsupervised screening for breadth, supervised scoring for
precision on known incident types, combined by the analyst.

### A.8 Contamination as a budget decision

Contamination is not a statistical parameter to be estimated from the data — it is an
**operational budget**: how many alerts can the team investigate per day? Setting
contamination to 5% on a million-row dataset means 50,000 alerts. The honest approach is to
set contamination from capacity, then rank and truncate.

### A.9 Evaluating an anomaly detector without labels

| Technique | Method |
|---|---|
| **Injection test** | Insert synthetic anomalies, measure detection rate |
| **Stability** | Resample; do the same points stay flagged? |
| **Coherence** | Do flagged points share a plausible mechanism? |
| **Time consistency** | Do alerts cluster in known incident windows? |

The simulated fault stream exists for exactly this purpose: exercise the detector on
controlled anomalies before trusting it in production.

---

## Appendix to Part II — Association Rule Interpretation

### A.10 Why lift is the measure that matters

Support and confidence are both contaminated by frequency. A rule with high confidence may
simply be predicting a common item:

| Rule | Confidence | Lift | Reading |
|---|---|---|---|
| $A \Rightarrow$ bread | 0.9 | 1.0 | Bread is common; no association |
| $B \Rightarrow C$ | 0.3 | 3.5 | $C$ is 3.5× more likely given $B$ |

Only lift distinguishes a genuine association from a frequent consequent.

### A.11 Negative lift is a finding

Lift below 1 means the items co-occur **less** than chance — a mutual-exclusion pattern.
This is often the more actionable discovery: products that substitute for each other,
symptoms that rule each other out, failures that cannot co-occur.

### A.12 The rule-explosion problem

With $p$ items, there are $2^p$ possible itemsets. Without filtering, rule mining produces
millions of trivial rules. Always set minimum support first (control the search space), then
filter by lift. Ranking by lift with no support floor yields rules supported by a handful of
rows — noise.

---

## Appendix to Part II — Worked Example: Segmentation

**Scenario.** A retailer wants to segment customers for a marketing campaign.

**Step 1 — Features.** Monetary value, purchase frequency, recency, category breadth, and
discount sensitivity. Five features, all numeric after encoding.

**Step 2 — Diagnose.** Monetary value is heavily right-skewed; log-transform it before
standardizing. Two features are correlated at 0.85; retain both initially and check whether
the clustering separates on one.

**Step 3 — Baseline.** Run auto-$k$ over $k \in [2, 8]$. Suppose the silhouette peaks at
$k = 4$ but the Calinski–Harabasz curve peaks at $k = 6$. That disagreement suggests the
true structure is weak or hierarchical — inspect the dendrogram from agglomerative
clustering before committing.

**Step 4 — Compare algorithms.** Run K-Means at $k = 4$, GMM at $k = 4$, and HDBSCAN. If
K-Means and GMM agree on the partition but HDBSCAN finds a small distinct group plus noise,
the small group is likely a genuine "whale" segment that centroid methods blended into a
larger cluster.

**Step 5 — Profile.** Name the clusters from their centroids: "high-value loyal", "discount
hunters", "lapsed", "new". Verify each is large enough to matter and that the names
correspond to a business concept.

**Step 6 — Validate.** Re-run on a later period. If the profile structure is stable, the
segmentation is usable; if clusters shuffle, it was an artifact of one snapshot.

**Step 7 — Act.** Commit the segments as an attached cluster label, and use them as a
feature or a stratification variable downstream.

---

## Appendix to Part II — Dimensionality Reduction Practice

### A.13 Explained variance

The number of PCA components to retain is chosen by cumulative explained variance:

$$
\text{EV}_k = \frac{\sum_{i=1}^{k} \lambda_i}{\sum_{i=1}^{p} \lambda_i}
$$

Retaining components to reach 90–95% is a common convention, but the right threshold depends
on the downstream task. For visualization, two or three components. For de-correlating
predictors before a linear model, enough to reduce VIF below the chosen threshold.

### A.14 PCA for multicollinearity

PCA replaces correlated predictors with orthogonal components. This fixes multicollinearity
mechanically. The cost is interpretability: a component is a linear mixture of many features
and means nothing on its own. Use PCA only when prediction matters more than coefficient
interpretation, and prefer a GAM or regularized regression when interpretation is required.

### A.15 t-SNE parameters

Two parameters dominate t-SNE behavior:

| Parameter | Effect |
|---|---|
| **Perplexity** | Roughly, the effective neighborhood size; typically 5–50 |
| **Iterations** | Convergence; too few yields artifacts |

The embedding is **stochastic** and different seeds produce different layouts. Never compare
two t-SNE plots run with different parameters, and never read cluster sizes as meaningful.
