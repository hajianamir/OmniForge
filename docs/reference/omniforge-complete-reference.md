# OmniForge — The Complete Reference

**Enterprise Analytics & AI Workbench — Version 4.0.0**

*Schema 2.0 · API v2 · Python 3.12–3.15 · Apache-2.0*

---

## About this book

This is the complete reference for the OmniForge platform. It describes what the platform
does, how it does it mathematically, and how an analyst should use it well. It is written for
practitioners — data scientists, analysts, ML engineers, model-risk reviewers, and the
technical leaders who govern them — and it is deliberately descriptive rather than
developer-oriented: it explains capabilities, applications, interpretation and judgment rather
than source internals.

Every method described here is one the platform actually implements, and every formula is the
one the platform actually computes. Where a commonly-quoted form differs from the implemented
form, this book follows the implementation and notes the difference.

### How this book is organized

| Part | Coverage | Chapters |
|---|---|---|
| **I** | Foundations, ingestion & data preparation | 1–8 |
| **II** | Unsupervised learning, clustering & mining | 9–12 |
| **III** | Diagnostics, EDA & hypothesis testing | 13–17 |
| **IV** | Feature engineering, selection & predictive modeling | 18–23 |
| **V** | Responsible AI, interpretability & governance | 24–28 |
| **VI** | Forecasting, causal inference, optimization & simulation | 29–33 |
| **VII** | MLOps, supervisory control, reporting & industry playbooks | 34–41 |
| **VIII** | Reference compendium | 42–48 |

### Recurring structure

Each capability is presented through three lenses:

- **Capability** — what the feature does and what the analyst sees.
- **Method** — the mathematical definition the platform implements.
- **Judgment** — when to use it, and what can make the result misleading.

The book makes extensive use of comparison tables for option selection, includes rendered
mathematics for every method, and closes each part with advanced appendices containing worked
examples, case studies, runbooks and decision frameworks.

### Three principles that run through everything

| Principle | Meaning |
|---|---|
| **Baseline-first** | No model is presented without strong reference baselines and the measured lift over the strongest one. |
| **Leakage-safe** | Fitting on training data alone is a mechanical product feature, not an analyst's afterthought. |
| **Auditable by construction** | Every transformation, exclusion, promotion and decision leaves a reconstructable evidence trail. |

---

## Table of Contents

### Part I — Foundations, Ingestion & Data Preparation

1. What OmniForge Is
2. The Analytical Lifecycle
3. Platform Capabilities at a Glance
4. Ingestion & Intake Audit
5. The Split Lock
6. Cleaning
7. Data Quality, Quantified
8. Assessing Readiness
*Appendices: Advanced Data Acquisition · The Intake Auditor in Depth · Practical Cleaning Decisions*

### Part II — Unsupervised Learning, Clustering & Mining

9. Clustering
10. Measuring Cluster Quality
11. Anomaly Detection
12. Association Rules, Subgroups & Manifold Learning
*Appendices: Algorithm Selection in Depth · Anomaly Detection Practice · Association Rule Interpretation · Worked Example: Segmentation · Dimensionality Reduction Practice*

### Part III — Diagnostics, EDA & Hypothesis Testing

13. The Discipline of Diagnostic Testing
14. Assumption Tests
15. Correlation and Effect Size
16. Hypothesis Testing
17. Tail Risk
*Appendices: Choosing the Right Test · Interpretation Discipline · Tail Risk Case Study · Report Reading Guide*

### Part IV — Feature Engineering, Selection & Predictive Modeling

18. Feature Engineering
19. Feature Selection
20. AutoML: Multi-Backend Model Search
21. The Five Non-Parametric Analytical Models
22. Deep Learning
23. Scoring and Export
*Appendices: The Modeling Decision Framework · Non-Parametric Models: Deep Practice · Deep Learning Practice for Tabular Data · Feature Engineering Case Study*

### Part V — Responsible AI, Interpretability & Governance

24. Interpretability
25. Fairness Auditing
26. Calibration and Conformal Prediction
27. Model Cards and Governance
28. Trust Controls Across the Platform
*Appendices: Interpretability in Practice · Fairness in Depth · Governance Case Study*

### Part VI — Forecasting, Causal Inference, Optimization & Simulation

29. Forecasting
30. Causal Inference
31. Optimization
32. Simulation
33. Specialized AI and Closed-Loop Twin Control
*Appendices: Forecasting in Practice · Causal Inference Case Studies · Optimization and Simulation Practice · Specialized AI Practice*

### Part VII — MLOps, Supervisory Control, Reporting & Industry Playbooks

34. The Model Registry
35. Drift Detection and Root-Cause Attribution
36. Supervisory Control Room
37. Pipeline Orchestration
38. Reporting
39. The Copilot
40. Industry Playbooks *(18 domains)*
41. Deployment and Scaling
*Appendices: Drift Operations Runbook · Supervisory Control Runbook · Reporting and Governance Practice · Deployment and Reliability · An End-to-End Governance Scenario*

### Part VIII — Reference Compendium

42. Complete Method Reference
43. The Threshold Compendium
44. Troubleshooting Guide
45. Glossary
46. Two Complete Worked Examples
47. The Practitioner's Checklist Library
48. Ethical and Professional Practice

---

## The fifteen studios

| # | Studio | Purpose |
|---|---|---|
| 00 | Ingestion & Intake | Connect sources; grade intake health; scope the study |
| 01 | Cleaning | Leakage-safe cleaning with forensic reversibility |
| 02 | Clustering & Mining | Structure, anomalies, rules, subgroups, manifolds |
| 03 | Diagnostics & Baselines | Assumptions, tail risk, ranked baselines |
| 04 | EDA & Hypothesis | Exploration and the hypothesis battery |
| 05 | Feature Engineering | Engineered and selected predictors |
| 06 | AutoML & Modeling | Multi-backend AutoML, analytical and deep models |
| 07 | Responsible AI | Explanations, fairness, calibration, model cards |
| 08 | Forecasting & Decision | Forecasting, causal inference, optimization, simulation |
| 09 | Specialized AI | NLP, vision, graphs, recommender, survival, twin control |
| 10 | Pipeline Builder | Repeatable validated pipelines |
| 11 | MLOps & Drift | Registry, governance, drift, root-cause attribution |
| 12 | Reporting | Fourteen-section reports, many export formats |
| 13 | Copilot | 24 deterministic natural-language actions |
| 14 | Supervisory Control | Live champion-vs-baseline monitoring and alarms |

## The eighteen industry domains

`finance` · `energy` · `healthcare` · `manufacturing` · `retail` · `transportation` ·
`agriculture` · `climate` · `telecom` · `hr` · `education` · `real_estate` ·
`sports` · `cybersecurity` · `government` · `bioinformatics` · `materials` · `media`

Each contributes a sample dataset, domain feature engineering, and KPI computation aligned to
its compliance frameworks. An end-to-end playbook for each appears in Chapter 40.

---

*OmniForge is licensed under Apache-2.0. This reference describes version 4.0.0.*

---

# Part I — Foundations, Ingestion & Data Preparation

**Chapters 1–8**

This part establishes what OmniForge is as an analytical platform, then walks the analyst
through the full data-preparation stage: connecting sources, assessing intake health,
scoping the study, protecting against information leakage, and cleaning to an auditable
standard. Every capability described here is part of the shipped product.

---

## Chapter 1 — What OmniForge Is

### 1.1 The platform in one page

OmniForge is an **enterprise analytics and AI workbench**. It takes a raw dataset from
almost any source, grades its quality, prepares it without leaking information into
later evaluation, discovers structure, trains and compares predictive models against
mandatory baselines, explains and audits those models, extends the analysis into
forecasting, causal inference, optimization and simulation, governs the resulting models
through a registry, monitors them in production, and exports the entire evidence chain as
a publication-ready report.

It is designed around three commitments:

| Commitment | What it means in practice |
|---|---|
| **Baseline-first** | No model comparison is presented without strong reference baselines and the measured lift over the strongest one. |
| **Leakage-safe** | Train-only fitting is a first-class product feature (Split Lock), not an analyst afterthought. |
| **Offline-capable** | The core analytics, the deterministic Copilot actions, and all governance run without network access or a third-party model service. |

### 1.2 The fifteen studios

Work is organized into **fifteen studios**, numbered `00` through `14`. Each studio is a
focused workspace with its own controls, charts, and outputs. The studios form a natural
sequence, but any studio can be revisited; the workbench keeps lineage between them.

| # | Studio | What the analyst accomplishes there |
|---|---|---|
| 00 | Ingestion & Intake | Connect a source, run the automatic intake health audit, scope targets and exclusions |
| 01 | Cleaning | Apply an eleven-stage leakage-safe cleaning pipeline with full forensic reversibility |
| 02 | Clustering & Mining | Discover subpopulations, screen anomalies, mine association rules and subgroups |
| 03 | Diagnostics & Baselines | Test statistical assumptions, measure tail risk, rank baseline equations |
| 04 | EDA & Hypothesis | Automated exploratory analysis and a full hypothesis-test battery |
| 05 | Feature Engineering | Create and select engineered predictors, leakage-safe |
| 06 | AutoML & Modeling | Compare multi-backend AutoML, non-parametric analytical models and deep learning |
| 07 | Responsible AI | Explain predictions, audit fairness, calibrate, produce model cards |
| 08 | Forecasting & Decision | Forecast time series, estimate causal effects, optimize, simulate |
| 09 | Specialized AI | Natural-language, vision, graph, recommendation, survival and twin-control analysis |
| 10 | Pipeline Builder | Compose the whole sequence into a repeatable visual pipeline |
| 11 | MLOps & Drift | Register models, govern promotion, detect drift, attribute root causes |
| 12 | Reporting | Compile up to fourteen report sections into many export formats |
| 13 | Copilot | Drive the entire platform through 24 deterministic natural-language actions |
| 14 | Supervisory Control | Monitor a live champion model against a baseline with alarm rules |

### 1.3 Eighteen industry domains

OmniForge ships **eighteen built-in domain plugins**. A domain plugin contributes three
things to the workbench: a realistic sample dataset for onboarding, domain feature
engineering, and domain key-performance-indicator (KPI) computation aligned to a
compliance framework.

| Domain | Display name | Compliance frameworks |
|---|---|---|
| `finance` | Finance & Quantitative Analytics | SOX, Basel-III, PCI-DSS, GDPR |
| `energy` | Energy, Utilities & Smart Grid | NERC-CIP, ISO-50001 |
| `healthcare` | Healthcare & Clinical Analytics | HIPAA, GDPR, FDA-21CFR11 |
| `manufacturing` | Manufacturing & Industry 4.0 | ISO-9001, IATF-16949 |
| `retail` | Retail & E-Commerce | GDPR, CCPA |
| `transportation` | Transportation & Supply Chain | ISO-28000, DOT-Safety |
| `agriculture` | Agriculture & Precision AgTech | GLOBALG.A.P., ISO-14001 |
| `climate` | Climate Science & ESG Analytics | TCFD, CSRD, GHG-Protocol |
| `telecom` | Telecommunications & Network Ops | GDPR, ePrivacy |
| `hr` | HR & People Analytics | EEOC, EU-AI-Act, GDPR |
| `education` | Education & Learning Analytics | FERPA, GDPR, EU-AI-Act |
| `real_estate` | Real Estate & PropTech | Fair-Housing-Act, USPTO-AVM |
| `sports` | Sports Analytics & Performance | GDPR, Athlete-Biometrics |
| `cybersecurity` | Cybersecurity & Threat Detection | NIST-CSF, ISO-27001, SOC2 |
| `government` | Government & Public Policy | FedRAMP, EU-AI-Act, GDPR |
| `bioinformatics` | Bioinformatics & Genomics | HIPAA, GxP, FAIR-Data |
| `materials` | Materials Science & Chemistry | REACH, ISO-17025 |
| `media` | Media, Streaming & AdTech | GDPR, CCPA, COPPA |

A domain is selected by slug (`finance`, `healthcare`, …). Selecting a domain tailors the
sample dataset, the recommended models, the engineered features, and the KPI definitions
that appear in reporting. The plugin SDK allows new domains to be added without modifying
the platform.

### 1.4 How to read this book

This reference is organized into seven parts. Parts I–V cover the analytical core from
ingestion through responsible AI. Part VI covers decision intelligence. Part VII covers
production operations and provides an end-to-end playbook for each of the eighteen domains.
Throughout, three elements recur:

- **Capability** — what the feature does and what the analyst sees.
- **Method** — the mathematical definition the feature actually implements.
- **Judgment** — when to use it, and what can make the result misleading.

---

## Chapter 2 — The Analytical Lifecycle

### 2.1 A business framing

OmniForge is organized around a closed analytical lifecycle rather than a rigid waterfall.
The lifecycle has six recurring activities:

1. **Acquire & assess** — bring data in and establish how trustworthy it is before any
   modeling.
2. **Prepare** — scope the study, prevent leakage, clean to an auditable standard.
3. **Discover** — find structure, anomalies and relationships.
4. **Model & compare** — fit predictive and analytical models, always against baselines.
5. **Explain & govern** — explain, audit fairness, calibrate, register and promote.
6. **Operate & monitor** — score live data, watch for drift, attribute causes, report.

The lifecycle is deliberately cyclical: monitoring output in Studio 11 or Studio 14 routinely
sends the analyst back to preparation in Studio 01.

### 2.2 What happens on first launch

A fresh workbench session is empty by design. The analyst either connects a data source in
Studio 00 or loads a domain sample dataset. The moment a dataset is loaded, the platform
runs the **Initial Intake Auditor** and reports a health grade from **A** to **F**, together
with missingness, duplicate, outlier, constant-column, mixed-type and skewness findings and
any leakage warnings. Nothing is modeled before this grade exists.

### 2.3 The single most important habit

The one practice that separates a trustworthy model from a flattering one is **splitting
before fitting**. OmniForge makes it explicit and mechanical through the **Split Lock**
(Chapter 5). The workbench will not silently compute cleaning statistics, scaling or
imputation over the whole dataset if a lock is active; those statistics are fit on the
training partition and applied unchanged to the holdout.

---

## Chapter 3 — Platform Capabilities at a Glance

### 3.1 Capability layers

| Layer | Capabilities |
|---|---|
| **Interfaces** | React workbench, REST API with OpenAPI documentation, command-line interface, desktop launcher |
| **Intelligence** | Deterministic Copilot actions, automated narrative reporting, multi-backend AutoML |
| **MLOps & governance** | Model registry with staged promotion, drift detection, root-cause attribution, experiment tracking, feature-store freshness |
| **Modeling** | Classical, ensembles, non-parametric analytical models, deep learning, forecasting, causal, optimization, simulation, survival, graph, recommendation |
| **Data foundation** | 33 ingestion formats, leakage-safe cleaning, six-dimension quality profiler, versioning, feature store, synthetic data, multimodal extractors |
| **Governance & trust** | PII guard, encryption, JWT + RBAC/ABAC, hash-chained audit log, Green-AI carbon tracking, compliance validators |

### 3.2 The command line

The `omniforge` CLI exposes the same operations as the workbench for scripted and
scheduled use:

| Command | Purpose |
|---|---|
| `version` | Report version and component alignment |
| `domains` | List the installed domain plugins |
| `quality` | Profile a dataset across the six quality dimensions |
| `clean` | Run the cleaning pipeline on a file |
| `eda` | Produce an exploratory analysis report |
| `automl` | Run an AutoML search from the command line |
| `drift` | Compare two datasets for distribution drift |
| `copilot` | Run a Copilot action headlessly |
| `check` | Verify the installation and capabilities |
| `desktop` | Start the desktop launcher |
| `monitor` | Run supervisory monitoring |
| `sbom` | Generate a software bill of materials |
| `serve` | Start the REST API server |
| `ui` | Start the workbench server |

### 3.3 Programmatic access

Every studio has a REST route under `/api/workbench/`. The Python SDK exposes the same
engines directly — ingestion, cleaning, clustering, diagnostics, feature engineering,
AutoML, non-parametric models, interpretability, fairness, forecasting, causal inference,
optimization, simulation, drift, root-cause attribution, registry, and supervisory
monitoring — so the platform can be embedded in an existing data platform.

---

## Chapter 4 — Ingestion & Intake Audit

### 4.1 Supported sources

Studio 00 connects to a wide range of sources. Format support is verified in the platform's
format registry.

**File formats (33 extensions).**

| Family | Extensions |
|---|---|
| Delimited | `.csv`, `.tsv`, `.txt` |
| Excel | `.xlsx`, `.xls`, `.xlsm` |
| Columnar | `.parquet`, `.pq`, `.feather`, `.ftr`, `.arrow`, `.ipc` |
| Semi-structured | `.json`, `.jsonl`, `.ndjson`, `.xml`, `.yaml`, `.yml`, `.toml` |
| Binary columnar | `.orc`, `.avro` |
| Scientific | `.h5`, `.hdf5`, `.hdf` |
| Object persistence | `.pkl`, `.pickle` |
| Statistical packages | `.sas7bdat`, `.xpt`, `.sav`, `.dta` |

**Database schemes (11).** PostgreSQL, MySQL, SQLite, SQL Server, Snowflake, BigQuery,
Redshift, ClickHouse, DuckDB and MongoDB, plus any SQLAlchemy-compatible dialect.
SQLite and DuckDB are opened **read-only**; DuckDB additionally runs with external access
disabled.

**Cloud and object stores (8 schemes).** S3 (`s3`, `s3a`), Google Cloud Storage (`gs`,
`gcs`), Azure Blob and Data Lake (`az`, `abfs`, `abfss`, `adl`), and HTTP(S).

> **Security note.** Outbound fetches are subject to server-side URL validation with
> per-hop IP pinning, and server-side redirects are not followed automatically. Local file
> paths supplied to the ingestion engine are not confined by the engine itself; the
> deployment should place ingestion roots under an approved directory. Uploads through the
> workbench are size-bounded, and pickle-family uploads are rejected there even though the
> SDK format registry lists them.

### 4.2 The intake health grade

The Initial Intake Auditor produces a grade from **A** to **F**. It is a summary judgment
over several automatic checks:

| Check | What it reports |
|---|---|
| Missingness | Per-column and overall missing rate |
| Duplicates | Exact duplicate rows |
| Outliers | Rows flagged by a robust outlier rule |
| Constant columns | Columns with a single observed value |
| Mixed types | Columns mixing incompatible types |
| Skewness | Distributional asymmetry per numeric column |
| Leakage warnings | Predictors that appear to encode the outcome |

The grade is deliberately conservative: it is a **triage signal**, not a verdict. A grade
of **C** means "investigate", not "reject".

### 4.3 The robust outlier rule at intake

For each numeric column the intake auditor computes the **modified Z-score** using the
median absolute deviation:

$$
M_i = \frac{0.6745\,(x_i - \operatorname{median}(x))}{\operatorname{MAD}(x)},
\qquad
\operatorname{MAD}(x) = \operatorname{median}_j \bigl| x_j - \operatorname{median}(x) \bigr|
$$

A value is flagged when $\lvert M_i \rvert > 3.5$. The constant $0.6745$ is the standard
normal quartile, so $1.4826\,\operatorname{MAD}$ is a consistent estimate of the standard
deviation under normality and the modified Z-score is robust to the outliers it is meant to
detect.

The intake auditor **reports** flagged counts; it does not delete or alter any value.
Deletion and correction are the analyst's decision, taken in Studio 01 where every change
is logged.

### 4.4 Targets and exclusions

Before any modeling, the analyst declares:

- **Target column(s)** — the outcome(s) to be predicted or explained.
- **Exclusions** — columns removed from modeling, with a reason.

Exclusions are reversible and never modify the raw data. Typical exclusions are raw
identifiers, free-text notes, and any field that encodes the outcome after the fact
(a leakage risk). Declaring these here scopes every downstream studio at once.

---

## Chapter 5 — The Split Lock

### 5.1 Why splitting must come first

If the median used to impute missing values, the outlier fences, or the scaling parameters
are computed over the **entire** dataset and the dataset is only then split, information
about the holdout has already entered the training statistics. The holdout is no longer
independent, and reported accuracy is optimistically biased. This is **information
leakage**, and it is the most common way a model that looks excellent in development fails
in production.

The **Split Lock** is the platform's mechanical defense. Once locked:

- Cleaning statistics (medians, means, outlier fences, missingness thresholds) are fit on
  the **training partition only**.
- Feature scaling and clustering centroids are fit on training only.
- The holdout is transformed using the training-fitted parameters.

### 5.2 Split strategies

| Strategy | When to use it | Mechanism |
|---|---|---|
| **Auto** | Default; lets the platform infer the safest strategy | Chooses based on target type and presence of time/group columns |
| **Stratified** | Classification with class imbalance | Preserves class proportions in both partitions |
| **Random** | Large, homogeneous, independently sampled data | Uniform random assignment |
| **Chronological time-series** | Temporal data | Respects time order; later observations go to holdout |

### 5.3 Group and temporal-gap handling

Two advanced controls matter for correctness:

- **Group column.** When multiple rows belong to the same real-world unit (a customer, a
  machine, a site), a random split would put related rows in both partitions and leak
  within-unit information. Supplying the group column makes the split **group-disjoint**:
  every row of a unit goes to the same side.
- **Temporal gap.** In time series, a model trained up to time $t$ predicts $t+1$ onward.
  Features engineered with windows that overlap the boundary can leak. The gap parameter
  removes a buffer of rows between the training end and the holdout start.

### 5.4 Cross-validation interplay

The locked holdout is reserved for **final** evaluation. Model selection during development
uses cross-validation on the training partition. Conflating the two — selecting models on
the holdout and then reporting holdout performance — reintroduces selection bias even with
a lock in place. OmniForge separates the two explicitly.

---

## Chapter 6 — Cleaning

### 6.1 The eleven-stage pipeline

Studio 01 applies eleven named stages in a fixed order. The order is identical when the
parameters are **fit** and when they are **applied**, which is what makes the holdout
transformation valid:

| # | Stage | Action |
|---|---|---|
| 1 | Clean strings | Strip HTML, normalize whitespace |
| 2 | Standardize missing tokens | ``N/A``, ``NA``, ``null``, empty → missing |
| 3 | Infer and cast types | Detect and cast column types |
| 4 | Replace non-finite | $+\infty$, $-\infty$ → missing |
| 5 | Apply domain bounds | Values outside declared limits → missing |
| 6 | Drop high-missing columns | Remove columns above the missingness threshold |
| 7 | Drop exact duplicates | Remove fully duplicated rows |
| 8 | Fuzzy deduplicate | Remove near-duplicates above a similarity threshold |
| 9 | Add missing indicators | Create audit-only `_is_missing` flag columns |
| 10 | Outliers | Detect (IQR, Z, MAD, isolation forest, LOF) |
| 11 | Impute missing | Fill by a chosen imputation family |

### 6.2 Outlier fences with mathematics

Three parametric fences are available. Each is fit on training and applied unchanged to
holdout.

**Interquartile range (IQR) fence.** With $Q_1$, $Q_3$ the first and third quartiles and
$IQR = Q_3 - Q_1$:

$$
\text{flag } x_i \iff x_i < Q_1 - t\,IQR \;\lor\; x_i > Q_3 + t\,IQR
$$

**Standard-deviation (Z) fence.**

$$
\text{flag } x_i \iff \left| \frac{x_i - \bar{x}}{\sigma_x} \right| > t
$$

**Median-absolute-deviation (MAD) fence.**

$$
\text{flag } x_i \iff \left| \frac{x_i - \operatorname{median}(x)}{1.4826\,\operatorname{MAD}(x)} \right| > t
$$

The fence parameter $t$ defaults to $1.5$ for all three families.

> **Do not confuse the two outlier rules.** The intake auditor (Chapter 4) uses the
> modified Z-score $0.6745\,M_i/\mathrm{MAD}$ with a threshold of $3.5$ and only reports.
> The cleaning pipeline uses the fence form above with $t = 1.5$ and can act on the result.
> They use the same robust statistic with different scaling constants and different intents.

**Non-parametric detectors.** Isolation Forest assigns each point an anomaly score

$$
s(x, n) = 2^{-\,E[h(x)] \, / \, c(n)}
$$

where $h(x)$ is the path length to isolate $x$ in a random tree and $c(n)$ is the average
path length of an unsuccessful search in a binary tree of $n$ samples. Local Outlier
Factor compares the local reachability density of a point to that of its neighbors.

### 6.3 Imputation families

| Family | Definition | Best for | Caution |
|---|---|---|---|
| Median | Replace with the column median | Skewed numeric data | Ignores correlations |
| Mean | Replace with the arithmetic mean | Symmetric numeric data | Pulled by outliers |
| Most frequent | Replace with the modal category | Categorical | Amplifies the majority class |
| Constant | Replace with a declared value | Meaningful sentinels | Can create spurious signal |
| KNN | Impute from the $k$ nearest complete rows | Correlated numeric blocks | Costly at scale |
| MICE | Iterative chained regressions | Moderate missingness with structure | Slow; needs a lock |
| Forward fill | Carry the last observed value forward | Ordered time series | Backward fill leaks the future |

### 6.4 Forensic reversibility

Cleaning is **non-destructive by construction**:

- The raw dataset is retained unmodified.
- Every deleted row and column is written to a **forensic deleted-records audit log** with
  the stage, reason and identifiers.
- The workbench supports **undo**, **revert to any prior stage**, and **revert to raw**.
- Clean exports are available in the same formats as ingestion.

Missingness indicators produced by cleaning are marked **audit-only**: they are visible in
the active dataset and in clean exports, but the workbench excludes them from modeling,
feature engineering and training. The exclusion follows the generated column names even
across renaming or workspace restore.

---

## Chapter 7 — Data Quality, Quantified

### 7.1 The six dimensions

OmniForge measures data quality across six dimensions, each scored and combined:

| Dimension | Question it answers |
|---|---|
| **Completeness** | Are the expected values present? |
| **Uniqueness** | Are there unintended duplicates? |
| **Validity** | Do values conform to declared types and ranges? |
| **Consistency** | Are related values mutually coherent? |
| **Accuracy** | Do values match a trusted reference? |
| **Timeliness** | Is the data fresh enough to be useful? |

### 7.2 The composite score

Each dimension yields a score, weighted and combined:

$$
Q = \sum_{k} w_k \, s_k,
\qquad
\sum_{k} w_k = 1
$$

with default weights:

| Dimension | Default weight |
|---|---|
| Completeness | 0.25 |
| Validity | 0.20 |
| Uniqueness | 0.15 |
| Consistency | 0.15 |
| Accuracy | 0.15 |
| Timeliness | 0.10 |

When a dimension is not **evaluable** (for example, accuracy requires a trusted reference
that was not supplied, or timeliness requires a parseable timestamp), its weight is
redistributed across the dimensions that are evaluable. The report returns the
**effective weights** actually used, so the analyst can see which dimensions drove the
final number.

### 7.3 Reference accuracy

Accuracy is scored only where a **trusted reference** exists and both the dataset and the
reference have observed values for the same pair:

$$
\text{accuracy} = \frac{\lvert \{(i,c) : D_{ic} = R_{ic} \} \rvert}{\lvert \{(i,c) : D_{ic}, R_{ic} \text{ observed} \} \rvert}
$$

Rows can be joined by key columns rather than by positional index. Keyed matching requires
unique column labels on both sides and raises a validation error otherwise.

### 7.4 Timeliness

Timeliness requires an evaluable timestamp column. It measures the age of the most recent
observations against a declared maximum-freshness horizon. Data that is complete and
accurate but stale scores well on completeness and accuracy and poorly on timeliness —
which is the correct signal for operational monitoring use cases.

---

## Chapter 8 — Assessing Readiness

### 8.1 A readiness checklist

Before leaving data preparation, confirm:

| # | Check | Why it matters |
|---|---|---|
| 1 | Intake grade reviewed and findings triaged | Prevents modeling on broken inputs |
| 2 | Targets declared | Scopes every downstream studio |
| 3 | Leakage-risk columns excluded | Removes optimistic bias |
| 4 | Split Lock engaged | Guarantees train-only fitting |
| 5 | Group column set if rows cluster by unit | Prevents within-unit leakage |
| 6 | Temporal gap set for time series | Prevents window overlap leakage |
| 7 | Cleaning committed with a log | Provides forensic reversibility |
| 8 | Quality dimensions evaluated or explicitly waived | Makes quality a decision, not an accident |

### 8.2 Common intake failure modes

| Failure mode | Symptom | Remedy |
|---|---|---|
| **Silent leakage** | Excellent holdout score that collapses in production | Engage Split Lock; exclude post-outcome columns |
| **Unit leakage** | Within-unit rows split across partitions | Supply a group column |
| **Boundary leakage** | Time-series windows overlap the split | Set a temporal gap |
| **Sentinel blindness** | Missing values encoded as `0`, `-999`, `N/A` | Standardize missing tokens; declare constants |
| **Constant-column surprise** | A column is a single value everywhere | Drop it; it carries no information |
| **Mixed-type column** | Numeric column with stray text | Let type inference run; inspect the coerced rows |
| **Stale snapshot** | Quality fine, but data is months old | Evaluate timeliness explicitly |

### 8.3 When *not* to clean aggressively

Cleaning has a cost: every removal is a decision that can delete signal. Two situations
call for restraint:

- **Rare-but-real extremes.** In fraud, intrusion and failure prediction, the rare events
  are the target. An outlier fence tuned for a Gaussian assumption can delete exactly the
  rows that matter. Prefer flagging over removal, and prefer robust detectors.
- **Small datasets.** With few rows, deletion compounds quickly. Prefer imputation with an
  indicator, and document the decision in the deleted-records log.

The platform's default posture is conservative: outliers are **flagged for review**, not
removed, unless the analyst explicitly chooses otherwise.

---

*End of Part I. Part II covers unsupervised learning, clustering and data mining.*
---

## Appendix to Part I — Advanced Data Acquisition

### A.1 Connecting to relational databases

Studio 00 opens SQL sources through SQLAlchemy. Each connection URL names a scheme and
credentials:

```
postgresql://user@host:5432/database
mysql://user@host:3306/database
mssql+pyodbc://user@host/database?driver=ODBC+Driver+18
sqlite:///path/to/file.db
duckdb:///path/to/file.duckdb
```

The analyst can load either a named table or an arbitrary **read-only** query. Queries are
validated before execution: identifiers are allow-listed and quoted, and the connection is
constrained to read access. SQLite runs under a SQLite authorizer that permits only
read operations; DuckDB is opened with external access disabled, so a query cannot read the
host filesystem.

### A.2 Reading from cloud object stores

| Prefix | Store |
|---|---|
| `s3://`, `s3a://` | Amazon S3 |
| `gs://`, `gcs://` | Google Cloud Storage |
| `az://`, `abfs://`, `abfss://`, `adl://` | Azure Blob / Data Lake |

**How outbound fetches are protected.** A URL is resolved and validated before any request
leaves the platform. Every hop in a redirect chain is re-validated: the resolved IP is
pinned so that DNS cannot silently change between validation and connection, and the TLS
certificate's subject name must match the original hostname. Redirects are **not** followed
automatically. This defeats the class of attack where a benign-looking URL resolves first to
a trusted host and then, via redirect or DNS, to internal infrastructure.

### A.3 Multi-sheet Excel

Excel workbooks are read sheet-by-sheet. The platform lists available sheets first, and the
analyst selects the one to load. Header rows, merged cells and typed columns are handled at
ingestion rather than left to the analyst to repair downstream.

### A.4 Choosing a load path

| Situation | Recommended path |
|---|---|
| Tabular file under ~1 GB | File upload |
| Table already in a database | SQL load by table name |
| Need a filtered or joined subset | SQL load by query |
| Very wide data, many rows | Parquet or Arrow |
| Streaming or incremental | SDK, in-process DataFrame |
| Sensitive PII | Ingest inside a guarded root, PII guard on |

### A.5 Large and wide data

Two data shapes stress a workbench differently:

- **Tall (many rows, few columns)** — memory-bound. Prefer columnar formats and let the
  analytical engine handle it; the row cap on heavy operations is a deliberate guard.
- **Wide (few rows, many columns)** — statistically bound. Distances concentrate, tests lose
  power, and multicollinearity is inevitable. Reduce dimensionality early (Chapter 12) and be
  suspicious of any model that reports high performance on a very wide dataset with few rows.

---

## Appendix to Part I — The Intake Auditor in Depth

### A.6 What the auditor inspects, column by column

| Inspection | Definition | Why it matters |
|---|---|---|
| Missingness | Share of null / sentinel values | Drives imputation and dropping decisions |
| Cardinality | Number of distinct values | Identifies identifiers vs features |
| Constant / near-constant | Zero or one distinct value | Carries no information |
| High cardinality categoricals | Distinct values approaching row count | Likely an identifier |
| Mixed types | Text and numbers in one column | Indicates parsing failure |
| Skewness | Third standardized moment | Determines transformation need |
| Zero-variance after encoding | Constant once parsed | Silent no-op predictor |
| Duplicate rows | Identical across all columns | Often a join or load artifact |

### A.7 Identifiers masquerading as features

A column with one distinct value per row is an identifier, not a predictor. It carries no
generalizable signal, but a flexible model will happily memorize it and report excellent
in-sample performance that collapses on new data. The intake auditor flags high-cardinality
columns precisely to surface this. Excluding them is almost always correct.

### A.8 The leakage warning

The intake auditor flags columns that appear to encode the outcome. Common patterns:

- a field computed *after* the outcome (discharge disposition, final grade, post-fault
  downtime),
- a field that is a deterministic function of the target,
- aggregate statistics that summarize the target period.

These are the single most dangerous category of defect because they produce models that look
excellent and fail silently. Declare them as exclusions before modeling.

### A.9 Interpreting the health grade

| Grade | Meaning | Action |
|---|---|---|
| **A** | Clean, complete, well-typed | Proceed |
| **B** | Minor issues; few missing or duplicated rows | Proceed with routine cleaning |
| **C** | Systematic issues; missingness or mixed types | Investigate before modeling |
| **D** | Major defects; probable leakage or identifier columns | Investigate and remediate |
| **F** | Not analyzable as loaded | Fix the source or the parse |

The grade is a **triage signal**. It summarizes automatically detectable defects and is
conservative: it cannot detect semantic problems, and a grade of A never means the data is
correct.

---

## Appendix to Part I — Practical Cleaning Decisions

### A.10 Missing-data mechanisms

The right imputation depends on *why* values are missing:

| Mechanism | Pattern | Recommended handling |
|---|---|---|
| **Missing completely at random (MCAR)** | No relation to any variable | Mean/median imputation acceptable |
| **Missing at random (MAR)** | Related to observed variables | KNN or MICE using the correlated predictors |
| **Missing not at random (MNAR)** | Related to the missing value itself | Imputation misleads; model the missingness explicitly |

MNAR is the dangerous case and is common in practice. Income that is missing because it is
high, or a measurement that is absent because the sensor failed at extreme values, cannot be
handled by any imputation that assumes the observed values are representative. Adding a
missingness indicator preserves the signal that the value was absent.

### A.11 Why the indicator often beats a better imputation

Adding a `_is_missing` flag and imputing with the median frequently outperforms a
sophisticated KNN or MICE imputation. The reason is that the **fact of being missing is often
more informative than the imputed value**. The flag costs one column and preserves information
that any imputation destroys.

### A.12 Deduplication

Exact and fuzzy deduplication differ in risk:

| Type | Risk | Guidance |
|---|---|---|
| Exact duplicates | Low | Safe to remove; almost certainly a load artifact |
| Fuzzy duplicates | **High** | Can remove genuinely distinct records; review the flagged pairs |

Fuzzy deduplication uses a similarity threshold (default 0.97). At that threshold the
platform is conservative, but a dataset with legitimately similar records — repeated
measurements on the same unit — should be grouped by unit and deduplicated within-group
rather than globally.

### A.13 When cleaning goes wrong

| Error | Symptom | Prevention |
|---|---|---|
| Over-cleaning | Model has nothing to learn from | Flag outliers, don't delete |
| Under-cleaning | Garbage-in predictions | Profile first, then clean |
| Wrong imputation | Biased coefficients | Choose by missingness mechanism |
| Deleting signal | Rare events vanish | Never fence-delete a rare positive class |
| Silent type coercion | Text becomes NaN | Review type-inference warnings |
| Cleaning before splitting | Holdout statistics leak | Engage Split Lock first |

### A.14 Provenance and the audit trail

Every cleaning action writes to the forensic log with: the stage that acted, the rule
applied, the number of affected rows or columns, the reason, and sample identifiers. This
makes cleaning **reproducible and reviewable** — a reviewer can reconstruct exactly what was
done and challenge it, which is the requirement in any regulated setting.

---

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

---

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

---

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

---

# Part V — Responsible AI, Interpretability & Governance

**Chapters 24–28**

A model that works is not yet a model that is *acceptable*. This part covers **Studio 07 —
Responsible AI**: explaining predictions, auditing fairness, calibrating probabilities, and
producing governance artifacts. It then covers the cross-cutting trust controls that apply
to the whole platform: the PII guard, encryption, audit integrity, access control and
carbon accounting.

---

## Chapter 24 — Interpretability

### 24.1 Two kinds of explanation

| Kind | Question | Methods |
|---|---|---|
| **Global** | Which features matter overall? | Permutation importance, global surrogate, partial dependence |
| **Local** | Why this prediction for this row? | SHAP, LIME, counterfactuals |

Model-intrinsic interpretability (a linear model, a shallow tree, a GAM) is the strongest
form of explanation, because the explanation *is* the model. OmniForge's non-parametric
analytical models exist precisely to make that option available. Post-hoc methods are for
models that cannot explain themselves.

### 24.2 Permutation importance

The idea: if a feature matters, shuffling it should degrade performance. For feature $j$
and $R$ repeats:

$$
\mathrm{PI}_j = \frac{1}{R}\sum_{r=1}^{R}\Bigl[\mathcal{L}^{(r)}_{\text{perm}(j)} - \mathcal{L}^{(r)}_{\text{original}}\Bigr]
$$

**Cautions.**

- Permutation breaks feature correlations, so it can overstate the importance of a feature
  that is redundant with others.
- It is measured on a dataset; on training data it rewards memorization. Measure on holdout.
- Correlated features share credit unpredictably, and the split is not stable across samples.

### 24.3 Shapley values — the theoretical foundation

Shapley values from cooperative game theory distribute a prediction among the features
fairly, satisfying efficiency, symmetry, dummy and additivity. For feature $j$ in feature
set $F$:

$$
\phi_j = \sum_{S \subseteq F \setminus \{j\}}
\frac{\lvert S \rvert!\,(\lvert F \rvert - \lvert S \rvert - 1)!}{\lvert F \rvert!}
\Bigl[ f(S \cup \{j\}) - f(S) \Bigr]
$$

and they satisfy the efficiency identity

$$
\sum_{j=1}^{p} \phi_j = f(x) - \mathbb{E}[f(X)]
$$

**The computational problem.** The exact sum requires $2^p$ coalition evaluations —
infeasible beyond about a dozen features. OmniForge therefore estimates $\phi_j$ by
**Monte-Carlo permutation sampling**: draw background rows and random permutations, and for
each permutation take the marginal contribution of placing feature $j$ last. The estimate
converges to the true Shapley value but carries sampling noise.

**Reporting constraint.** Because the estimate is sampled, the platform reports the sample
size used. A SHAP value quoted from a small sample is an approximation with visible error.

### 24.4 LIME — local surrogate

LIME fits an interpretable surrogate around one prediction. For a point $x$, generate
perturbed samples $z = \sigma \odot \epsilon$ with $\epsilon \sim \mathcal{N}(0, 0.35^2)$,
weight them by proximity:

$$
w_i = \sqrt{\exp\!\left(-\frac{\lVert z_i \rVert_2^2}{\sigma_w^2}\right)},
\qquad
\sigma_w = 0.75\sqrt{p}
$$

and fit a weighted ridge regression. The reported **local fidelity** $R^2$ says how well the
surrogate matches the real model *near that point*. A low fidelity means the local
explanation is not trustworthy — check it before quoting.

### 24.5 Partial dependence and ICE

**Partial dependence** averages the prediction over the observed distribution while fixing
one feature:

$$
\mathrm{PD}_j(g) = \mathbb{E}_{X_{-j}}\bigl[ f(g, X_{-j}) \bigr]
$$

**Individual conditional expectation (ICE)** plots the same sweep for one row, revealing
heterogeneity that averaging hides.

**Cautions.**

- PDP assumes features are independent. With correlated features, sweeping one through
  impossible combinations produces misleading curves.
- The grid is limited (a quantile range with a modest resolution over a capped row sample),
  so extreme regions are not shown.
- A flat PDP means no *average* effect; ICE curves may still reveal strong effects that
  cancel in the average.

### 24.6 Counterfactuals

A counterfactual answers "what is the smallest change that would flip this prediction?"
OmniForge uses the Wachter/DiCE formulation, minimizing a **scaled** $\ell_1$ distance so
that a change in a large-unit feature and a small-unit feature are treated comparably:

$$
\min_{\delta} \; \sum_j \frac{\lvert \delta_j \rvert}{\mathrm{MAD}_j},
\qquad
\mathrm{MAD}_j = 1.4826 \cdot \operatorname{median}\bigl(\lvert x_j - m_j \rvert\bigr)
$$

A sparsity prior prefers few changes, and empirical or declared bounds keep the
counterfactual in the feasible domain.

**A caution with regulatory weight.** A counterfactual that changes a protected attribute is
not an actionable recommendation; it is a statement about the model. Report only
counterfactuals that correspond to things the subject can actually change.

---

## Chapter 25 — Fairness Auditing

### 25.1 Why statistical fairness is contested

There is no single "fair" model. Several fairness definitions are mutually incompatible: a
model cannot simultaneously satisfy equal selection rates and equal error rates when base
rates differ between groups. The auditor's job is to **measure** each definition, not to
declare the model fair.

### 25.2 Disparate impact

The **four-fifths rule**, from US employment practice, compares selection rates across
groups. OmniForge computes:

$$
\mathrm{DI} = \frac{\min_g r_g}{\max_g r_g}
$$

where $r_g$ is the selection rate (positive-decision rate) for group $g$.

| Value | Conventional reading |
|---|---|
| $< 0.80$ | **Adverse impact** — flagged by the auditor |
| $0.80$–$1.25$ | Customary acceptable band |

> **What the platform actually enforces.** The auditor raises a finding only when
> $\mathrm{DI} < 0.80$. There is **no upper bound**: a DI above 1, indicating the
> reference group is selected less often, is **not** flagged. The $[0.80, 1.25]$ band is a
> conventional engineering reading, not an enforced threshold. Reading the tool's verdict
> as a two-sided test is a mistake.

The implementation uses the ratio of minimum to maximum group selection rate, returning
$1.0$ when the maximum rate is effectively zero (following Fairlearn parity).

### 25.3 Demographic parity

The difference in selection rates between the most and least-selected group:

$$
\Delta_{\mathrm{DP}} = \max_g r_g - \min_g r_g
$$

The default tolerance is $0.10$. This criterion ignores base rates entirely, which is
exactly why it can conflict with equalized odds.

### 25.4 Equalized odds (and equal opportunity)

Equalized odds requires equal true-positive **and** false-positive rates across groups:

$$
P(\hat{Y} = 1 \mid Y = y, A = a) = P(\hat{Y} = 1 \mid Y = y, A = b)
\quad \forall\, y \in \{0, 1\}
$$

The reported violation is

$$
\max\Bigl( \max_g \mathrm{TPR}_g - \min_g \mathrm{TPR}_g,\;
\max_g \mathrm{FPR}_g - \min_g \mathrm{FPR}_g \Bigr)
$$

**A deliberate design decision.** When any group contains no positives or no negatives, this
statistic is **NaN**, not zero. It is impossible to estimate a TPR for a group with no
positive cases, and silently reporting $0$ would hide a genuine data limitation.

**Equal opportunity** is the weaker criterion restricting the constraint to
$y = 1$ only.

### 25.5 Uncertainty on fairness metrics

A selection rate is an estimate. OmniForge reports confidence intervals:

- **Unclustered** — Bonferroni-corrected Clopper–Pearson intervals per group.
- **Clustered** — a Bonferroni-weighted Hoeffding margin, because clustered observations are
  not independent.

Disparate-impact intervals are constructed from the group intervals. A DI of $0.79$ whose
interval spans well above $0.80$ is not evidence of violation.

### 25.6 Testing for statistical parity

For two groups the platform uses Fisher's exact test. For three or more it uses the Pearson
chi-square, falling back to a Monte-Carlo permutation test when any expected frequency is
below five. This preserves validity in sparse tables, where the asymptotic chi-square
approximation fails.

### 25.7 Mitigation — and its limits

Three families of mitigation are available as **recommendations or optional
post-processing**, never as silent automatic changes:

| Family | Method | Effect |
|---|---|---|
| **Pre-processing** | Kamiran–Calders reweighing | Adjusts training weights |
| **Post-processing** | Group-specific thresholds | Adjusts decisions per group |
| **In-processing** | Constrained optimization | (Not applied in the workbench) |

**Kamiran–Calders reweighing** assigns each (group, outcome) cell a weight:

$$
w_{s,y} = \frac{P(s)\,P(y)}{P(s, y)}
$$

This makes the reweighted sample independent between group and outcome, so a model trained
on it has less opportunity to encode the disparity.

**Group threshold post-processing** finds a per-group decision threshold that equalizes a
target statistic, searching a grid and trading off the parity gap against accuracy.

**The honest framing.** Mitigation changes the model's trade-off between accuracy and
parity. It does not make the model "fair" in every sense, and it can harm the group it is
meant to protect. Every mitigation must be documented, evaluated on the same holdout, and
audited — which is what the registry's fairness gate enforces (Chapter 27).

---

## Chapter 26 — Calibration and Conformal Prediction

### 26.1 Why calibration is separate from discrimination

A model can rank observations perfectly (excellent discrimination) and still produce
probabilities that are systematically wrong (poor calibration). If the model says "70%
chance" for a set of cases, roughly 70% of them should be positive. Discrimination asks
whether positives rank above negatives; calibration asks whether the numbers are honest.

### 26.2 Calibration error

Bin the predictions by confidence and compare predicted confidence to observed accuracy:

$$
\mathrm{ECE} = \sum_{b=1}^{B} \frac{n_b}{n}\,\Bigl\lvert \overline{\mathrm{acc}}_b - \overline{\mathrm{conf}}_b \Bigr\rvert
$$

$$
\mathrm{MCE} = \max_b \Bigl\lvert \overline{\mathrm{acc}}_b - \overline{\mathrm{conf}}_b \Bigr\rvert
$$

ECE is a weighted average deviation; MCE is the worst bin. Quantile binning adapts to the
prediction distribution, which is preferable to equal-width bins for skewed outputs.

### 26.3 The Brier score and its decomposition

The Brier score is the mean squared error of a probability forecast:

$$
\mathrm{Brier} = \frac{1}{n}\sum_i (\hat{p}_i - y_i)^2
$$

and it decomposes into three interpretable components:

$$
\mathrm{Brier} = \underbrace{\overline{(\hat{p} - \bar{y}_{\text{bin}})^2}}_{\text{reliability}}
- \underbrace{\overline{(\bar{y}_{\text{bin}} - \bar{y})^2}}_{\text{resolution}}
+ \underbrace{\bar{y}(1 - \bar{y})}_{\text{uncertainty}}
$$

**Reliability** is calibration error (lower is better). **Resolution** is how much the
forecast distinguishes cases (higher is better). **Uncertainty** is a property of the data
that no model can change. This decomposition is the single best summary of probabilistic
forecast quality.

### 26.4 Calibration methods

| Method | What it fits | Best for |
|---|---|---|
| **Temperature scaling** | One scalar $T$ applied to logits | Neural networks |
| **Platt scaling** | A logistic regression on the score | SVMs and margin models |
| **Isotonic** | A monotone step function | Large data, flexible |

Temperature scaling divides logits by $T$ before the softmax. It is attractive because it
**preserves the ranking** — it cannot change accuracy, only calibration.

### 26.5 Conformal prediction

Conformal methods convert any model into one with a finite-sample coverage guarantee.
Given a calibration set of scores and a miscoverage level $\alpha$, the split-conformal
quantile of the calibration scores gives a prediction interval (or set) such that

$$
P\bigl(Y \in \mathcal{C}(X)\bigr) \ge 1 - \alpha
$$

under exchangeability of calibration and test data.

**The assumption that matters.** Exchangeability fails under distribution shift and for
ordered time series. A conformal guarantee that holds in i.i.d. data does not automatically
transfer to production traffic that has drifted. OmniForge reports coverage measured on
held-out data rather than asserting the theoretical bound.

---

## Chapter 27 — Model Cards and Governance

### 27.1 What a model card records

A model card is the human-readable summary of a model's purpose, performance, limitations
and intended use. OmniForge generates cards capturing:

| Section | Content |
|---|---|
| **Intended use** | Task, population, decision context |
| **Training data** | Source, size, date range, known limitations |
| **Performance** | Metrics on the holdout, with the baseline comparison |
| **Fairness** | Each fairness metric with its confidence interval |
| **Limitations** | Known failure modes and out-of-scope uses |
| **Governance** | Owner, risk tier, approved domains, review date |

### 27.2 The fairness promotion gate

The registry enforces a gate at the transition to **Production**:

- promotion is **blocked** when a fairness audit has record of failure, or
- when the gate is enabled and no current fairness evidence is bound to both the artifact and
  its holdout.

An authorized override requires an explicit **auditable reason**, which is recorded with the
approver. This is the mechanism that turns "we considered fairness" into "fairness was
required, and any exception is on the record".

### 27.3 Risk tiering

Models carry a risk tier (default: medium). Higher tiers imply stricter review, more
frequent re-validation, and tighter monitoring thresholds in production. The tier is carried
through the registry and surfaced in reporting.

---

## Chapter 28 — Trust Controls Across the Platform

### 28.1 The PII guard

The zero-trust PII guard inspects data for personally identifiable information and applies
one of three policies:

| Policy | Behavior |
|---|---|
| `pseudonymize` | Replace each PII cell with a deterministic, tenant-bound token |
| `block` | **Fail closed** — raise an error if any PII is detected |
| `off` | Report findings without altering data |

Pseudonyms are derived by keyed hash, so the same value maps to the same token within a
tenant but cannot be reversed or correlated across tenants. Detection is pattern-based over
string-typed columns and is therefore **heuristic**: it will miss PII in unexpected formats
and may flag benign data. It is a guard, not a guarantee.

### 28.2 Encryption

| Layer | Mechanism |
|---|---|
| Artifacts and payloads | AES-256-GCM authenticated encryption |
| Legacy compatibility | Fernet token decryption |
| Key resolution | Environment → settings → host-local 0600 keyfile |
| Production requirement | Explicit, high-entropy, non-placeholder secret **required** |

Keys are host-local. A workspace encrypted on one host does not decrypt on another unless
the key is shared deliberately. This is a security property, not a defect — but it has an
operational consequence for backup and migration planning.

### 28.3 The audit trail

The audit log is append-only, hash-chained and MACed:

- each record carries an event hash and a chain MAC,
- verification requires both, and a break anywhere in the chain is detectable,
- an optional out-of-band **checkpoint anchor** (RFC 9162-style) allows an external witness
  to confirm that the chain has not been rewritten,
- cross-process safety is maintained with file locking plus prefix digest verification.

There is no unsigned verification path. An audit record that fails verification is treated
as invalid, not merely suspicious.

### 28.4 Access control

| Mechanism | Detail |
|---|---|
| **Authentication** | HS256 JWT with claims for subject, roles, tenant, scopes, issue and expiry |
| **Roles** | Tenant-scoped `admin`, `data_scientist`, `mlops_engineer`, `analyst`, `viewer` |
| **Cross-tenant** | Only `platform_admin`; every cross-tenant decision is audited |
| **Route permissions** | Sensitive routes require a specific permission (train, promote, report, copilot) |
| **Session isolation** | Workbench state is reachable only through a tenant-scoped session identifier |

Tenant `admin` is strictly tenant-scoped. Cross-tenant access without
`platform_admin` is denied and logged.

### 28.5 Green-AI carbon accounting

Every AutoML and forecasting run reports estimated emissions in grams CO₂-equivalent, based
on regional grid carbon intensity and measured compute. Combined with the carbon and latency
budgets (Chapter 20), this lets an organization treat sustainability as a modeling
constraint rather than a report written after the fact.

### 28.6 Compliance validation

Domain plugins declare the compliance frameworks relevant to their vertical, and the
platform exposes compliance validators for common controls. These validators produce
evidence for review; they do not certify compliance. Certification remains a human,
organizational act.

---

*End of Part V. Part VI covers forecasting, causal inference, optimization and simulation.*
---

## Appendix to Part V — Interpretability in Practice

### A.1 Choosing an explanation method

| Goal | Method | Reads as |
|---|---|---|
| Which features matter overall | Permutation importance | A ranked list |
| Which features drove **this** decision | SHAP (local) | Signed contributions summing to the prediction |
| How does the model behave across a range | PDP / ICE | A curve per feature |
| What would change the outcome | Counterfactual | A minimal feature edit |
| A simple stand-in model | LIME / global surrogate | A small tree or linear rule |

### A.2 SHAP consistency checks

Shapley values satisfy an efficiency identity:

$$
\sum_{j=1}^{p} \phi_j = f(x) - \mathbb{E}[f(X)]
$$

so the attributions **sum exactly** to the prediction's deviation from the baseline. Check
this: if the sum is far from the observed deviation, the estimate has not converged. This is
the single most useful sanity check on a SHAP output.

### A.3 Correlated features break local importance

Two features correlated at 0.95 can both show near-zero SHAP importance while being
individually essential. The attribution distributes their joint contribution between them in
a way that depends on the background sample. When a group of correlated features all look
unimportant, treat their **combined** importance as the meaningful quantity.

### A.4 PDP versus ICE

| Plot | Shows | Hides |
|---|---|---|
| PDP (average) | The mean effect | Cancellation across rows |
| ICE (per-row) | Each row's curve | The overall trend |

A flat PDP with strongly sloped ICE curves means the model treats different rows very
differently and the effects cancel on average. Averaging hides exactly the interaction you
most need to see.

### A.5 Counterfactuals must be actionable

A counterfactual that says "change age by 12 years" is a statement about the model, not a
recommendation. A counterfactual that says "reduce the outstanding balance by $4{,}000$"
describes an action the subject can take. Report only actionable counterfactuals, and never
report one that varies a protected attribute.

### A.6 A worked explanation review

**Prediction.** Loan application scored 0.71 probability of default; the decision threshold
is 0.5, so the application is declined.

| Attribution | Value | Interpretation |
|---|---|---|
| Debt-to-income ratio | $+0.28$ | Main factor pushing toward default |
| Number of recent enquiries | $+0.19$ | Secondary driver |
| Length of credit history | $-0.11$ | Protective |
| Employment tenure | $-0.05$ | Mildly protective |
| Sum | $+0.31$ | Should equal $0.71 -$ baseline ($0.40$) ✓ |

The efficiency check confirms the estimate is converged. The two positive attributions
identify exactly what would need to change for the decision to differ — and both are
documented, quantified, and explainable to the applicant.

---

## Appendix to Part V — Fairness in Depth

### A.7 The impossibility results

Fairness definitions conflict mathematically. When base rates differ between groups, a
classifier cannot simultaneously satisfy:

- **Calibration** — predicted probability equals true probability within each group,
- **Equal error rates** — equal false-positive and false-negative rates across groups.

This is not a limitation of the auditor; it is a **theorem**. Any fairness assessment must
therefore state *which* definition it prioritizes, and accept the trade-off that follows.

### A.8 The four fairness families

| Family | Core idea | Failure mode |
|---|---|---|
| **Group-blind** | Ignore the attribute entirely | Proxy discrimination persists |
| **Group-aware** | Use the attribute to correct disparities | Legally restricted; may reduce accuracy |
| **Individual fairness** | Similar individuals treated similarly | Needs a similarity metric |
| **Counterfactual fairness** | Decision unchanged under a hypothetical attribute flip | Hard to estimate |

### A.9 A worked fairness review

**Situation.** A credit model's approval rates: group A 62%, group B 48%.

$$
\mathrm{DI} = \frac{\min(0.62, 0.48)}{\max(0.62, 0.48)} = \frac{0.48}{0.62} = 0.774
$$

$\mathrm{DI} < 0.80$, so the auditor flags adverse impact. **But** the confidence interval is
$[0.71, 0.84]$ — it includes $0.80$. The point estimate crosses the threshold, the interval
does not exclude it cleanly, and the correct conclusion is *inconclusive, monitor closely*,
not *confirmed violation*.

**What to investigate next.** Whether a legitimate credit factor (e.g. tenure in the credit
file, which correlates with age) explains the gap. If so, the disparity may be a valid
business reason rather than discrimination — a determination requiring human judgment and,
in many jurisdictions, documented justification.

### A.10 Why there is no upper bound in the implementation

The auditor computes $\mathrm{DI} = \min_g r_g / \max_g r_g$, which is by construction
$\le 1$. It flags only when DI falls below $0.80$. A reverse disparity — where the reference
group is selected less often — is still captured, because it drives DI below 1 in the same
direction. The customary $[0.80, 1.25]$ band quoted in policy documents refers to a ratio
computed the other way (unprivileged over privileged), where values above 1.25 would indicate
reverse disparity; the platform's min/max formulation collapses both directions into one
number below 1.

### A.11 Calibration across groups

A model can be well-calibrated **overall** and badly calibrated within a group. If group A is
predicted "70% positive" but is only 55% positive, decisions made on that probability are
systematically wrong for group A even though the overall calibration looks fine. Always
compute calibration per group, not just globally.

### A.12 Mitigation as a trade-off, not a fix

Kamiran–Calders reweighing adjusts the training distribution:

$$
w_{s,y} = \frac{P(s)\,P(y)}{P(s, y)}
$$

This makes the attribute statistically independent of the outcome in the training data, which
reduces the model's ability to encode the disparity. **The cost** is that the model may be
less accurate overall and the disparity may reappear through proxy features. Mitigation is a
documented trade-off that must be re-audited, not a one-time fix.

---

## Appendix to Part V — Governance Case Study

### A.13 Registering and promoting a model under a fairness gate

1. **Register** at stage *None* with owner, intended use, approved domains and risk tier.
2. **Attach** the fairness audit to the artifact and its holdout — the gate checks this binding,
   not just the existence of a report.
3. **Audit** and confirm the gate passes, or document an override reason if it does not.
4. **Promote** to *Staging*; validate on data the model has not seen.
5. **Promote** to *Production* — the gate re-checks at this boundary.
6. **Monitor** in the Supervisory Control Room; a drift alarm may send the model back to *Staging*.
7. **Rollback** if the champion degrades; the previous version is retained for exactly this reason.

### A.14 Risk tiering drives monitoring intensity

| Risk tier | Typical use | Monitoring posture |
|---|---|---|
| **Low** | Internal analytics, no individual effect | Monthly review |
| **Medium** | Operational decisions affecting individuals | Continuous drift + accuracy monitoring |
| **High** | Regulated decisions (credit, employment, health) | Fairness gate, frequent audit, human review |

The risk tier is set at registration and carried through every subsequent governance step.

### A.15 The audit trail and legal defensibility

The append-only, hash-chained audit log exists so that a decision can be **reconstructed**:
which model, which version, which inputs, which explanation, who approved promotion. In a
regulated review, the question "why was this person declined?" must have an answer traceable
to a specific artifact. That traceability is the entire point of the audit design.

---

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
(Bernoulli 15% adding 30 days × USD 12k/day).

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

---

# Part VII — Production Operations, Governance & Industry Playbooks

**Chapters 34–40**

This final part covers what happens after a model is built: registering and promoting it,
detecting and attributing drift, monitoring it in production, orchestrating pipelines,
reporting, and driving the whole platform through natural language. It closes with an
end-to-end playbook for each of the eighteen industry domains.

---

## Chapter 34 — The Model Registry

### 34.1 Why a registry

A model exists in many forms: a fitted artifact, a version, a training dataset, a set of
metrics, an approval. Without a registry these fragments scatter and the organization loses
track of what is actually serving. OmniForge's registry is the single system of record for
model identity, version, stage and governance evidence.

### 34.2 Stages

| Stage | Meaning |
|---|---|
| **None** | Registered but not evaluated for use |
| **Staging** | Candidate; under review and validation |
| **Production** | Approved and serving |
| **Archived** | Retired; retained for lineage and rollback |

Transitions are explicit and audited. A model never moves between stages accidentally.

### 34.3 Semantic versioning

Each registered model receives a monotonically increasing version. Every version carries its
artifact, its metrics, its training provenance and its governance metadata. The same model
name can therefore accumulate versions over time, and any version can be retrieved by name
and number.

### 34.4 The fairness promotion gate

The transition to Production is gated (Chapter 27). It blocks when a fairness audit has
failed, or when the configured gate requires current fairness evidence and none is bound to
the artifact and its holdout. An override demands a recorded reason and is audited. This is
the mechanism that operationalizes responsible AI: the gate is a hard stop, not a checklist
item.

### 34.5 Rollback

Rollback returns a model name to a previous version. It is a first-class operation because
the reliability of a promoted model is measured, not assumed: a degraded champion must be
reversible in seconds.

### 34.6 Experiment tracking and feature freshness

Alongside the registry, the platform records experiments (parameter sets, metrics, artifacts)
so that a result can be reproduced. It also reports **feature-store freshness** — online
vector counts, expired vectors and per-view staleness — because a model served against a
stale feature store produces confidently wrong predictions regardless of how good the model
is.

---

## Chapter 35 — Drift Detection and Root-Cause Attribution

### 35.1 Three kinds of drift

| Kind | What changes | Example |
|---|---|---|
| **Covariate (data) drift** | Input distribution $P(X)$ | Sensors recalibrated, customer mix shifts |
| **Label drift** | Outcome distribution $P(Y)$ | Base rate changes with policy |
| **Concept drift** | Relationship $P(Y \mid X)$ | Customer behavior genuinely changes |

The first is detectable without labels. The second and third require outcome feedback and
are therefore slower to detect.

### 35.2 Population Stability Index

The workhorse drift metric compares binned distributions:

$$
\mathrm{PSI} = \sum_{b=1}^{B} (q_b - p_b)\ln\frac{q_b}{p_b}
$$

where $p_b$ and $q_b$ are the reference and current bin proportions. Bins are
**quantiles of the reference distribution**, so each reference bin holds a comparable share
of mass, and the outer bins are open-ended to absorb extremes.

**The engine's specifics.** Probabilities are floored at a small epsilon and then
renormalized, which guarantees the divergence is non-negative. A constant reference column
falls back to a two-bin constant-versus-shifted comparison. A two-valued numeric feature is
split at its midpoint so that a shift remains detectable.

| PSI | Reading |
|---|---|
| $< 0.10$ | Stable |
| $0.10$–$0.25$ | Investigate |
| $\ge 0.25$ | Major shift; consider retraining |

### 35.3 The other drift metrics

| Metric | Strength |
|---|---|
| **Kolmogorov–Smirnov** | Distribution-free; sensitive to any CDF difference |
| **Wasserstein distance** | Metrical; has the units of the feature |
| **Jensen–Shannon divergence** | Symmetric, bounded, numerically stable |
| **Chi-square** | Categorical feature drift |
| **Page–Hinkley** | Sequential change detection |
| **ADWIN** | Adaptive windowing; scale-equivariant |

**The status rule is a disjunction, not a PSI ladder.** A feature is marked
**critical** when PSI crosses the critical threshold, and **warning** when PSI crosses the
warning threshold **or** the KS test is significant. A WARNING can therefore arise from KS
alone with a small PSI. Reading only the PSI column will misdiagnose why a feature was
flagged.

**ADWIN caveat.** The adaptive-windowing detector is scale-equivariant and uses window
variance in its leading term and observed range in its linear term. It makes no promise
about false-alarm rate on unbounded streams, and its alarm indices refer to the finite-only
stream.

### 35.4 Root-cause attribution

Drift tells you *that* something moved. Attribution tells you *what* moved and *why*.

The pipeline is:

1. **Detect** per-feature drift.
2. **Attribute** each drifted feature's contribution to the prediction shift.
3. **Structure** the features into a directed graph of suspected dependencies.
4. **Classify** each drifted feature as a root cause or a symptom.
5. **Prescribe** remediation.

**The attribution quantity** is the change in model output caused by substituting one
feature's values between the two cohorts. OmniForge uses a **symmetric (antithetic)**
definition that averages both substitution directions:

$$
\phi_j = \tfrac{1}{2}\Bigl[
f\bigl(x_{\text{ref}}[j \leftarrow x_{\text{live},j}]\bigr) - f(x_{\text{ref}})
+ f(x_{\text{live}}) - f\bigl(x_{\text{live}}[j \leftarrow x_{\text{ref},j}]\bigr)
\Bigr]
$$

Averaging the two directions cancels much of the first-order interaction bias that a
one-directional substitution would carry.

**The graph.** A constraint-based skeleton removes an edge between two features when they
are conditionally independent given a conditioning set, at a configurable significance
level. The remaining edges are oriented by a priority chain:

1. **Temporal onset** — whichever feature began drifting earlier is upstream (strongest
   signal, requires a time column).
2. **Drift magnitude** — the larger shift is more likely the source.
3. **Naming heuristics** — sensor/process names score upstream; derived/KPI names score
   downstream.
4. **Column order** — a deterministic tiebreak.

Cycles are broken by removing the weakest-oriented edge.

**Root cause versus symptom.** A drifted feature with no drifted ancestors is a **root
cause**; a drifted feature with drifted ancestors is a **symptom**. This distinction is the
practical payload of the analysis: remediating a symptom wastes effort while the upstream
cause continues to move.

**Confidence.** The reported confidence is a bounded heuristic combining drift strength and
attribution strength:

| Classification | Confidence |
|---|---|
| Root cause with descendants | $\min(0.5 + 0.3d + 0.2a,\; 1)$ |
| Isolated root cause | $\min(0.4 + 0.3d + 0.2a,\; 1)$ |
| Symptom | $\min(0.5 + 0.2\min(n_{\text{anc}},3)/3 + 0.2d,\; 1)$ |
| Unclassified | $0$ |

where $d = \min(\lvert \mathrm{PSI} \rvert, 1)$ and
$a = \min(\lvert \phi_j \rvert, 1)$. This is a **ranking score, not a probability**.

---

## Chapter 36 — Supervisory Control Room

### 36.1 The operating question

In production, the question is not "what is the model's accuracy?" but "is today's data still
inside the envelope where the model is valid?" The **Supervisory Control Room** watches a
champion model against a reference baseline on live data and raises alarms when tolerance
rules are breached.

### 36.2 Tolerance rules

| Rule | Formula | Use |
|---|---|---|
| **Max % error** | $\lvert y - \hat{y} \rvert / \lvert y \rvert \times 100$ | Scale-free KPIs |
| **Max absolute error** | $\lvert y - \hat{y} \rvert$ | Known-scale quantities |
| **Sigma Z** | $z = (y - \hat{y})/\sigma_{\text{train}}$ | Statistical process control |
| **Baseline ratio** | $R = y / \hat{y}_{\text{baseline}}$ within a band | Regime comparison |

> **The percentage-error rule is eligibility-gated.** The denominator is the observed
> magnitude, and the rule is defined only where that magnitude is positive. Rows with a zero
> observed value are **excluded** (reported as not-applicable), not divided by an epsilon.
> Epsilon flooring would produce arbitrarily large percentages near zero; exclusion is the
> honest treatment.

### 36.3 The three-status LED model

The default status thresholds are:

| Status | Condition |
|---|---|
| **HEALTHY** | $\lvert z \rvert < 2$ |
| **WARNING** | $2 \le \lvert z \rvert < 3$ |
| **CRITICAL ALARM** | $\lvert z \rvert \ge 3$ |
| **WARNING (fraction)** | A configurable fraction of the critical limit triggers warning earlier |

In a Gaussian process, $\lvert z \rvert \ge 3$ has probability roughly $0.27\%$. A run of
such points is not noise; it is evidence the process or the model has changed.

### 36.4 Baseline comparison as the primary diagnostic

Comparing the champion to a baseline answers a different question from accuracy: *is the
champion still adding value?* A champion and a baseline can both degrade together under
drift, in which case the champion is still the best available model. They can diverge, in
which case the champion's assumptions have broken. The baseline ratio band makes this
visible.

### 36.5 Signed attribution and the residual

On breach, the platform attributes the deviation between current and reference conditions:

- **Increase drivers** — features whose change pushed the prediction up,
- **Decrease drivers** — features whose change pushed it down,
- **Unexplained residual** — the part of the actual-vs-prediction gap the observed inputs
  cannot account for.

The residual is the crucial output. If the observed inputs explain the deviation, the cause
is a measurable process change. If they do not, the cause is unmeasured: a sensor fault,
an external disturbance, or a model that no longer applies. That distinction determines
whether the operator investigates the process or the model.

### 36.6 The remediation playbook

Breaches generate a prioritized corrective playbook (priority-ordered), because in an
operational setting the value of an alarm is the action it triggers. A ranked list is the
difference between an alert and a diagnosis.

### 36.7 Inputs

The control room accepts live data from uploaded files, SQL queries, Access databases,
simulated fault streams, and single-record probes. The **simulated fault stream** is valuable
for training operators: it injects controlled excursions so the alarm rules can be exercised
before they are needed.

---

## Chapter 37 — Pipeline Orchestration

### 37.1 Why pipelines

A repeated analysis should be a repeatable artifact, not a sequence someone remembers. The
**Pipeline Builder** composes stages — quality, clean, EDA, feature engineering, AutoML —
into a validated directed acyclic graph.

### 37.2 Validation

The graph is checked for cycles before execution using a topological ordering. A cyclic
graph cannot be executed and is rejected at build time, not at run time.

### 37.3 Content-addressed caching

Each step's output is cached under a key derived from **the content that determines it**, not
from its name or position. If nothing relevant changed, the cached result is reused; if
anything relevant changed, the key changes and the step recomputes. This makes iteration
fast and correct.

**The key includes:**

- the full state snapshot at the step's entry,
- the digest of the step's code,
- a build identity covering the Python and package versions,
- a cache namespace.

**Integrity.** Cached artifacts are signed. A payload that fails signature verification is
discarded with a warning and recomputed — the pipeline never trusts a cache entry it cannot
verify.

### 37.4 Export

A validated pipeline can be exported as Mermaid for documentation and as Python for
execution. Export is performed without evaluating embedded expressions, which prevents
injection through pipeline definitions.

---

## Chapter 38 — Reporting

### 38.1 The fourteen sections

Studio 12 compiles an executive report from a catalog of fourteen selectable sections:

| # | Section | Content |
|---|---|---|
| 1 | Executive summary | Overview, dimensions, KPI scorecard |
| 2 | Analyses performed | Chronological audit of every action |
| 3 | Data exclusions | What was removed and why |
| 4 | Intake audit | Post-ingestion defect scan |
| 5 | Quality diagnostics | Six-dimension scorecard and statistical diagnostics |
| 6 | Clustering & anomalies | Segmentation metrics, rules, subgroups |
| 7 | EDA & hypothesis | Distributions, correlations, tests |
| 8 | Feature engineering | Derived features and selection |
| 9 | Modeling leaderboard | Model comparison with baselines and lift |
| 10 | Mathematical equations | Formula catalog with variables and rules |
| 11 | Future predictions | Forecasts and scenarios |
| 12 | Responsible AI governance | Fairness, explanations, model card |
| 13 | Decision intelligence | Causal, optimization and simulation findings |
| 14 | Recommendations | Prioritized guidance |

Sections are individually selectable, so the same analysis can produce a one-page executive
brief and a full technical dossier.

### 38.2 The formula catalog

The equations section is generated from structured formula records, each carrying: the
mathematical expression, its variables and parameters, the computational rule, a plain
explanation, and the scope of application. This is what makes the report auditable — a
reviewer can see not just the result but the exact method behind it.

### 38.3 Export formats

| Format | Use |
|---|---|
| **PDF** | Distribution and archiving |
| **XLSX** | Further analysis by reviewers |
| **DOCX** | Editing and corporate templates |
| **PPTX** | Executive presentation |
| **HTML** | Web publication |
| **Markdown** | Version control and review |
| **CSV / JSON** | Machine consumption |
| **LaTeX** | Publication |
| **Jupyter notebook** | Reproducible re-execution |

---

## Chapter 39 — The Copilot

### 39.1 What it is — and is not

The OmniForge Copilot is a **deterministic action layer**: it maps natural-language requests
to a fixed catalog of 24 tools. It is not a general-purpose language model, and it does not
invent analysis. When it cannot map a request, it says so.

This design choice is deliberate: an analyst executing a governed workflow needs
**reproducibility**, not creativity. The same request produces the same action, every time,
with no network dependency.

### 39.2 The tool catalog

| Group | Tools |
|---|---|
| **Data** | Ingest, generate demo data, profile quality, clean, split lock |
| **Discovery** | EDA, clustering, domain validation |
| **Modeling** | Train AutoML, Green-AI Pareto AutoML, non-parametric fit |
| **Explanation** | Explain model, audit fairness |
| **Decision** | Forecast, causal, optimize, simulate |
| **Operations** | Check drift, root cause, twin control, register and promote model |
| **Workspace** | List studios, studio overview, pipeline code, list domains, workspace status |
| **Security** | PII audit |

### 39.3 Session persistence

Tool calls can carry a session key. Stateful tools — notably twin control — checkpoint their
state under that key so a multi-step interaction continues rather than restarting. This is
what allows a conversational control session to maintain a trajectory across turns.

### 39.4 Real-time visibility

Responses report which tools executed and what they returned. Every action is inspectable;
the Copilot does not take unauditable actions.

---

## Chapter 40 — Industry Playbooks

Each playbook gives the domain's purpose, its recommended model families, its KPIs (with the
definition the platform computes), and a worked end-to-end scenario.

### 40.1 Finance & Quantitative Analytics

**Compliance:** SOX, Basel-III, PCI-DSS, GDPR. **Default target:** `default_flag`.
**Recommended models:** gradient boosting, random forest, logistic regression, Markowitz
optimizer.

**KPIs.**

| KPI | Definition |
|---|---|
| Sharpe ratio | Mean finite daily return / sample SD, scaled by $\sqrt{252}$, assuming zero risk-free rate |
| Value at Risk (95%) | Historical 5th-percentile loss |
| Expected shortfall (95%) | Mean loss beyond VaR |
| Default rate | Mean of the default indicator |
| Expected loss ratio | Total expected loss / total exposure |
| Expected loss total | $\sum \mathrm{PD}_i \times 0.45 \times \text{loan\_amount}_i$ (45% LGD) |

**Worked scenario — credit default.** Load the loan book; exclude raw applicant
identifiers; lock a stratified split (default is imbalanced). Profile quality, correcting
missing income values and winsorizing at the IQR fence with the *flag* action rather than
removal. Train a gradient-boosted classifier and compare against a logistic baseline — the
bank's supervisory model expects an interpretable reference with measured lift. Explain the
champion with SHAP, and run the fairness audit over the protected attribute. Register at
Staging, attach the fairness evidence, then promote. Monitor with sigma-Z on the default
probability and a baseline-ratio band on the expected-loss total.

**Cautions.** Credit data is class-imbalanced: optimize weighted F1, not accuracy. The 45%
LGD is a fixed convention, not a fitted quantity. Portfolio work needs a PSD covariance
matrix — the platform rejects badly non-PSD input rather than silently repairing it.

### 40.2 Energy, Utilities & Smart Grid

**Compliance:** NERC-CIP, ISO-50001. **Default target:** `load_mw`.
**Recommended models:** forecasting engine, gradient boosting, linear programming.

**KPIs.**

| KPI | Definition |
|---|---|
| Load factor | Mean load / peak load |
| Peak demand | Maximum observed load (MW) |
| Renewable penetration | Renewable generation / total generation |
| Mean net load | Mean of $\text{load} - \text{solar} - \text{wind}$ (MW) |
| Grid carbon intensity | $1000 \times \sum \text{emissions(kg)} / \sum \text{delivered(kWh)}$ in gCO₂e/kWh |

**Worked scenario — load forecasting.** Load time-series data, enforce a chronological split
with a temporal gap. Diagnose seasonality and stationarity (ADF *and* a visual check). Run
the forecasting tournament; verify the winner beats seasonal-naive with MASE below 1, and
confirm precedence with Diebold–Mariano. Calibrate intervals from rolling origins. Use the
forecast in a dispatch optimization.

**Cautions.** Renewable penetration creates the "duck curve": midday net load can fall
steeply then ramp. A model trained on annual data can miss this entirely. Carbon intensity
is region- and hour-specific; use the regional intensity, not a global average.

### 40.3 Healthcare & Clinical Analytics

**Compliance:** HIPAA, GDPR, FDA-21CFR11. **Default target:** `readmitted_30d`.
**Recommended models:** logistic regression, random forest, Cox PH, Kaplan–Meier.

**KPIs:** readmission rate, mean length of stay, high-risk cohort percentage (share of
patient risk scores at or above 0.5).

**Worked scenario — readmission.** Load de-identified encounter data. The PII guard must run
under the **block** policy here, not pseudonymize. Exclude identifiers and any post-discharge
fields (a major leakage risk). Lock a stratified split. Train and compare; keep the logistic
model as the auditable reference even when a boosted model wins. Run survival analysis on
time-to-readmission for the operational cohort. Generate a model card and register with a
**high** risk tier.

**Cautions.** Post-outcome leakage is the dominant failure mode in clinical models: labs
drawn after discharge, or the discharge disposition itself, encode the outcome. Clinical
fairness must be audited across demographic groups with confidence intervals — a point
estimate of DI is not enough at clinical stakes.

### 40.4 Manufacturing & Industry 4.0

**Compliance:** ISO-9001, IATF-16949. **Default target:** `machine_failure`.
**Recommended models:** anomaly detector, gradient boosting, Cox PH, digital twin.

**KPIs:** OEE score, failure rate, mean vibration RMS, yield percentage (good units / total
units across complete batches).

**Worked scenario — predictive maintenance.** Load sensor telemetry. Engineer rolling
statistics and lags. Screen with the ensemble anomaly detector in preview mode, then flag
rather than remove. Train a failure classifier and a survival model for remaining useful
life. Deploy a digital twin with closed-loop control for the controllable parameters, and
monitor with SPC rules on the residual.

**Cautions.** Failures are rare and the class is imbalanced; accuracy is meaningless, use
weighted F1 and recall at a chosen operating point. Vibration data is non-stationary across
machine age — a model trained on new machines may not transfer to end-of-life units.

### 40.5 Retail & E-Commerce

**Compliance:** GDPR, CCPA. **Default target:** `converted`.
**Recommended models:** hybrid recommender, gradient boosting, forecasting engine.

**KPIs:** average order value, conversion rate, gross margin percentage
($100 \times (\text{revenue} - \text{COGS}) / \text{revenue}$), repeat-purchase rate
(share of purchasing customers with more than one order).

**Worked scenario — demand and conversion.** Forecast SKU demand with the tournament, split
chronologically. Model conversion with gradient boosting; measure price elasticity. Feed the
recommender's content features for cold-start users. Uplift the RFM segmentation from
clustering.

**Cautions.** Conversion data is dominated by the majority class; use precision-at-k or a
cost-weighted metric tied to the actual economics. Price elasticity estimated from
observational data is confounded by promotions — use causal methods, not correlation.
Cold-start users need content-based fallback.

### 40.6 Transportation & Supply Chain

**Compliance:** ISO-28000, DOT-Safety. **Default target:** `delayed`.
**Recommended models:** CVRP solver, transportation LP, gradient boosting.

**KPIs:** on-time delivery rate, average transit hours, cost per kilometre (total freight
cost / total distance).

**Worked scenario — ETA and routing.** Predict delay probability from route, carrier and
weather features. Optimize routes with the CVRP solver (a heuristic — validate the solution's
feasibility). Use the transportation LP for allocation across depots. Monitor delay-model
drift in production.

**Cautions.** Routing heuristics do not certify optimality; report the gap or the bound. ETA
models trained on historical traffic degrade when infrastructure or policy changes — monitor
and retrain on a schedule.

### 40.7 Agriculture & Precision AgTech

**Compliance:** GLOBALG.A.P., ISO-14001. **Default target:** `yield_tons_ha`.
**Recommended models:** random forest, gradient boosting, forecasting engine.

**KPIs:** mean yield (t/ha), water-use efficiency
($\sum \text{yield}(\text{kg/ha}) \times 1000 / \sum \text{water}(\text{mm})$),
mean NDVI $= \overline{(\text{NIR} - \text{red})/(\text{NIR} + \text{red})}$.

**Worked scenario — yield forecasting.** Join field, weather and satellite observations.
Engineer NDVI aggregates and growing-degree days. Forecast yield per field with the
tournament; split chronologically by season. Optimize irrigation allocation.

**Cautions.** Seasonality is dominant and the number of seasons is small, so cross-season
validation is essential and often impossible — be explicit when it is not possible.
NDVI saturates at high biomass, so it is not a yield measure on its own.

### 40.8 Climate Science & ESG Analytics

**Compliance:** TCFD, CSRD, GHG-Protocol. **Default target:** `temp_anomaly_c`.
**Recommended models:** forecasting engine, Monte Carlo, gradient boosting.

**KPIs:** mean temperature anomaly, total GHG (tCO₂e), extreme-event rate (share of
anomalies above 1.5 °C), observed and missing temperature row counts (data completeness is
itself a KPI here).

**Worked scenario — anomaly attribution.** Load gridded temperature anomalies. Diagnose
stationarity; anomalies are usually stationary by construction. Forecast with the tournament
and hedge with Monte Carlo scenarios using correlated-climate draws (the Gaussian copula
preserves spatial dependence). Account Scope 1/2/3 emissions with explicit methodology.

**Cautions.** Climate series contain strong autocorrelation, so effective sample sizes are
far smaller than row counts — many statistical tests will overstate significance. Attribution
of events to climate change is a scientific inference, not a model output. Scope 3 boundary
choices dominate totals and must be documented.

### 40.9 Telecommunications & Network Ops

**Compliance:** GDPR, ePrivacy. **Default target:** `churned`.
**Recommended models:** gradient boosting, Cox PH, anomaly detector.

**KPIs:** churn rate, ARPU monthly, drop-call rate (mean of per-record fractions).

**Worked scenario — churn.** Engineer tenure, usage and support-interaction features. Fit a
Cox model for time-to-churn (survival is the natural framing; churn is an event with a
time). Fit a classifier for the discrete decision. Combine: use the survival curve for
prioritization and the classifier for targeting. Screen towers with the anomaly detector.

**Cautions.** Churn is a competing-risks problem: a customer who pauses is not the same as
one who leaves. Tenure features leak if computed from the end of the observation window;
compute them as of the scoring date.

### 40.10 HR & People Analytics

**Compliance:** EEOC, EU-AI-Act, GDPR. **Default target:** `attrition`.
**Recommended models:** logistic regression, random forest, fairness auditor.

**KPIs:** attrition rate, mean engagement score, average tenure.

**Worked scenario — attrition risk.** This is a **high-risk** deployment under the EU AI Act:
employment decisions are in scope. Model attrition, but run the fairness audit across every
protected attribute, report confidence intervals, and prefer the interpretable logistic
reference. Do not surface individual risk scores to managers without a documented, lawful
decision process.

**Cautions.** A model that predicts attrition accurately can still be unlawful if used to
make adverse employment decisions. Fairness in HR is a legal question first. The proxy-variable
problem is severe: postcode, school and role title can encode protected characteristics.

### 40.11 Education & Learning Analytics

**Compliance:** FERPA, GDPR, EU-AI-Act. **Default target:** `at_risk`.
**Recommended models:** logistic regression, gradient boosting, causal inference.

**KPIs:** retention rate, mean attendance, mean assessment score.

**Worked scenario — early warning.** Model dropout risk from engagement and assessment
features. Use causal inference to estimate the effect of a tutoring intervention, with a
randomized or quasi-experimental design. Report effects with sensitivity bounds.

**Cautions.** Feedback loops: an at-risk flag that triggers support can change the outcome,
which invalidates later evaluation of the flag. Frequent retraining on post-intervention data
silently destroys the counterfactual.

### 40.12 Real Estate & PropTech

**Compliance:** Fair-Housing Act, USPTO-AVM. **Default target:** `sale_price`.
**Recommended models:** gradient boosting, random forest, ridge.

**KPIs:** median price per square metre, mean gross rent yield, median valuation.

**Worked scenario — automated valuation.** Engineer location aggregates, property attributes
and time features. Train gradient boosting and compare with a ridge reference. Run fairness
audits on protected classes and geography — automated valuation models are explicitly in
scope for fair-lending and fair-housing review.

**Cautions.** Location features can encode protected characteristics through proxy. Spatial
autocorrelation invalidates random train/test splits; use spatial or temporal blocking.

### 40.13 Sports Analytics & Performance

**Compliance:** GDPR, Athlete-Biometrics. **Default target:** `match_won`.
**Recommended models:** logistic regression, gradient boosting, Monte Carlo.

**KPIs:** win rate, mean ACWR load ratio, mean expected goals.

**Worked scenario — performance and injury.** Model win probability from team and player
features. Estimate expected goals from shot location and type. Monitor athlete workload with
the acute:chronic workload ratio to flag injury risk. Simulate season outcomes with Monte
Carlo.

**Cautions.** The ACWR threshold is contested in sports science; it is a monitoring heuristic,
not a diagnostic. Small team-level sample sizes make overfitting easy.

### 40.14 Cybersecurity & Threat Detection

**Compliance:** NIST-CSF, ISO-27001, SOC2. **Default target:** `is_intrusion`.
**Recommended models:** anomaly detector, gradient boosting, graph analytics.

**KPIs:** intrusion rate, mean bytes ratio.

**Worked scenario — intrusion detection.** Load network flow records. This is an adversarial
domain: the class is extremely imbalanced and attackers adapt. Screen with the ensemble
anomaly detector (unsupervised, no signature needed), then supervise with gradient boosting on
labeled incidents. Use graph analytics to expose lateral movement and fraud rings.

**Cautions.** Accuracy is useless at a $0.1\%$ base rate; report precision at a fixed
false-positive budget, because analyst attention is the scarce resource. Adversarial drift is
guaranteed — models must be retrained continuously, not annually. Never allow an ML alert to
be the sole basis for an automated block.

### 40.15 Government & Public Policy

**Compliance:** FedRAMP, EU-AI-Act, GDPR. **Default target:** `sla_met`.
**Recommended models:** causal inference, fairness auditor, linear programming.

**KPIs:** service SLA compliance, budget utilization, mean response days.

**Worked scenario — policy evaluation.** Estimate a program's causal effect with DiD when a
staggered rollout exists, or IV when an eligibility rule provides an instrument. Always
report sensitivity to unmeasured confounding and covariate balance. Use LP for resource
allocation, and audit equity across served populations.

**Cautions.** Government decisions carry due-process obligations: an unexplainable model can
be legally insufficient. Prefer interpretable models and publish the effect with its
uncertainty. Parallel-trends violations are common in policy settings.

### 40.16 Bioinformatics & Genomics

**Compliance:** HIPAA, GxP, FAIR-Data. **Default target:** `drug_response`.
**Recommended models:** elastic net, random forest, Cox PH, feature selector.

**KPIs:** responder rate, mean log2 fold change.

**Worked scenario — biomarker discovery.** Gene expression is high-dimensional and
wide ($p \gg n$). Use elastic net or the L1 selectors for sparse selection, and treat
selection as part of the model inside cross-validation — selecting genes on the full data and
then cross-validating leaks catastrophically. Replicate findings across cohorts.

**Cautions.** $p \gg n$ is the defining constraint: a model can always separate the groups
in-sample. Any claim requires independent validation and multiple-testing control across
thousands of genes.

### 40.17 Materials Science & Chemistry

**Compliance:** REACH, ISO-17025. **Default target:** `tensile_strength_mpa`.
**Recommended models:** gradient boosting, graph neural networks, hyperparameter optimizer.

**KPIs:** mean tensile strength, specific strength ratio.

**Worked scenario — property prediction.** Represent composition as descriptors and crystal
structure as a graph. Train gradient boosting on descriptors and a GNN on graphs. Bayesian
optimization proposes the next formulation, trading exploration against exploitation.

**Cautions.** Extrapolation beyond the training composition space is a prediction, not a
measurement. Physical constraints (thermodynamics, stoichiometry) should bound any proposed
formulation.

### 40.18 Media, Streaming & AdTech

**Compliance:** GDPR, CCPA, COPPA. **Default target:** `clicked`.
**Recommended models:** hybrid recommender, NLP engine, gradient boosting.

**KPIs:** click-through rate, mean watch minutes, completion rate.

**Worked scenario — engagement.** Model CTR from user, content and context features. Use NLP
for content embeddings and sentiment. Combine with the recommender; measure watch-time
retention rather than clicks alone.

**Cautions.** CTR is a proxy for engagement, not for satisfaction. Optimizing it can promote
clickbait. COPPA restrictions apply to children's content — age-appropriate recommendation is
a compliance constraint, not a tuning parameter.

---

## Chapter 41 — Deployment and Scaling

### 41.1 Interfaces

| Interface | Use |
|---|---|
| Workbench (React SPA) | Interactive analysis |
| REST API | Integration; documented at `/docs` |
| CLI | Scripted and scheduled runs |
| Desktop launcher | Local single-user operation |
| Python SDK | Embedding in an existing platform |

### 41.2 Deployment notes

| Topic | Guidance |
|---|---|
| **State locality** | Workbench sessions and job callables are process-local |
| **Multiple workers** | Require sticky routing or a shared workspace implementation |
| **Job persistence** | Job status and results persist in SQLite; a vanished worker's jobs are failed, not resumed |
| **Background jobs** | Configurable worker count, queue depth, history and worker timeout |
| **Graceful shutdown** | Workers drain accepted work and release their lease |
| **Rate limiting** | In-memory, keyed by client host; only health routes are exempt |
| **Secrets** | Production requires explicit strong secret values |
| **Keys** | Host-local; share only deliberately for migration |

### 41.3 Persistence and recovery

Workspaces, registries and feature stores hold user data. They are not disposable. Keep the
signing and encryption keys, carry configured storage paths forward, and verify that a saved
model loads before retiring old storage. The registry records absolute artifact paths, so
preserve those mount points when moving a deployment.

---

*End of Part VII. This completes the OmniForge reference.*
---

## Appendix to Part VII — Drift Operations Runbook

### A.1 The drift response procedure

| Step | Action | Output |
|---|---|---|
| 1 | Run drift detection on current vs reference | Per-feature PSI/KS status |
| 2 | Triage: how many features are critical? | Severity |
| 3 | If any critical: run root-cause attribution | Root causes vs symptoms |
| 4 | Check the champion's accuracy against actuals | Confirms impact |
| 5 | Decide: retrain, rollback, or accept | Action |
| 6 | If retrain: re-lock the split, re-baseline | New champion candidate |
| 7 | Register the new version; promote through the gate | Governance record |
| 8 | Monitor the new champion | Closing the loop |

**Never retrain on the data that triggered the alarm without also re-baselining.** A model
retrained to match the drifted distribution will appear to have fixed the drift, and will be
indistinguishable from a healthy model until the next shift.

### A.2 Deciding whether drift matters

Not every detected shift is operationally significant.

| Signal | Action |
|---|---|
| Drift detected, accuracy unchanged | Log and monitor; no action |
| Drift detected, accuracy degraded | Investigate; consider retrain |
| Drift on a feature with low importance | Lower priority |
| Drift on a top-importance feature | High priority |
| Concept drift (relationship changed) | **Retrain**; covariate correction will not fix it |

The last row is the trap: correcting for covariate shift assumes the relationship
$P(Y \mid X)$ is stable. When concept drift is present, no amount of input reweighting helps.

### A.3 A worked drift triage

**Alert.** PSI on `session_duration` jumps from 0.04 to 0.31 (critical). Two other features
are at warning.

**Attribution.** `session_duration` has no drifted ancestors → **root cause**. `pages_per_visit`
and `conversion_rate` are drifted **symptoms** — both have `session_duration` as a graph
ancestor.

**Diagnosis.** A client release shortened sessions. The conversion drop is downstream of the
same cause, not a separate problem.

**Correct action.** Fix or roll back the client release. **Do not** retrain on the symptom
features — that would bake in a temporary artifact.

### A.4 Root-cause confidence, read honestly

The confidence score is a **bounded heuristic ranking**, not a probability:

| Input | Range |
|---|---|
| Drift strength $d$ | $\min(\lvert \mathrm{PSI} \rvert, 1)$ |
| Attribution strength $a$ | $\min(\lvert \phi_j \rvert, 1)$ |

A confidence of $0.85$ means "the combination of drift magnitude and attribution magnitude is
strong under this heuristic" — not "85% likely to be the true cause". Use it to **rank**
candidate causes, then investigate the top-ranked one.

### A.5 Retraining without leakage

Retraining after drift is where leakage most often re-enters:

1. **Re-lock the split** on the new data before any cleaning.
2. **Re-fit** all preprocessing on the new training partition.
3. **Re-baseline** — the old baselines are stale.
4. **Re-run** the fairness audit; drift can create or remove disparities.
5. **Promote through the gate**, not by overwriting.

Skipping step 1 is the single most common source of an inflated retrain score.

---

## Appendix to Part VII — Supervisory Control Runbook

### A.6 Reading an alarm

| Signal | Meaning | First action |
|---|---|---|
| $\lvert z \rvert$ breached, inputs unremarkable | Unexplained residual — possible sensor fault or model breakdown | Check instrumentation before retraining |
| $\lvert z \rvert$ breached, a feature is $\ge 2\sigma$ from reference | Explained by an input shift | Investigate that input's process |
| Baseline ratio outside band, both models degraded | Regime change | Retrain both |
| Baseline ratio outside band, champion only | Champion-specific failure | Rollback to baseline |

The unexplained residual is the decisive output. If inputs explain the deviation, the problem
is in the process. If they do not, the problem is in the measurement or the model.

### A.7 Warning fraction — the early-warning design

The warning fraction (default 0.75) triggers a WARNING at 75% of the critical limit. This is
deliberate: a WARNING that fires only when the critical condition is nearly met gives no
reaction time. The fraction creates a buffer between "first concern" and "alarm".

### A.8 Simulated fault streams for operator training

The supervisory room accepts a simulated fault stream that injects controlled excursions. This
lets a team exercise the alarm rules, validate that the correct status fires, and rehearse the
response — before a real fault occurs. Treat it as a drill tool, and validate that the
attribution correctly identifies the injected fault.

### A.9 SPC interpretation for a Gaussian process

| $\lvert z \rvert$ | Two-sided probability | Expected frequency |
|---|---|---|
| $> 1.96$ | 5% | 1 in 20 |
| $> 2.58$ | 1% | 1 in 100 |
| $> 3.0$ | 0.27% | 1 in 370 |
| $> 4.0$ | 0.006% | 1 in 15,787 |

A single $\lvert z \rvert = 3$ point is expected once every 370 observations. **A run** of
such points is not. Runs, trends and cycles are the real SPC signals — a single outlier is
often noise.

---

## Appendix to Part VII — Reporting and Governance Practice

### A.10 Choosing report sections for the audience

| Audience | Recommended sections |
|---|---|
| **Executive** | 1 (summary), 9 (leaderboard), 14 (recommendations) |
| **Technical reviewer** | 2, 3, 4, 5, 6, 7, 8, 9, 10 |
| **Governance / risk** | 2, 3, 10, 12 |
| **Regulator** | All 14 — the full dossier |
| **Data team** | 4, 5, 8, 9, 11 |

A one-page executive brief and a full technical dossier should come from the same analysis.
Selecting sections is how the same work serves both.

### A.11 The formula catalog as an audit artifact

Every formula record carries its expression, variables, computational rule, explanation and
scope. This is what allows a reviewer to check the **method**, not just the result. A report
that shows a number without its formula is not auditable.

### A.12 The Copilot as an operating interface

Because the Copilot maps natural language to a fixed catalog of deterministic tools, it is
safe to expose to non-analysts: it cannot invent an analysis, and every action is auditable.
This makes it a legitimate operational interface for governed workflows — the same request
always produces the same tool call.

---

## Appendix to Part VII — Deployment and Reliability

### A.13 Backup and migration checklist

| Step | Why |
|---|---|
| Inventory all storage paths | Registry stores absolute artifact paths |
| Back up workspaces and registries | User data, not disposable |
| Back up signing and encryption keys | Host-local; without them artifacts are unreadable |
| Carry configured paths forward | A moved deployment must resolve the same locations |
| Verify a saved model loads **before** retiring old storage | Never discard until proven readable |
| Test the PII guard and audit verification on the new host | Confirms the trust controls migrated |

### A.14 The state-locality constraint

Workbench sessions and job callables live in a single process. This has concrete operational
consequences:

| Consequence | Mitigation |
|---|---|
| A session is lost if its process restarts | Sticky routing to one worker |
| Two workers do not share sessions | Sticky routing, or a shared workspace implementation |
| A crashed worker's jobs are failed, not resumed | Rely on job persistence for status; re-submit work |
| SQLite-backed job status needs shared access | Reliable locking, or one worker per DB |

Plan for this before scaling out. Adding workers without addressing state locality produces a
system that appears to scale and silently loses sessions.

### A.15 Choosing an interface

| Need | Interface |
|---|---|
| Interactive exploration | Workbench |
| Scheduled batch | CLI or SDK |
| Embedded in another application | REST API or SDK |
| Single-user local | Desktop launcher |
| Non-analyst governed access | Copilot |

### A.16 A reliability checklist

| # | Check |
|---|---|
| 1 | Secrets set explicitly, high-entropy, non-placeholder |
| 2 | Signing and encryption keys persisted |
| 3 | Job database on shared, reliably locking storage if multi-worker |
| 4 | Worker timeout set above the longest expected job |
| 5 | Graceful-stop timeout covers the drain window |
| 6 | Health routes reachable; rate limiter does not block monitoring |
| 7 | Audit chain verification runs and passes |
| 8 | Backups restore to a readable state |
| 9 | Model promotion gate tested end-to-end |
| 10 | Rollback tested before it is needed |

---

## Appendix to Part VII — An End-to-End Governance Scenario

### A.17 A regulated credit model, start to finish

**Day 1 — Ingest.** Load two years of loan performance. Intake grade C: income missing on
8% of rows, 40 duplicate applications, two columns flagged as possible leakage
(`chargeoff_date`, `days_to_default`).

**Day 1 — Scope.** Declare target `default_flag`. Exclude the two leakage columns and the
applicant identifier. Engage a stratified Split Lock at 20%.

**Day 2 — Clean.** Standardize missing tokens. Impute income by median with a missingness
indicator (the indicator is retained because missingness correlates with default). IQR fence
on the flagged outliers with the **flag** action — do not delete marginal borrowers. Commit;
the forensic log records 40 duplicate rows removed.

**Day 2 — Diagnostics.** VIF shows debt-to-income at 11.4. Drop the redundant component.
Cohen's $d$ for the strongest single predictor is 0.62 — a usable signal.

**Day 3 — Features.** Engineer debt-to-income, credit utilization, and a cyclic month
feature. The 4-method consensus retains 11 of 19 candidates.

**Day 3 — Model.** Fit baselines, a logistic reference, gradient boosting, and a GAM. The
gradient-boosted model lifts weighted F1 by 0.031 over the logistic baseline, with a paired
bootstrap lower bound of $+0.019$ — **credibly better**. But the regulator requires an
interpretable reference, so the GAM is carried as the explainable challenger.

**Day 4 — Responsible AI.** Permutation importance and SHAP both rank credit utilization
first. The fairness audit across the protected attribute yields DI = 0.91, with a CI of
$[0.86, 0.96]$ — passes, and the interval excludes the 0.80 threshold. Calibration: ECE 0.021
after temperature scaling. A model card is generated.

**Day 5 — Register.** Register at risk tier **high** with owner, intended use, approved
domains. Attach the fairness evidence bound to the artifact and its holdout. Promote to
**Staging**.

**Day 6 — Supervisory dry run.** Score last quarter's actuals in the control room with
sigma-Z tolerance 3.0. Two alarms, both explained by a documented policy change. The champion
holds.

**Day 7 — Promote.** Promote to **Production**. The fairness gate re-checks and passes.

**Ongoing — Monitor.** Weekly drift detection. At week 9, PSI on debt-to-income reaches 0.27.
Root-cause attribution identifies it as a root cause with no drifted ancestors. Accuracy has
not yet degraded. Decision: investigate the macroeconomic driver, prepare a retrain, monitor
weekly. No retrain yet — the accuracy impact is not demonstrated.

**Week 13.** Accuracy degrades below the supervisory threshold. Retrain with a re-locked
split, re-baseline, re-audit fairness, register as version 2, promote through the gate, and
roll back version 1 in the same window. The full evidence chain is in the report.

---

*End of Part VII and of the OmniForge reference.*

---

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