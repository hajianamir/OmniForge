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
