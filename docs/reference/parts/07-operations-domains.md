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
