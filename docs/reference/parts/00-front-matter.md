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
