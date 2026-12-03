# Verified Capability Facts (shared writer reference)

Authoritative facts for the OmniForge reference book. Writers MUST use these; do not invent
capability. Verified against source at v4.0.0.

## 18 built-in domain plugins (`src/omniforge/domains/__init__.py`)

| slug | Display name | Scope | Compliance frameworks | Default target |
|---|---|---|---|---|
| `finance` | Finance & Quantitative Analytics | Credit scoring, AML/fraud detection, algorithmic risk, Value-at-Risk, and portfolio optimization. | SOX, Basel-III, PCI-DSS, GDPR | `default_flag` |
| `energy` | Energy, Utilities & Smart Grid | Grid load forecasting, renewable generation modeling, battery dispatch optimization, and outage risk. | NERC-CIP, ISO-50001 | `load_mw` |
| `healthcare` | Healthcare & Clinical Analytics | Patient readmission prediction, ICU triage risk, clinical survival analysis, and treatment effects. | HIPAA, GDPR, FDA-21CFR11 | `readmitted_30d` |
| `manufacturing` | Manufacturing & Industry 4.0 | Predictive maintenance, Remaining Useful Life (RUL), OEE tracking, and defect anomaly detection. | ISO-9001, IATF-16949 | `machine_failure` |
| `retail` | Retail & E-Commerce | Demand forecasting, RFM customer lifetime value, personalized recommendations, and price elasticity. | GDPR, CCPA | `converted` |
| `transportation` | Transportation & Supply Chain | ETA prediction, Vehicle Routing (CVRP), freight cost optimization, and on-time delivery tracking. | ISO-28000, DOT-Safety | `delayed` |
| `agriculture` | Agriculture & Precision AgTech | Crop yield forecasting, NDVI satellite vigor monitoring, soil moisture modeling, and irrigation scheduling. | GLOBALG.A.P., ISO-14001 | `yield_tons_ha` |
| `climate` | Climate Science & ESG Analytics | Temperature anomaly modeling, Scope 1/2/3 GHG accounting, air quality forecasting, and climate risk. | TCFD, CSRD, GHG-Protocol | `temp_anomaly_c` |
| `telecom` | Telecommunications & Network Ops | Subscriber churn prediction, survival tenure modeling, ARPU analytics, and 5G tower anomaly detection. | GDPR, ePrivacy | `churned` |
| `hr` | HR & People Analytics | Employee attrition risk, workforce capacity planning, and mandatory EEOC/EU-AI-Act fairness auditing. | EEOC, EU-AI-Act, GDPR | `attrition` |
| `education` | Education & Learning Analytics | Student early-warning dropout risk, adaptive mastery forecasting, and tutoring causal impact. | FERPA, GDPR, EU-AI-Act | `at_risk` |
| `real_estate` | Real Estate & PropTech | Automated Valuation Models (AVM), cap-rate forecasting, rent yield optimization, and fair-housing audits. | Fair-Housing-Act, USPTO-AVM | `sale_price` |
| `sports` | Sports Analytics & Performance | Win probability modeling, Expected Goals (xG), athlete workload ACWR injury risk, and scouting. | GDPR, Athlete-Biometrics | `match_won` |
| `cybersecurity` | Cybersecurity & Threat Detection | Network intrusion detection, UEBA anomaly scoring, phishing NLP detection, and lateral-movement graphs. | NIST-CSF, ISO-27001, SOC2 | `is_intrusion` |
| `government` | Government & Public Policy | Causal policy impact evaluation, municipal service allocation, tax compliance, and equity auditing. | FedRAMP, EU-AI-Act, GDPR | `sla_met` |
| `bioinformatics` | Bioinformatics & Genomics | High-dimensional gene expression modeling, biomarker selection, molecular response, and survival curves. | HIPAA, GxP, FAIR-Data | `drug_response` |
| `materials` | Materials Science & Chemistry | Alloy tensile strength & bandgap regression, crystal-graph modeling, and Bayesian formulation discovery. | REACH, ISO-17025 | `tensile_strength_mpa` |
| `media` | Media, Streaming & AdTech | Click-through rate (CTR) modeling, content recommendations, watch-time retention, and sentiment NLP. | GDPR, CCPA, COPPA | `clicked` |

## Studio map (15 studios, s00–s14)

| ID | Studio | Core capability |
|---|---|---|
| s00 | Ingestion & Intake | Multi-source load, intake health audit, targets/exclusions, split lock |
| s01 | Cleaning | 11-stage leakage-safe cleaning, forensic deletion audit, undo/revert |
| s02 | Clustering & Mining | 7 clustering algorithms, 3+ anomaly detectors, Apriori, subgroups, manifolds |
| s03 | Diagnostics & Baselines | Parametric tests, VIF, tail risk, ranked baseline equations |
| s04 | EDA & Hypothesis | Automated EDA, 17+ hypothesis tests, effect sizes, multiple-testing correction |
| s05 | Feature Engineering | Yeo-Johnson, interactions, polynomials, cyclical time, 8 selectors + consensus |
| s06 | AutoML & Deep | 4 native engines + 5 adapters, 5 non-parametric models, 8 deep architectures, scoring, formula export |
| s07 | Responsible AI | Permutation/SHAP/LIME/PDP/counterfactuals, fairness, calibration, model cards |
| s08 | Forecasting & Decision | Forecast tournament, causal inference, optimization, simulation |
| s09 | Specialized AI | NLP, vision, graph, recsys, survival, closed-loop twin MPC |
| s10 | DAG Pipeline | Visual pipeline builder, content-addressed signed cache |
| s11 | MLOps | Model registry, staged promotion, fairness gate, drift detection, root-cause |
| s12 | Reporting | 14-section report, 10+ export formats |
| s13 | Copilot | 24 deterministic offline tools, keyword routing |
| s14 | Supervisory Control | Live champion-vs-baseline tolerance monitoring, signed attribution |

## Naming guidance (IMPORTANT)

The book is a **product reference**, NOT a development changelog. Never write "Phase 1–6",
"C3/C4/C5/C7/C8" as user-facing feature names. Those are internal delivery codenames.
Describe the *capability* instead:
- C5 root-cause → "Causal Drift Root-Cause Attribution"
- C7 MPC → "Closed-Loop Digital Twin Control"
- C4 tools → "Air-Gapped Deterministic Copilot Actions"
- C8 PII → "Zero-Trust PII Guard"
- C3 Pareto → "Green-AI Budget-Constrained AutoML"

## Verified math (all from source)

- Quality weights: completeness .25, uniqueness .15, validity .20, consistency .15, accuracy .15, timeliness .10
- Modified Z (intake): 0.6745·(x−median)/MAD, flag |M|>3.5
- Cleaning fences: IQR q1−t·IQR, z ±tσ, MAD ±t·1.4826·MAD; t default 1.5
- PSI: Σ(q−p)ln(q/p), quantile bins of reference, 1e-6 floor, renormalized
- Drift status: CRITICAL psi≥0.25; WARNING psi≥0.10 OR KS p<ks_alpha
- Silhouette s(i)=(b−a)/max(a,b); DB=(1/k)Σmax((σi+σj)/d(ci,cj)); CH=tr(Bk)/(k−1) ÷ tr(Wk)/(n−k)
- VIF=1/(1−R²); Cohen d pooled-SD; BH step-up; Holm step-down; Bonferroni m·p
- GAM additive β0+Σfj(xj); NW kernel ΣK_h y/ΣK_h, K=exp(−||u||²/2h²); RBF-KR α=(K+λI)⁻¹y; kNN distance-weighted; isotonic PAVA
- AIPW doubly-robust; IPW Hájek; PSM Abadie–Imbens with SATE floor; DML Robinson; IV-2SLS Stock–Yogo 16.38
- Cinelli–Hazlett RV_q=½(√(f_q⁴+4f_q²)−f_q²)
- Markowitz min −(wᵀμ−γ/2 wᵀΣw) s.t. 1ᵀw=1, box; Ledoit–Wolf; PSD projection
- MPC: min Σ||x−r||²_Q+||u||²_R s.t. dynamics equality, input box, soft state bounds with slack (penalty 1e4)
- Tolerance: %err=|y−ŷ|/|y| gated |y|>0; z=(y−ŷ)/σ_train; baseline ratio y/ŷ_base; HEALTHY<2σ, WARN 2–3σ, CRIT≥3σ
- Fairness DI=min_g r_g/max_g r_g; auditor enforces DI<0.80 only (no 1.25 upper bound)
- 14 report sections; 24 copilot tools; 33 file extensions; 11 DB schemes; 8 cloud schemes
