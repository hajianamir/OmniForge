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
