# Phase 2 causal, temporal, and learning SDK contracts

This page tracks implemented SDK slices of the [Phase 2 plan](ADVANCED_FEATURES_IMPLEMENTATION_PLAN.md#phase-2--causal-temporal-and-learning-engines). These slices do not add Workbench routes, background jobs, or deployment configuration. The causal-discovery and manifold backends are optional pip SDK extras, not Windows installer packs. The real-backend release-wheel gate is Linux x86-64 with Python 3.12. The SDK coverage and local verification status are recorded below.

| Slice | SDK scope | Independent checks |
| --- | --- | --- |
| A1 | Stable PC, BIC GES, linear NOTEARS and DAGMA | Exhaustive four-variable equivalence classes; independent Gaussian BIC; finite-difference constraints; signed SEM and acyclicity tests |
| A2 | Honest generalized random forest with optional pointwise inference | Per-tree disjoint rows; a separate local moment solver on held-out rows; known conditional effects |
| A3 | Cross-fitted R- and DR-learners for binary treatment CATE | Disjoint-fold fit/predict sentinels, independently reconstructed nuisance estimates and final regressions, held-out heterogeneity and overlap rejection |
| A4 | Outcome-only Synthetic Control and block-adoption Synthetic DiD | Enumerated simplex-face optima, weighted two-way fixed effects, known effects and in-space/in-time placebo refits |
| A11 | Mean/SSE PELT and Gaussian Bayesian online changepoint detection | Exhaustive rational-scored legal partitions; full boundary-history enumeration with integrated segment likelihoods |
| A5 | Linear-model natural direct and indirect effects with a treatment–mediator interaction; E-values for adjusted risk ratios | Structural interventions; independently weighted counterfactual standardization with finite-difference covariance; numerical inversion of the confounding bound |
| A16 | Train-only UMAP, PaCMAP, SIR and SAVE projections | Real-backend held-out geometry; Cholesky whitening, conditional moments and linear/symmetric response fixtures |
| A17 | Constant-mean GARCH(1,1); Johansen rank tests and VECM; upper-tail GPD-POT | Independent variance recursion and constrained likelihood; time-aligned canonical-root oracle and explicit reduced-rank forecasting; GPD likelihood score and threshold-stability fixtures |
| A18 | ASHA, Hyperband and BOHB over frozen fidelity and validation splits | Paper bracket oracle, asynchronous credits, synchronous sorting, budget-conditioned KDE, and expired receipt rejection |
| B7/B9 | Partial-fit regression/classification and replayable pool labeling | Direct test-then-train comparator, independent query scores, stale/duplicate label rejection and holdout exclusion |

## A1 and A2: discovery and honest generalized random forests

Install `omniforge[causal-discovery]` for PC, GES and the EconML GRF backend. NOTEARS and DAGMA require no optional backend.

```python
from omniforge.causal import discover_causal_graph, fit_honest_causal_forest

cpdag = discover_causal_graph(x_train, method="pc", alpha=0.01)
dag_candidate = discover_causal_graph(x_train, method="dagma", edge_threshold=0.2)
forest = fit_honest_causal_forest(x_train, a_train, y_train, design="randomized", inference=True)
pointwise = forest.predict_interval(x_test)
```

- Stable PC uses Fisher-Z for complete continuous Gaussian measurements, under causal sufficiency and faithfulness. GES uses linear Gaussian BIC; it searches equivalence classes, not unconstrained edge hill-climbing. Both report compelled directed and reversible undirected edges separately. Results must admit a consistent acyclic extension and agree with its completed equivalence class; conflicting or incomplete endpoints are rejected.
- Linear NOTEARS uses the trace-exponential constraint and an augmented Lagrangian. Linear DAGMA uses a log-determinant penalty with its nonsingular M-matrix domain checked along the continuation path. Both use a common feature scale and verify acyclicity again after edge thresholding. Neither method proves causal directions without identification assumptions, which include valid linear structural equations and the interpretation of the common-scale error model.
- GRF takes a binary treatment contrast. Randomized mode assumes constant-probability assignment; external-nuisance mode needs independently fitted predictions of propensity and marginal outcome. A tree uses separate rows for split structure and effect estimation; leaf treatment-variation checks may use both halves, but estimation outcomes do not determine splits. Audits return positional indices, not raw observations. Pointwise little-bag intervals are optional and not simultaneous bands. Treat overlap checks as diagnostics rather than proof of causal identification.
- References: [Chickering, GES](https://jmlr.org/papers/v3/chickering02b.html); [Zheng et al., NOTEARS](https://arxiv.org/abs/1803.01422); [Bello et al., DAGMA](https://arxiv.org/abs/2209.08037); [Athey et al., GRF](https://arxiv.org/abs/1610.01271).

## A3: cross-fitted heterogeneous effects

```python
from omniforge.causal import fit_orthogonal_learner

r = fit_orthogonal_learner(x_train, a_train, y_train, method="r")
dr = fit_orthogonal_learner(x_train, a_train, y_train, method="dr")
effects_on_test = dr.predict(x_test)
```

- Every stratified fold fits fresh nuisance models on its complement, and results expose the fold assignments and out-of-fold nuisance predictions. The R-learner fits a weighted CATE regression equivalent to residualized squared loss. The DR-learner fits CATE regression on augmented inverse-propensity scores based on separately estimated arm outcomes. A row outside the declared overlap range fails the fit; there is no implicit clipping or trimming.
- An optional sklearn-compatible estimator is cloned before fitting; the R-stage final regressor must support `sample_weight`. Any learned preprocessing belongs inside the estimator pipeline. Labelled training inputs must align by unique, ordered row index; prediction checks the fitted feature column schema.
- Identification requires IID study observations, consistency and no interference, conditional unconfoundedness on pretreatment covariates, and overlap with sufficient nuisance accuracy. Out-of-fold nuisance predictions are not out-of-sample predictions of the final CATE stage. Keep test data separate for validation. The SDK returns point estimates, not CATE confidence intervals.
- References: [Nie & Wager, R-learner](https://doi.org/10.1093/biomet/asaa076); [Kennedy, doubly robust CATE estimation](https://doi.org/10.1214/23-EJS2157).

## A4: synthetic panel designs

```python
from omniforge.causal import synthetic_control, synthetic_did, synthetic_panel_placebos

# Rows are units, columns are chronological periods, indices are zero-based.
sc = synthetic_control(panel, treated_unit=0, treatment_start=8)
sdid = synthetic_did(panel, treated_units=(0, 2), treatment_start=8)
checks = synthetic_panel_placebos(panel, method="sc", treated_units=(0,), treatment_start=8, placebo_start=4)
```

- Outcome-only SC balances the full pretreatment path with one nonnegative simplex of donor weights. It uses neither an intercept nor any post-treatment values to choose weights. It does not learn covariate or predictor weights.
- SDID models a single common adoption period on balanced panels. It fits intercept-adjusted unit weights on pretreatment outcomes and intercept-adjusted time weights on untreated donor outcomes. It subtracts the weighted pretreatment gap from the average post-treatment gap. Donor/time regularization scales are in outcome units and are squared in the objectives. Defaults follow the pre-period donor first-difference noise scale, with the unit multiplier `(treated_count × post_period_count)**0.25` and the time multiplier `1e-6`.
- Returned paths and pre/post RMSPEs are diagnostics, not evidence of identification by themselves. The donor cohort must not receive treatment or spillovers, and the design requires no anticipation, a credible stable counterfactual relationship and comparability over time. Correlated donors can make pre-period weights nonunique. These methods do not cover staggered adoption or impute missing cells.
- In-space placebo refits exclude the actual treated cohort and identify pseudo-treated units explicitly. In-time placebos fit strictly before actual treatment and allow inspection of false gaps. This comparison is descriptive, not an automatic randomization p-value. The supplied cohorts need not be exchangeable.
- External spot check: on the 39 × 31 California Proposition 99 panel (upstream [CSV](https://github.com/synth-inference/synthdid/blob/master/data/california_prop99.csv), Git blob `4ff21c81016d1feaa117d3b863eb8c44cd9b2c07`), the SDK returned SDID `−15.6054` packs per capita, compared with the [published reference implementation](https://synth-inference.github.io/synthdid/articles/synthdid.html) at `−15.6038`. The optimizers differ; this is a numerical comparison, not bit-for-bit parity.
- References: [Abadie, Using Synthetic Controls](https://doi.org/10.1257/jel.20191450); [Arkhangelsky et al., Synthetic Difference-in-Differences](https://doi.org/10.1257/aer.20190159).

## A11: offline segmentation and online detection

```python
from omniforge.mlops import BayesianOnlineChangepoint, pelt_mean

series = [0, 1, 0, 11, 12, 11]
offline = pelt_mean(series, penalty=6.0, min_segment_size=2)
online = BayesianOnlineChangepoint(hazard=0.05)
for value in series:
    state = online.update(value)
recent_probability = state.recent_boundary_probability(1)
```

- PELT minimizes within-segment residual sum of squares plus `penalty × number_of_changepoints`. The penalty is in squared outcome units; it is not a significance threshold. Input is finite, ordered, regularly sampled, and univariate. Segment bounds are half-open positional indices; the first observation in each new segment is a changepoint. The minimum length applies to every segment. Candidate retirement is delayed until the replacement segment can satisfy the length bound. Work is capped at 20,000 observations and may still be quadratic; `evaluated_segments` counts eligible candidates scored.
- BOCPD assumes independent Gaussian segments, a Normal–Inverse-Gamma prior for each new segment, and a geometric prior on durations. Each update exposes the run-length posterior and log one-step predictive density. With the after-observation convention, state 0 denotes a boundary immediately after the newest observation, and its posterior equals the constant hazard. Short-run mass (including nonzero ages) or the MAP run length, not state 0 alone, can be used as a shift diagnostic. Such a signal does not, by itself, control a false-alarm rate. The filter uses the full support (quadratic work over a stream), limited to 4,096 updates. It does not silently reset or truncate; start a new filter explicitly. Snapshots are immutable, and invalid updates leave existing state unchanged.
- References: [Killick, Fearnhead & Eckley, PELT](https://arxiv.org/abs/1101.1438); [Adams & MacKay, BOCPD](https://arxiv.org/abs/0710.3742).

## A5: mediation and confounding sensitivity

```python
from omniforge.causal import e_value, linear_mediation

# a, m, y, c are aligned training/study rows; c is pretreatment.
mediation = linear_mediation(a, m, y, covariates=c)
sensitivity = e_value(3.9, confidence_interval=(1.8, 8.6))
```

- Mediation fits conditional means for the continuous mediator and outcome using OLS. The treatment is coded 0/1, and the outcome model includes treatment × mediator. The pure natural direct effect is `E[Y(1,M(0))−Y(0,M(0))]`, and the total natural indirect effect is `E[Y(1,M(1))−Y(1,M(0))]`. The estimate averages over the study covariates; the IID sandwich intervals include uncertainty from both regressions and the empirical covariate distribution. Clustered and nonlinear mediation are not supported by this estimator.
- Causal interpretation requires consistency, positivity, correct mean models, no unmeasured confounding for the exposure–outcome, exposure–mediator and mediator–outcome relationships given the appropriate adjustment, and no exposure-induced mediator–outcome confounder. The marginal mediator overlap flag cannot establish conditional positivity. Treat lack of overlap as an extrapolation warning. Labelled inputs must share one unique ordered row index.
- E-values report the minimum equal-strength associations of an unmeasured confounder with treatment and outcome, conditional on measured adjustment, needed to explain away a risk-ratio estimate or move its interval to 1. The interval result is 1 if the interval includes 1; otherwise it uses the endpoint nearest 1. No odds- or hazard-ratio conversion is implicit. The result is not proof of causality and does not address other sources of bias.
- References: [VanderWeele, natural-effect identification and linear mediation](https://pmc.ncbi.nlm.nih.gov/articles/PMC3771529/); [VanderWeele & Ding, E-value](https://pubmed.ncbi.nlm.nih.gov/28693043/).

## A16: train-only manifolds and supervised inverse regression

```python
from omniforge.features import fit_inverse_regression

# Only training rows and training outcomes are used to fit either projection.
projection = fit_inverse_regression(x_train, y_train, method="save", n_slices=8, n_components=1)
z_test = projection.transform(x_test)
```

- SIR uses conditional means; SAVE also uses covariance changes, so it can recover directions hidden from SIR by a symmetric response. SIR relies on the inverse conditional linearity assumption; SAVE also relies on a constant conditional variance assumption. The fitted projection is not a sufficiency test or an automatic dimension selector.
- Training fits centering, whitening, response cut points and directions. Tied response values remain in the same slice. The result exposes realized slice counts, upper bounds and the kernel spectrum; SAVE rejects realized slices with fewer than three rows. Requested directions need a full-rank feature design and a separated fitted kernel eigenspace. A DataFrame transform requires the fitted column names and order, not training row IDs. Positional transforms require the fitted feature count. Held-out response values are neither accepted nor needed.
- Reference: [Ma & Zhu, review of sufficient dimension reduction](https://people.stat.sc.edu/yanyuanma/papers/mz2.pdf).

Install `omniforge[manifold]` for UMAP and PaCMAP. `fit_manifold(x_train, method="umap")` or `method="pacmap"` keeps the training embedding and transforms new rows without inserting them into the fit. Transform geometry can depend on the batch supplied to the backend. PaCMAP transforms relative to the saved training anchors. Neither method is a calibrated physical distance scale. The source fit does not require or accept test targets. References: [McInnes et al., UMAP](https://arxiv.org/abs/1802.03426) and [Wang et al., PaCMAP](https://jmlr.org/papers/v22/20-1061.html).

## A17: volatility, cointegration and upper-tail risk

```python
from omniforge.forecasting import fit_garch11, fit_gpd_pot, fit_vecm, gpd_threshold_sensitivity, johansen_rank

volatility = fit_garch11(train_returns).predict(10)
rank_test = johansen_rank(train_levels, deterministic_order=-1, lagged_differences=1)
# Select a reduced rank and deterministic specification using training data and subject knowledge.
vecm = fit_vecm(train_levels, rank=1, lagged_differences=1, deterministic="n")
forecast = vecm.predict(10)
tail = fit_gpd_pot(train_losses, threshold=chosen_threshold)
return_level = tail.return_level(100)
threshold_checks = gpd_threshold_sensitivity(train_losses, thresholds=prespecified_grid)
```

- **GARCH:** Constant mean, covariance-stationary GARCH(1,1), Gaussian quasi-likelihood, unconditional variance initialization, and analytic conditional variance forecasts. Require ordered, regularly spaced returns (not price levels). The fit reports an active persistence constraint and Ljung–Box diagnostics on standardized residuals and their squares. These diagnostics use reference p-values, not a test of forecast calibration. This method does not give volatility parameter intervals or extrapolate a fat-tailed return distribution.
- **Johansen:** Trace and maximum-root rank tests align each difference with the previous level and the declared lagged differences. Canonical roots come from residualized response and level spaces; the asymptotic critical values use the existing optional statsmodels tables. The detrending case (`-1`, `0`, `1`) is distinct from the deterministic placement in a VECM. The tables cover at most 12 series. Rank tests require a plausible nonseasonal I(1) design, not merely correlated levels.
- **VECM:** Specify the rank, lag order and deterministic terms separately; allow constants/trends inside or outside the relation. Require `1 <= rank < number_of_series`. The fit uses the existing optional statsmodels backend and reports residual serial-correlation diagnostics. Forecasts start at the training endpoint; prediction intervals are marginal, conditional on fitted parameters and Gaussian innovations. Rank zero or full rank calls for a different model, not a forced reduced-rank fit.
- **GPD-POT:** Fits a generalized Pareto distribution to strict exceedances over a prespecified threshold. The empirical exceedance rate links conditional tail fits to unconditional survival probabilities. Return periods are in observations, not calendar years. Inputs should be independent or already declustered with a consistent exposure scale. Diagnostic CDF distances are descriptive because the parameters are fitted; threshold-grid diagnostics expose shape, scale and mean excess, without choosing the threshold. Fits at shape `<= -0.5` are not supported; return levels are point estimates, not uncertainty bounds.
- References: [Bollerslev, Generalized Autoregressive Conditional Heteroskedasticity](https://doi.org/10.1016/0304-4076(86)90063-1); [Lütkepohl, New Introduction to Multiple Time Series Analysis](https://doi.org/10.1007/978-3-540-27752-1); [Coles, An Introduction to Statistical Modeling of Extreme Values](https://doi.org/10.1007/978-1-4471-3675-0).

## A18: multi-fidelity scheduling

```python
from omniforge.automl import Choice, Fidelity, FloatRange, MultiFidelityScheduler

# split_sha256 identifies the same frozen validation split for every job.
scheduler = MultiFidelityScheduler(
    {"lr": FloatRange(1e-5, 1e-1, log=True), "batch_size": Choice((32, 64, 128))},
    fidelity=Fidelity("epochs", 3, 81, split_sha256), strategy="bohb", timeout=600,
)
job = scheduler.ask()
# The worker fits to job.resource with job.parameters and reports that budget.
```

A study uses one minimization criterion, one comparable cumulative resource and one frozen validation split. Workers own data, checkpoints and actual process termination. The coordinator validates each report against its lease, rejects stale or partial scores, and does not select a winner from lower fidelities. `ask()` can return `None` while leased work is outstanding; use `done` to distinguish this from completion. ASHA promotes asynchronously from the currently ranked successful evaluations subject to a finite cohort and quota. Hyperband and BOHB synchronize within a bracket rung. BOHB uses good/bad mixed-type density estimates at the highest budget with sufficient observations, with randomized exploration. This SDK does not enforce comparability of worker-reported training work or persist distributed jobs. References: [Li et al., ASHA](https://arxiv.org/abs/1810.05934), [Li et al., Hyperband](https://jmlr.org/papers/v18/16-558.html), [Falkner et al., BOHB](https://proceedings.mlr.press/v80/falkner18a.html).

## B7 and B9: incremental estimation and active labeling

`IncrementalEstimator` implements seeded SGD regression and classification with fixed feature width and ordered batch commits. The first batch initializes the model without a score. Later batches are predicted in full before any update; reports aggregate squared or classification log loss, and accuracy for classification. Explicit row IDs prevent duplicate updates and exclude reserved held-out IDs. Rejected batches do not change model state or metrics.

`ActiveLabelingSession` freezes a pool, an exclusion list and a query budget. An initial seed covers all classes. Entropy, top-two margin and seeded random policies select from never-labelled, non-held-out IDs. Ties use lexical ID order. Submit exactly the pending batch; rejected or duplicate labels do not advance the model or budget. Same inputs and submissions are replayable in the same backend environment. Metrics on queried rows are selection-biased and do not replace a separate holdout. These are single-coordinator in-memory SDKs, not a production labeling service.

## Reproduce the slice checks

Install the hash-pinned runtime, build, and developer locks before running the gates. Use an installed wheel and a disposable Redis service for the full Python regression; set `OMNIFORGE_TEST_REDIS_URL` to enable live Redis tests.

```bash
ruff check src tests audit/verify_phase2_numerical_cases.py
mypy src/omniforge
python -m pytest -q tests/unit/test_{causal_discovery,causal_mediation,changepoints,cointegration,fidelity_scheduling,honest_causal_forest,incremental_labeling,inverse_regression,manifold_projection,orthogonal_learners,synthetic_panel,tail_risk,volatility}.py
python -m pytest -q tests --tb=short
python -I audit/verify_phase2_numerical_cases.py
# Optionally pass --prop99 /path/to/pinned/california_prop99.csv
```

To exercise all four optional backends in the Linux Python 3.12 verification environment, install `audit/phase2-backends.lock` with `--require-hashes` alongside the base locks. Regenerate it with the command in the generated header. Run `python -I audit/verify_phase2_optional_backends.py` after installing the wheel to reproduce the seeded recovery and accuracy benchmarks.

### Current numerical and backend checks

- Discovery: verified consistent extensions against all 185 labeled four-variable Markov equivalence classes, reconstructed the GES score with independent least-squares residuals, and checked both smooth acyclicity gradients by central differences. Empty output from a stalled solver on a known dependent graph is rejected; DAGMA retries a feasible descent step when its barrier line search stalls. On 12 independently sampled, column-permuted collider-and-chain SEMs per algorithm, all four methods matched the prespecified edge set. A separate reversible-chain fixture reports undirected edges in both CPDAG methods.
- GRF: independently reconstructed the 52-tree adaptive-weight local moment fit from estimation rows only, to absolute tolerance `2e-8`. On 18 independent randomized linear-effect fixtures, held-out CATE MAE averaged `0.066666` (worst fixture `0.0901`). These fixtures and the pointwise interval smoke test are not a calibration study for arbitrary designs.
- Manifold: the real CPU backends preserved held-out neighborhood geometry on seeded nonlinear fixtures, reproduced the training coordinates with the same seed, and preserved PaCMAP's backend seed and training anchors across transforms. The numerical backend workflow checks real imports before running these tests, so absent dependencies cannot turn the optional lane green via skips.
- The locked extras resolved as binaries on Linux x86-64 Python 3.12 and 3.13 and on Windows x86-64 Python 3.12. Actual real-backend tests were run on Linux Python 3.12 only; resolution is not a platform certification.

### Earlier local verification evidence

- The installed Python 3.12.12 wheel passed all **110 focused tests**. It includes the eight SDK modules byte-for-byte; the wheel resource and PEP 561 typing smoke checks passed. Ruff and mypy passed. The release wheel hash for this run was `78bde37125c226d1444860ff8bdb84d74e33f86633c9ab072f1e5b0bb98a0887`.
- The post-fix full Python suite ran against that installed wheel and live Redis 8.2.0: **1,846 passed, 3 skipped** (two require optional PyTorch, one requires a staged Windows installer payload). A prior run caught an unstructured-error regression in the R/DR SDK. The fix passed the affected audit and estimator tests (24 total), then the full suite. The Python suite completed with 180 warnings; this is not a hosted CI result.
- Eleven isolated mutation spot checks failed their intended acceptance tests, including premature PELT pruning, incorrect BOCPD hazard handling, Johansen lag misalignment, omitted R-loss weights, and omitted DR augmentation. This is a deliberately selected panel, not a mutation score for the project.
- The standalone audit also matched 500 exact rational, non-pruned PELT objectives, verified the BOCPD posterior through all 4,096 supported observations, and observed coverage of 229/240, 221/240, and 230/240 for the direct, indirect, and total mediation intervals on one seeded IID design. These simulations do not validate coverage on arbitrary data.

The suites here verify the SDK boundary. Workbench deployment, broad platform benchmarking and independent hosted certification are separate.
