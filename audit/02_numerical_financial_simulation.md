# OmniForge Numerical / Financial / Simulation Formula Audit

**Scope files read in full:** `core/tail_risk.py`, `core/numeric_metrics.py`, `reporting/formulas.py`, `optimization/portfolio.py`, `optimization/solvers.py`, `simulation/closed_loop.py`, `simulation/engines.py`, `core/carbon.py`, `core/constants.py`, `mlops/root_cause.py`, `eda/insights.py`, `eda/diagnostics.py`, `evaluation/metrics.py`, `evaluation/backtesting.py`, `evaluation/fairness.py`, `evaluation/robustness.py`, `evaluation/interpretability.py`, `domains/finance.py`, `reporting/live_charts.py`, `reporting/generator.py`.
**Tests read:** `test_consolidated_phase1.py`, `test_phase2_advanced_engines.py`, `test_phase3_econometrics_conformal_and_governance.py`, `test_phase5_green_ai_explainability_pii.py`, `e2e/test_studio08_portfolio_scope.py`, `e2e/test_studio09_study_scope.py`, `e2e/test_model_attribution_waterfall.py`.

**Environment:** numeric stack installed for verification (numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, scikit-learn). Verification scripts: `audit/verify_part1.py`, `audit/verify_mpc.py`, `audit/verify_part2.py` (all executed; outputs reproduced below).

> **Headline:** The audited formulas are **substantively correct**. The two highest-risk items on the brief - (a) the MPC analytic gradient claimed fixed by remediation **D2**, and (b) the discrete Expected-Shortfall tail-mass average - are both **verified exact** against finite differences / hand computation. Findings are dominated by **CHOICE** (documented, defensible convention variants) and **MINOR** (edge/robustness), with **no BUG-level mathematical error** in the formulas themselves. The one **flagged** item is **currency of the hard-coded grid carbon factors**.

## (A) Findings table

| # | file:line | Implemented | Authoritative reference | Verdict | Severity |
|---|---|---|---|---|---|
| 1 | `core/tail_risk.py:27` | `np.quantile(..., method="inverted_cdf")` for lower (alpha) and upper (1-alpha) cutoffs | VaR_alpha = inverse empirical CDF; upper tail at 1-alpha (Basel/BCBS ES; McNeil-Frey-Embrechts) | **OK** - verified identical to inverted_cdf for alpha=0.05/0.10/0.15/0.20 | - |
| 2 | `core/tail_risk.py:20-25` | ES = (1/mass)*[sum x_(i<whole) + frac*x_(whole)], mass=alpha*n | Rockafellar-Uryasev ES_alpha=(1/(1-alpha))*integral_alpha^1 VaR_u du; discrete = weighted mean of exactly the alpha tail mass | **OK** - exact incl. fractional boundary (demo B1) | - |
| 3 | `core/tail_risk.py:28` | returns lower cutoff + lower-tail mean, AND upper cutoff + upper-tail mean of same array | - | **OK/CHOICE** - sign-neutral: callers pass losses (-r) for positive-down | - |
| 4 | `reporting/formulas.py:427-428` | `VaR_alpha=Quantile_alpha(L)`; `ES_alpha=(1/(1-alpha))*integral_alpha^1 Quantile_u(L) du` | Rockafellar-Uryasev (2000) / Acerbi-Tasche | **OK** - documented formula matches the discrete tail-mass path | - |
| 5 | `evaluation/metrics.py:602-603` | `_,_,var_95,cvar_95 = empirical_tail_risk(-r)` | Signed loss L=-r, positive-down; ES = upper tail of losses | **OK** - var_95>0 encodes a loss; CVaR>=VaR verified (B2) | - |
| 6 | `domains/finance.py:62` | same `empirical_tail_risk(-rets)` for VaR95/ES95 KPIs | Same as #5 | **OK** (consistent) | - |
| 7 | `simulation/engines.py:126,145-146` | `q05,cvar_95,_,_=empirical_tail_risk(outcomes)`; `var_95=q05` | Scenario-outcome VaR = **lower-tail outcome value** (positive-up) | **CHOICE/MINOR** - outcome base (positive-up), *opposite* sign base to #5; not interchangeable | **MINOR** |
| 8 | `reporting/generator.py:393-394` | "Lower 5% cutoff ... mean of the lowest 5% probability mass" | Describes #7 | **OK** - wording matches outcome convention | - |
| 9 | *(absent)* | No parametric/Gaussian VaR, no Cornish-Fisher, no Student-t ES anywhere in `src` | Cornish-Fisher (1938) | **OK** - brief item N/A (grep: `cornish`,`parametric_var`,`student_t` VaR = 0 hits) | - |
| 10 | `evaluation/metrics.py:561-572` | Sharpe=(mean(r-MAR)/std(r,ddof=1))*sqrt(p_yr); `domains/finance.py:61` scale-normalises then *sqrt(252) | Sharpe_R=(Rbar-Rf)/sigma*sqrt(A) (Lo 2002); sqrt(A) assumes IID | **OK/CHOICE** - sqrt(252) documented in kpi_definitions; scale-invariance verified (B3) | - |
| 11 | `evaluation/metrics.py:566-568` | TDD=sqrt((1/N)*sum min(0,r-MAR)^2) | Sortino & Price (1994); Rollinger & Hoffman (2013) TDD divides by full N, not #losers | **OK/CHOICE** - /N convention, documented in docstring (B4) | - |
| 12 | `eda/diagnostics.py:859` | downside_std=sqrt((1/N)*sum min(0,x-mean)^2) | Markowitz (1959) semi-deviation | **OK** - /N, consistent with #11 | - |
| 13 | `evaluation/metrics.py:580-585` | log-equity wealth, drawdowns=expm1(logW-cummax(logW)), max_dd=min, ruin floor -1 | MDD=(V-running max)/running max; **compounded** equity | **OK** - verified compounding (B5) | - |
| 14 | `evaluation/metrics.py:587-592` | `cagr=W_T^(p_yr/T)-1` (geometric, log-space) | Exact CAGR | **OK** | - |
| 15 | `evaluation/metrics.py:594-600` | `calmar=cagr/abs(max_dd)` | Young (1991) Calmar | **OK/CHOICE** (some refs use ann.return/MaxDD) | - |
| 16 | `evaluation/metrics.py:661-664` | `Var(SR)=[1-g3*SR+((g4-1)/4)*SR^2]/(T-1)` | Mertens (2002)/Opdyke (2007) exact asymptotic SR variance (Pearson g4) | **OK** - reproduced to 1e-6 (B6) | - |
| 17 | `evaluation/metrics.py:679-682` | `sr_zero=sigma_trials[(1-EM)q1+EM*q2]`, q1=Phi^-1(1-1/K), q2=Phi^-1(1-1/(Ke)) | Bailey & Lopez de Prado (2014) Eq. 8 expected-max-null SR | **OK** - EM=0.5772156649015329 exact (B6) | - |
| 18 | `optimization/solvers.py:375-381` | minimize -(w'mu - 0.5*lambda*w'Sigma*w); grad=-(mu-lambda*Sigma*w) | Markowitz utility U=w'mu-(lambda/2)w'Sigma w | **OK** - analytic gradient matches FD to 3.6e-11 (B9) | - |
| 19 | `optimization/solvers.py:386` | eq constraint sum(w)-1=0, jac=ones; box bounds [min_w,max_w] | Budget + box constraints | **OK** | - |
| 20 | `optimization/solvers.py:402-408` | post-solve budget/bound residual <=1e-9 else raise | Feasibility verification | **OK** (belt-and-braces) | - |
| 21 | `optimization/solvers.py:411` | `sharpe=(port_ret-rf)/port_vol` (per-interval, NOT annualised) | Sharpe on estimation horizon | **OK/CHOICE** - portfolio.py:68 "never annualizes the issued statistics" | - |
| 22 | `optimization/portfolio.py:104-107,125` | price simple returns `v[1:]/v[:-1]-1`; expected return = arithmetic mean | Arithmetic-mean expected return (not CAGR) | **OK** (documented `arithmetic_mean_of_consecutive_simple_returns`) | - |
| 23 | `optimization/solvers.py:345` | `np.cov(ret_mat, rowvar=False, ddof=1)` | Sample covariance, ddof=1 | **OK** - matches e2e oracle (test_studio08_portfolio_scope.py:47) | - |
| 24 | `optimization/solvers.py:360-373` | symmetrise -> optional identity shrink -> eigh -> clip negative eigs to 0 | PSD projection for strict convexity | **OK** | - |
| 25 | *(absent)* | No Black-Litterman, no risk-parity, no tracking-error/information-ratio/beta/alpha-CAPM in `src` | - | **OK** - brief item N/A (grep = 0 hits) | - |
| 26 | `evaluation/metrics.py:269` | `gini_coefficient = 2*AUC-1` | Gini = 2*AUC-1 (binary-classifier ranking Gini) | **OK** - ranking-power Gini, distinct from #27 inequality Gini | - |
| 27 | `reporting/live_charts.py:2842-2857` | shift to non-negative -> sort asc -> Lorenz cumsum -> `gini=1-2*trapezoid`; top20=100*sum(s[n80:])/sum(s) | Gini=1-2A (area under Lorenz) = sum_i sum_j |x_i-x_j|/(2n^2 mu) | **OK/MINOR** - trapezoid form (no (n+1)/n correction) == MAD form, **verified equal** (B7); non-negativity shift (Lorenz undefined for negatives) changes value (0.356 vs 1.164) and IS disclosed | **MINOR** |
| 28 | `evaluation/fairness.py:308-321` | benefit b=yhat-y+1 in {0,1,2}; GEI(2)=mean((b/mu)^2-1)/2; Theil=(1/n_tot) sum (b/mu)ln(b/mu) with b>0 masked; within/between split | Speicher et al. (KDD 2018) GEI alpha=2 & Theil alpha=1 with (yhat-y+1) benefit | **OK** - GEI(2)=within+between identity verified exactly (B8) | - |
| 29 | *(absent)* | No Palma ratio, no Atkinson index, no HHI/Herfindahl in `src` | - | **OK** - brief item N/A (grep = 0 hits) | - |
| 30 | `reporting/live_charts.py:1760-1771,1809-1815,1893-1907` | Pareto: sort desc, share=100*v/sum(top14), cumulative, vital_few=count until cum>=80 | 80/20 cumulative-share (vital few) | **OK/MINOR** - share normalised over displayed top-14 only; subtitle wording is accurate ("of displayed") | **MINOR** |
| 31 | `mlops/root_cause.py:557,569-576` | total_attribution=sum|delta|; attributed=sum delta; unexplained=prediction_shift - sum delta | Conservation of an additive attribution bridge | see section (C) - **MINOR/CHOICE** (single-feature deltas not additive; identity closes via remainder) | **MINOR** |
| 32 | `evaluation/interpretability.py:117,127` | delta=pred - pred(x with feat->median); unattributed=prediction-anchor+sum delta | Single-feature-replacement waterfall | **OK** - emits explicit `unattributed_change` so identity closes by construction | - |
| 33 | `evaluation/interpretability.py:191-194` | MC-permutation Shapley: average marginal diffs over random permutations, /=n_samples | Shapley = mean over permutations of marginals (unbiased MC estimator) | **OK** - permutation average reproduces exact Shapley in expectation | - |
| 34 | `evaluation/robustness.py:379-389` | KNN-Shapley closed form s[-1]=match/n, reverse-cumsum delta=((m[i]-m[i+1])/k)*(min(k,i+1)/(i+1)) | Jia et al. (ICLR 2019) exact KNN-Shapley | **OK** - verified **identical to brute-force Shapley** N=7,k=3 (B10) | - |
| 35 | `core/carbon.py:110-132` | cpu=TDP(0.15+0.85u); ram=0.3725/GiB; total=(cpu+ram+gpu)*PUE; kWh=P*W*(s/3600)/1000; g=kWh*grid; kg=g/1000 | E=integral P dt; CO2e=E*EF (GHG Protocol Scope-2 location-based) | **OK** - every step hand-verified (B15); PUE on IT load; GPU only via reader | - |
| 36 | `core/carbon.py:152` | `green_score=100*exp(-g/50)` (g in **grams**) | Heuristic (no standard) | **CHOICE/MINOR** - e-folding constant in grams; 1 kWh DEU run (380 g) -> score ~0.05; scale undocumented | **MINOR** |
| 37 | `core/constants.py:74-93` | hard-coded `CARBON_INTENSITY_BY_COUNTRY` (DEU 380, USA 379, IND 713, ...) gCO2e/kWh | Ember / IEA / EIA annual grid intensity | **CHOICE -> FLAGGED** - arithmetic correct but **stale-prone, no year/vintage, no live grid signal** (see D) | **MINOR->MEDIUM (data currency)** |
| 38 | `simulation/closed_loop.py:210-216` | `grad_X=(X-r)(Q+Q^T)`, `grad_U=U(R+R^T)` | gradient of quadratic tracking + effort | **OK** - **exact**, matches FD to 6e-9 (B10-MPC) | - |
| 39 | `simulation/closed_loop.py:228` | `residuals[0]=X[0]-(A*x0+B*u0)` | initial-step dynamics x1=Ax0+Bu0 | **OK** - verified residual[0] uses x0, not X[-1] (B11) | - |
| 40 | `simulation/closed_loop.py:460-476` | analytic dynamics Jacobian (-B, I, -A blocks) | d(dynamics)/d(u,x) | **OK** - matches FD to 1.6e-9 (B11) | - |
| 41 | `simulation/closed_loop.py:282-286` | `grad_slack=penalty*(1+2s)` for penalty(sum s + sum s^2) | d[lambda(sum s+sum s^2)]/ds = lambda(1+2s) | **OK** - exact right-derivative; FD differs only at s=0 L1 kink (B12) | - |
| 42 | `simulation/closed_loop.py:541,556` | `references[t:t+H]` (last carried forward); apply `U[0]` each step | Receding-horizon: apply first move only | **OK** - `optimal_control==U[0]` verified (B13) | - |
| 43 | `simulation/closed_loop.py:389-421` | Stage-1 hard bounds; Stage-2 softened state bounds via slack>=0 with L1+L2 penalty; original-bound violation report | Scokaert & Rawlings (1999); Kerrigan & Maciejowski (2000) soft MPC | **OK** - matches D2 register claim | - |
| 44 | `simulation/engines.py:362-374` | Kalman predict/update + **Joseph** stabilised covariance | Bucy-Joseph (1968) numerically stable KF update | **OK** | - |
| 45 | `evaluation/metrics.py:547-560` | empty-input returns 0.0 for every metric | - | **MINOR** - 0.0 Sharpe/VaR for "no data" indistinguishable from a real 0; NaN/None sentinel safer | **MINOR** |
| 46 | `evaluation/backtesting.py:121-125` | pos=sig[:-1] (strict lag), turnover=abs(delta[0,pos]), ret=pos*asset_ret - turnover*bps | Zero-look-ahead signal backtest with proportional costs | **OK** - signal lag verified | - |
| 47 | `core/numeric_metrics.py:8-20` | sMAPE=mean(abs(a-p)/(abs(a)+abs(p)))*200, exact-zero via where=nonzero | sMAPE=100/n sum abs(a-p)/((abs(a)+abs(p))/2) | **OK** - algebraically identical; double-zero -> 0 contribution | - |

## (B) Numeric demonstrations (executed)

### B1 - VaR direction + discrete ES tail mass (`core/tail_risk.py`)
Returns `r=[0.01,0.02,-0.03,0.005,-0.20,-0.05,0.04,-0.01,0.03,-0.005]`; losses `L=-r` (positive-down).
```
a=0.05 lower VaR == 0.05 quantile(inverted_cdf) : -0.04   OK
a=0.05 upper VaR == 0.95 quantile(inverted_cdf) :  0.20   OK
a=0.05 upper ES  (mass=0.5, whole=0, frac=0.5)  :  0.20   OK  (0.5-weight on worst loss)
a=0.15 upper ES  (mass=1.5 = 1*worst + 0.5*2nd) :  0.15   OK
a=0.20 upper ES  (mass=2.0 = mean of 2 worst)   :  0.125  OK
```
The **(1-alpha) upper tail is the loss tail**, ES >= VaR holds, and the fractional-boundary weighted average is exact.

### B2 - Signed-loss convention (`evaluation/metrics.py:603`)
`var_95=0.20` (>0 => a loss), `cvar_95>=var_95` (coherent). Positive-down, matching #5/#6.

### B3 - Sharpe scale-invariance + sqrt(252) (`domains/finance.py:60-61`)
`scaled=r/max|r|`; scaled-Sharpe == raw-Sharpe to 1e-9 (the pre-scaling is a no-op for Sharpe - defensible).

### B4 - Sortino denominator (`evaluation/metrics.py:566-568`)
8 returns, 3 losers: TDD(/N)=0.021794, TDD(/n_losers)=0.035590; ratio = sqrt(N/n_losers)=1.6330.
**Code divides by N** (Rollinger-Hoffman / Sortino-Price TDD), producing the more conservative (smaller-magnitude) Sortino. Documented in the docstring.

### B5 - Max drawdown is compounded (`evaluation/metrics.py:580-585`)
`r=[0.10,-0.20,0.05,0.30,-0.10]`: equity `[1.10,0.88,0.924,1.2012,1.08108]`, drawdowns `[0,-0.20,-0.16,0,-0.10]`, **max_dd=-0.2000**.
A cumulative-**sum** (non-compounding) variant would give **-0.1818** => the code is genuinely compounding. CAGR `W_T^(252/T)-1` geometric (verified).

### B6 - PSR / DSR moments (`evaluation/metrics.py:661-684`)
`SR=0.394265, skew=-0.2710, kurt(Pearson)=2.0836 -> SE=0.323186, PSR=Phi(SR/SE)=0.8887546` (reproduced exactly).
`DSR(K=10): sr_zero=sigma[(1-EM)q1+EM*q2]=0.474759, DSR=Phi((SR-sr0)/SE)=0.401655` - matches Bailey-Lopez de Prado (2014) Eq. 8.

### B7 - Gini: Lorenz trapezoid equals mean-absolute-difference (`live_charts.py:2856-2857`)
`x=[1,2,3,4,100]`: Gini_Lorenz(**1-2*trapezoid**)=**0.72727273**; Gini_MAD(`sum_i sum_j |x_i-x_j|/(2n^2 mu)`)=**0.72727273** => equal.
So the code (Lorenz/trapezoid, **no (n+1)/n correction**, ascending sort) is mathematically the same quantity as the MAD form.
Non-negativity shift demo: `x=[-5,1,2,3,10]` -> shifted-Gini **0.3556** vs raw-MAD-Gini **1.1636** => the shift is a real modelling choice (Lorenz is undefined for negatives); it is disclosed via the subtitle "shifted by ... for non-negativity".

### B8 - Theil + GEI(2) decomposition (`fairness.py:308-331`)
Benefit `b=[2,0,2,0,2]`, mu=1.2: **Theil_T=0.51082562** (zeros masked before log, denominator = n_tot).
GEI(2): total **0.33333333** = within **0.32407407** + between **0.00925926** => **decomposition identity holds exactly** (conservation check).

### B9 - Markowitz gradient (`solvers.py:375-381`)
`max|analytic - FD| = 3.6e-11`. Objective `-(w'mu - 0.5*lambda*w'Sigma*w)` and gradient `-(mu - lambda*Sigma*w)` are mutually consistent; minimizing => **maximising** utility (correct sign).

### B10 - KNN-Shapley equals brute force (`robustness.py:359-401`)
N=7 train, 3 val, k=3, exhaustive 5040-permutation Shapley: code values == brute-force Shapley at **every** training point (tol 1e-9) - the closed form is the exact Jia et al. (2019) valuation, and it is the **mean over valuation points**, matching the paper.

### B10-MPC - MPC analytic gradient is exact (D2 VERIFIED) (`closed_loop.py:210-216`)
```
analytic[:6]=[ 0.34558419  0.82161814  0.33043708 -1.30315723  6.56723981  2.43713808]
FD      [:6]=[ 0.34558419  0.82161814  0.33043708 -1.30315723  6.56723981  2.43713808]  maxabsdiff=5.96e-09
```
Also verified: `grad_X==(X-r)(Q+Q^T)` exact; `objective==tracking+effort` exact; dynamics **Jacobian** matches FD to 1.6e-9;
**initial-step** residual `X[0]-(A*x0+B*u0)` uses x0 (not X[-1]); slack gradient `penalty(1+2s)` correct away from the L1 kink.
A full `solve()` returns `feasibility=hard_feasible`, `success=True`, `optimal_control==U[0]`, no bound violations, trajectory shape (H+1, n_x) incl. x0.
=> **AGENTS.md section 5 / AGENT_REFERENCE.md sections 11 & 20 register "D2 resolved" is TRUE in code.**

### B12 - Slack gradient L1 kink (expected non-differentiability)
At slack strictly >0 the FD and analytic agree (remaining gap is FD truncation noise); at **s=0** FD straddles the non-differentiable L1 term. `penalty*(1+2s)` is the correct right/sub-gradient - not a bug.

### B13 - MPC solve + receding horizon (`closed_loop.py:541-597`)
`feasibility=hard_feasible, success=True, u0=[0.5237596], cost=2.797071, violations=[]`; `optimal_control == full_control_sequence[0]`; `state_trajectory.shape=(5,2)` includes x0.

### B15 - Carbon arithmetic (`core/carbon.py:110-132`)
TDP=65 W, util=50%, 8 GiB, PUE=1.25, 1 h, DEU 380 g/kWh: cpu=**37.375 W**, ram=**2.980 W**, total=**50.444 W**, energy=**0.050444 kWh**, emissions=**19.1686 g** (**0.0191686 kg**), green_score=**68.16**. All five arithmetic identities reproduced exactly. PUE correctly multiplies the IT load; kg = g/1000 correct.

## (C) Calculation-ORDER / conservation correctness

1. **ES averaging order is correct** - `tail_mean` divides the weighted tail sum by `mass` AFTER summing (`core/tail_risk.py:25`), i.e. `sum/mass`, NOT `sum(x/mass)` termwise-mismatched. The `whole` terms are already /mass elementwise and the boundary term is scaled by `frac/mass` - consistent. (Verified B1.)
2. **Drawdown order is correct** - peak is the RUNNING cummax of the same log-equity, and drawdown = `expm1(logW - logPeak)` is computed element-wise AFTER the peak, then `min` (not mean) is taken. No `sqrt(mean(d^2))` vs `mean(sqrt(d^2))` ambiguity arises here.
3. **TDD / semi-deviation order is correct** - `sqrt(mean(min(0,. )**2))` (square INSIDE the mean, one sqrt outside). Not `sqrt`-per-element-then-mean.
4. **Covariance ddof** - sample covariance uses **ddof=1** (`solvers.py:345`); downside/semi-deviation and TDD use **population /N** (no ddof). These are deliberately different denominators (variance *estimator* vs LPM2 *risk measure*) - documented, not a slip.
5. **Annualisation order** - `sqrt(periods)` multiplies the **per-period ratio** (mean/std), never the numerator alone.
6. **Attribution conservation (the one real caveat).** `root_cause.py` builds `attributions` from SINGLE-feature replacement deltas and reports `unexplained_prediction_shift = prediction_shift - sum(delta)` (:569-571) and `attributed = sum(delta)` (:575), with `total_attribution=sum|delta|` (:557). These are internally consistent *as reported* (the "unexplained" line absorbs the gap by definition), but single-feature deltas of an interacting model do **NOT** sum to the joint prediction shift (the classic non-additivity / Shapley gap). The `interpretability.local_feature_replacements` path (:127) DOES close the identity because it explicitly emits `unattributed_change`. So conservation holds **by construction of the remainder term**, not because the deltas are additive. Verdict: **CHOICE/MINOR** - correct as a documented bridge, but a reader could misread `attributed_prediction_shift` as a complete decomposition. The permutation-Shapley path (#33) is the additive-by-construction alternative.
7. **KNN-Shapley ordering** - the code computes `s` in TRAIN-RANK order then permutes back via `shapley[order] += s/n_va` (`robustness.py:389`); verified against brute force, so the reverse-cumsum direction (nearest last) is correct.

## (D) Currency / up-to-date assessment

- **Grid carbon intensity factors (`core/constants.py:74-93`) are hard-coded point-in-time numbers with no vintage.** The arithmetic is right; **currency is the risk.** The values are plausible ~2022-2023 annual averages (DEU~380, GBR~233, FRA~56, IND~713, NOR~28 are all in the right band for Ember/IEA/EIA annual averages of that window), but several grids decarbonise materially year-on-year (GBR, DEU, NLD, ESP especially). There is **no year label**, no option to inject a live/regional grid signal, and no Scope-3 value-chain factor. For a "Green AI" footprint presented as governance evidence, an unstamped vintage is a real defect.
  - Authoritative references (network access was **blocked** in this environment - Ember redirected cross-origin and the fetch was refused, so I could **not** re-verify exact current numbers online; the currency flag rests on the *absence of a vintage*, which is verifiable from the code alone): Ember yearly electricity data <https://ember-energy.org/data/yearly-electricity-data/>; IEA CO2 from electricity & heat <https://www.iea.org/data-and-statistics/data-product/co2-emissions-from-electricity-and-heat-generation>; US EIA CO2 per kWh <https://www.eia.gov/tools/faqs/faq.php?id=74&t=11>; GHG Protocol Scope 2 Guidance <https://ghgprotocol.org/scope-2-guidance>.
  - **Recommendation (NOT applied - read-only):** stamp each factor with a `vintage_year` + `source`, surface the vintage in `CarbonReport.metadata`, and keep the existing caller override `grid_intensity_g_per_kwh` (`carbon.py:37,47-51`) as the live-signal path.
- **PUE default 1.25 (`carbon.py:38`)** - reasonable for a managed cloud workload (Uptime Institute global average is ~1.55-1.58 for large DCs, lower for hyperscale); optimistic-but-defensible and overridable. **CHOICE.** Reference: <https://uptimeinstitute.com/resources/research-and-reports/global-data-center-survey-results-2024>.
- **DRAM 0.3725 W/GiB (`carbon.py:113-114,162`)** - matches the commonly cited active-DRAM rule of thumb (~0.37-0.4 W/GiB). **OK/CHOICE.**
- **Method currency (risk/finance):** inverse-empirical-CDF VaR + exact tail-mass ES, /N Sortino TDD, compounded MDD, Mertens SR variance, Bailey-Lopez de Prado DSR, Ledoit-Wolf (2004) shrinkage - **all current, literature-standard**, correctly attributed in docstrings. No deprecated formulas found.
- **MPC method currency:** SLSQP with analytic jacobian + soft state slack (Scokaert-Rawlings / Kerrigan-Maciejowski) and Joseph-form Kalman update - current and correctly implemented.
- **N/A items:** no Black-Litterman, Palma, Atkinson, HHI, Cornish-Fisher, Student-t ES, tracking-error, or information-ratio exist in the codebase - those brief items are **absent**, not wrong.

## (E) Tests that do NOT actually verify the formula they claim

1. **`tests/unit/test_phase2_advanced_engines.py` (whole file)** - despite being routed here as a numeric/financial test, it exercises **AutoML backends, deep/vision/NLP suites, and graph link prediction only.** It contains **no** assertion on Sharpe, Sortino, VaR, CVaR, drawdown, Gini, Shapley, or any closed-form financial formula. It is a smoke/availability test for heavy-model plumbing, **not** a formula test.
2. **`tests/e2e/test_studio08_portfolio_scope.py:45-48,83-85`** - verifies `details["volatility"]` against `np.cov(oracle, ddof=1)` / `LedoitWolf().covariance_` and `weights.sum()==1`. It does **NOT** assert the **optimal weights** equal an independently-solved mean-variance solution, nor the objective value. So it pins the **covariance estimator and budget**, but not the **optimiser argmin**. (The optimiser's correctness is only covered by my gradient check in B9.)
3. **`tests/unit/test_phase5_green_ai_explainability_pii.py`** - the "carbon parts" are actually **Pareto-dominance / budget-rejection** tests (:49-87). There is **no test of the emission-factor arithmetic** (`energy x grid`, PUE, kg conversion) or of `green_score`. The carbon math in B15 is therefore **untested** by the suite.
4. **`tests/e2e/test_model_attribution_waterfall.py`** - asserts `unattributed_change==0` (single feature, :73) and `-4.0` (interacting, :81). This correctly tests the **remainder term**, but it does **not** test any conservation property of `mlops/root_cause.py`'s `attributed_prediction_shift` (see C.6) - the root-cause bridge is untested for additivity.
5. **`tests/unit/test_consolidated_phase1.py` / `tests/e2e/test_studio09_study_scope.py`** - data-layer/governance/scope tests (uploads, SQL, fairness gate, workspace restore). They touch none of the audited formulas; listed to confirm the routing is mis-scoped rather than coverage missing elsewhere.
6. **`tests/unit/test_phase3_econometrics_conformal_and_governance.py:360-373`** - asserts the Ledoit-Wolf portfolio path runs, `shrinkage_intensity in (0,1]`, and `sum(w)~=1`, but **not** the optimised weights/objective. The `shrinkage_intensity` bound is a genuine (if weak) formula check.

**Net coverage:** the formulas with the strongest tests are the **conformal quantile / coverage** tests (`test_phase5`:93-119, which do verify the finite-sample order-statistic property) and the **portfolio covariance/estimator** tests. The **MPC gradient (D2)**, the **ES tail-mass math**, **Gini/Theil/GEI**, **carbon arithmetic**, **PSR/DSR**, and the **Markowitz argmin** have **no direct unit test** - they are only indirectly exercised. My `audit/verify_*.py` scripts provide the missing verification and all pass.

## Summary of severities

- **BUG:** none found in the audited formulas.
- **MEDIUM (data currency, not math):** #37 - hard-coded, un-stamped grid carbon factors.
- **CHOICE (documented, defensible):** #3, #7, #10, #11, #12, #15, #21, #22, #27 (shift), #30, #36, and the attribution-bridge remainder (#31 / C.6).
- **MINOR:** #7 sign-base label clash between `engines.MonteCarlo.var_95` (outcome, positive-up) and `metrics.financial_metrics.var_95` (loss, positive-down); #27 Lorenz non-negativity shift changes the value; #30 Pareto normalised over displayed top-14; #36 green-score gram scale undocumented; #45 empty-input 0.0 sentinels.
- **Verified-exact highlights:** MPC analytic gradient + dynamics Jacobian + initial-step + slack gradient (**D2 TRUE**); discrete ES tail-mass; Gini Lorenz == MAD; GEI(2) within+between identity; KNN-Shapley == brute force; Markowitz gradient; PSR/DSR moments; carbon arithmetic.

