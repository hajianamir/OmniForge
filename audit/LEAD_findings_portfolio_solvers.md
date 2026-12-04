# Lead Audit Findings — Portfolio Optimization & OR Solvers (optimization/portfolio.py, optimization/solvers.py)

Auditor: lead. Both files read in full. Verified against Markowitz (1952), Ledoit & Wolf (2004), Clarke & Wright (1964), Hungarian/Kuhn, HiGHS, scipy.optimize.

## portfolio.py — optimize_portfolio_history (51-156)
- Price mode: simple returns = values[1:]/values[:-1] - 1. **OK** — exact one-period simple return. Requires jointly-observed positive prices on consecutive rows (observed[:-1] & observed[1:]) and a regular cadence when a clock is supplied. **OK** — prevents mismatched-interval returns.
- Returns mode: percent -> /100 to fraction. Requires finite and >= -1.0 (return can't lose more than 100%). **OK**.
- means = arithmetic mean of simple returns. **OK** (explicitly documented: "never annualizes the issued statistics" — so downstream Sharpe is per-period; consistent, non-misleading).
- Covariance computed downstream in solvers (sample ddof=1 or Ledoit-Wolf). **OK**.
- Provenance recorded (n_intervals, n_invalid, n_irregular, cadence). **OK** — good auditability.
- Ordering: parse/validate -> temporal axis -> returns -> filter valid+regular -> mean -> optimize. **OK** (filtering happens before mean/cov; no invalid interval contaminates estimates).

## solvers.py — LP/MILP (153-248)
- maximize handled by negating c (obj_c = -c if maximize) and reporting objective_value = objective @ x on the ORIGINAL c. **OK** — sign convention correct (a common bug: reporting the negated objective). Verified obj_val returned uses original objective vector (line 180: _check_linear_solution(x, c_vec, ...)).
- Feasibility verification post-solve (96-134): checks inequality violation, equality residual, bound violation, integrality residual against HiGHS tolerances (1e-7 LP, 1e-6 MILP); raises if any exceeds tolerance. **OK / GOOD** — does not trust solver "success" blindly; re-verifies in the original problem (the comment correctly notes HiGHS uses distinct tolerances).
- Semi-continuous/semi-integer (integrality 2/3) allowed to be zero outside their box (117-118); integer residual measured on codes 1/3. **OK** — correct handling of the HiGHS integrality codes {0,1,2,3}.
- MILP constraints via LinearConstraint(A_ub, -inf, b_ub) and (A_eq, b_eq, b_eq). **OK**.

## Knapsack (250-282)
- 0-1 via MILP: max values·x s.t. weights·x <= capacity, 0<=x<=1, x integer. **OK** — exact 0/1 knapsack. utilization_pct computed. **OK**.

## Assignment (284-301)
- linear_sum_assignment(-mat) when maximize, else (mat). **OK** — correct Hungarian (Kuhn-Munkres) sign handling.

## Portfolio mean-variance — optimize_portfolio (303-444)
- Objective: maximize (w·mu - 0.5*risk_aversion*w'Σw). Implemented as minimize -(w·mu - 0.5*γ*w'Σw); gradient = -(mu - γ Σw). **OK — correct analytic gradient of the negated objective** (d/dw[-(w·mu - 0.5γ w'Σw)] = -(mu - γΣw)). This is the standard Markowitz mean-variance utility with risk-aversion γ (γ=1 recovers the classical 0.5 scaling; here 0.5*γ*w'Σw). Sign is correct and the gradient matches the objective (verified by hand).
- Constraint: sum(w)=1 (equality, with jac=ones). Bounds [min_weight, max_weight]. **OK**.
- Feasibility pre-checks: γ>=0 (required for convexity), bounds feasible for sum-to-1. **OK**.
- Covariance: Ledoit-Wolf (2004) shrinkage via sklearn (reference) OR sample cov ddof=1; symmetrized 0.5(cov+cov'); optional linear-identity shrinkage cov = (1-a)cov + a*mean_trace*I; eigenvalue PSD projection (clip negatives to 0) when min eig in [-1e-8, 0); raise if min eig < -1e-8. **OK** — the PSD projection is the standard numerical repair for strict convexity; the -1e-8 threshold correctly distinguishes "numerical noise" from "genuinely not PSD".
- objective_value reported = -objective(w) = the maximized utility (positive). **OK** — sign consistent.
- Post-solve verification: budget_residual |sum(w)-1| and bound_violation checked against 1e-9. **OK** — fail-closed.
- Sharpe = (port_ret - rf)/port_vol, per-period (non-annualized, consistent with portfolio.py policy); guarded vol>0 and non-finite. **OK**. sharpe_status disclosed for the zero-vol case.
- Starting point w0 = equal-weight clipped to bounds then renormalized. **OK**.

## Transportation (446-482)
- Flattened x_{i,j}; supply constraints A_ub (row i sums to supply, as <= supply) and demand A_eq (col j sums to demand). Requires total supply >= total demand. **OK** — correct LP formulation (supply as inequality is fine since shipping less is allowed; equality on demand).

## VRP — Clarke-Wright savings + 2-opt (484-592)
- Savings s(i,j) = d(0,i) + d(0,j) - d(i,j) (symmetric). For asymmetric: s(i,j) = d(i,0) + d(0,j) - d(i,j). **OK** — both are the correct Clarke-Wright (1964) savings definitions for the symmetric and asymmetric cases respectively.
- Merge legality: capacity respected, endpoints matched (route_i ends at i, route_j starts at j, etc.), reverse handled for symmetric. **OK** — a faithful parallel Clarke-Wright.
- 2-opt: standard segment reversal [a..b] reversed, accept if cost improves (>1e-12). **OK**.
- **Honest labeling: status="heuristic_feasible", optimal=False.** **OK** — CW+2opt is a heuristic, not exact; the code does not claim optimality. This is important integrity.
- Note: the parallel-savings merge loop iterates savings in descending order once (single pass), which is the standard "parallel savings" heuristic — not guaranteed optimal, correctly labeled. The merge-endpoint conditions are the correct parallel variant.

## Nonlinear (594-615)
- SLSQP; status "locally_converged", optimal=False. **OK** — honest: SLSQP gives local optima only.

## Feasibility tolerances (19-21)
- LP 1e-7, MILP 1e-6, portfolio 1e-9. These match HiGHS defaults (primal feasibility 1e-7) and are stricter for the portfolio (where the budget constraint is analytic). **OK/CHOICE** — appropriate.

## Summary
- NO BUGs. The mean-variance objective and its analytic gradient match (verified by differentiation); maximize sign handling, covariance (Ledoit-Wolf + PSD projection), and all post-solve feasibility re-verification are correct. Knapsack/assignment/transportation are exact formulations; VRP/nonlinear are honestly labeled heuristic/local. The only CHOICE worth noting: portfolio statistics are deliberately non-annualized (documented), so Sharpe here is per-period — consistent across modules, not a bug.
