# Lead Audit Findings — Closed-Loop MPC (simulation/closed_loop.py)

Auditor: lead. File read in full (701 lines). Verified against Scokaert & Rawlings (1999), Kerrigan & Maciejowski (2000), discrete double-integrator discretization. This is the module AGENTS.md section 11 flags ("read the gradient warning first") and remediation D2 ("exact MPC gradient, initial-step dynamics & soft state slack").

## Objective (203-208)
- J = sum_k (X_k - r_k)'Q(X_k - r_k) + sum_k U_k' R U_k. Implemented via q_cost = sum((tracking@Q)*tracking) = tracking'Qtracking summed; r_cost = sum((U@R)*U). **OK** — matches the docstring cost with Q on states, R on controls. No 0.5 factor (consistent between objective and gradient).

## Exact analytic gradient (210-216) — REMEDIATION D2 CHECK
- grad_X = tracking @ (Q + Q.T); grad_U = U @ (R + R.T).
- d/dX of sum tracking'Qtracking = (Q + Q')tracking (as a row: tracking'(Q+Q')). Implemented as tracking@(Q+Q.T) which gives each row_i = sum_j tracking_ij (Q+Q')_ji = [tracking(Q+Q')]_i. Correct.
- d/dU of sum U'RU = U(R + R'). Implemented as U@(R+R.T). Correct.
- **VERDICT: OK — the gradient is the EXACT analytic gradient of the objective** (not a finite-difference approximation). This confirms the AGENTS.md D2 claim that the exact MPC gradient is in place. I verified the matrix-calculus derivative by hand for both terms.

## Dynamics constraints + analytic Jacobian (219-231, 460-476) — REMEDIATION D2 initial-step check
- Equality residuals: k=0 -> X[0] - (A x0 + B U[0]); k>=1 -> X[k] - (A X[k-1] + B U[k]). **OK — the INITIAL-STEP dynamics (k=0 from x0, not from X[-1]) is correctly present**, confirming the D2 "initial-step dynamics" remediation. A common MPC bug is omitting the k=0 constraint or using the wrong prior state; not done here.
- Jacobian J (460-476): row block k=0 -> dX0/dU0 = -B, dX0/dX0 = I; row block k>=1 -> dXk/dUk = -B, dXk/dX(k-1) = -A, dXk/dXk = I. **OK — exact analytic Jacobian** of the equality constraints (verified by differentiating X[k]-(A X[k-1]+B U[k]) w.r.t. each decision coordinate). Column offsets (H*n_u for states, k*n_u for controls, (k-1)*n_x / k*n_x for lagged/current states) are consistent with the z=[U,X] packing (_unpack 173-177).

## Soft state constraints via slack (273-355, 295-313) — REMEDIATION D2 soft-slack check
- Slack vector s >= 0 (bounds [(0,None)] per element), softened as x_lo[j] - s <= X_k <= x_hi[j] + s.
- Inequality c(z)>=0 built as: lower -> (+1)*X_kj + s_kj - x_lo[j] >= 0; upper -> (-1)*X_kj + s_kj + x_hi[j] >= 0. J_ineq places x_sign at x_idx and +1 at s_idx. **OK — the soft state bounds are correctly formed** (verified: rearranging gives X>=x_lo-s and X<=x_hi+s).
- Penalty: eff_penalty * (sum(s) + sum(s^2)) — an exact L1 + smooth L2 (elastic-net style) penalty on the slack, cited to Scokaert & Rawlings (1999) / Kerrigan & Maciejowski (2000), which is the standard soft-constrained MPC formulation. **OK**.
- Slack gradient = eff_penalty*(1 + 2*slack). **OK — exact** derivative of (s + s^2).
- Objective scaled by 1/scale (max abs gradient) for SLSQP line-search conditioning; the scaling divides BOTH fun and jac (so the minimizer is preserved). **OK** — a legitimate numerical-stability transform, applied consistently.

## Two-stage solve (387-427)
- Stage 1: hard bounds (u and x), no slack. Feasible iff success AND dynamics residual<=1e-6 AND state_excess<=1e-6. Stage 2: if not, retry with slack; accept only if the returned U,X match a rollout of the clipped U and the state excess is within the slack + 1e-6 and slack>=-1e-6. On failure, returns the bounded dynamically-consistent initial trajectory. **OK** — fail-closed; never silently returns an infeasible "solution". slack_used reported honestly.
- Applied control is always clipped to hard u bounds (np.clip). **OK** — input bounds are hard as documented.

## Receding horizon + closed loop (489-628)
- Applies ONLY the first control action U[0] (optimal_control=U[0].copy()), then assimilates the measurement via the Kalman filter. **OK** — correct receding-horizon MPC.
- Reference scheduling: references = schedule[min(arange(n_steps+H-1), len(schedule)-1)] — consecutive references populate the horizon, last carried forward. r_path_t = references[t:t+H] (H rows). **OK** — no lookahead beyond the scheduled setpoints; carries the terminal reference forward.
- Warm-start: shift control sequence by one (drop first, pad tail) and shift state trajectory, padding the terminal state via one forward step. Packed to H*(n_u+n_x). **OK** — correct shift-and-pad warm start (standard MPC warm-starting).
- Constraints verified against ORIGINAL unrelaxed bounds (433-444) — a deliberate integrity check that soft-stage solutions are still reported against the true bounds. **OK**.
- all_constraints_satisfied = planned_ok AND controls_ok AND posterior_ok; three scopes (planned horizon / applied controls / posterior states) reported separately. **OK** — transparent, does not conflate planned vs realized feasibility.
- Strictly increasing measurement times enforced (526-527). **OK**.

## Stage-cost accounting note (566-570) — MINOR CHOICE
- Stage cost recorded at each step uses the PRIOR state z_t vs the CURRENT reference (tracking = z_t - references[t]), with the field stage_cost_state="prior_state" explicitly documenting this. The MPC objective internally uses the PREDICTED state trajectory vs r_path. These are different but each is internally consistent and the reported scope is disclosed ("prior_state"). This is a **CHOICE / disclosed accounting convention**, not a bug — but a reader comparing stage_costs to the MPC J should note the stage cost is the realized prior-state tracking, not the planned trajectory cost. Severity: MINOR (disclosed).

## Default twin (678-701)
- Discretized double integrator: A=[[1,dt],[0,1]], B=[[0.5dt^2],[dt]], H=I, Q=0.01I, R=0.1I. **OK** — this is the exact zero-order-hold discretization of x''=u over step dt (position and velocity states). Correct standard form.

## Summary
- NO BUGs. The three remediation claims in AGENTS.md D2 are all VERIFIED TRUE in code: (1) the MPC gradient is the exact analytic gradient (no finite-difference), (2) the initial-step dynamics constraint is present and correct, (3) the soft state slack with L1+L2 penalty is correctly formed with an exact gradient and is verified against original bounds. Jacobians are analytic and correct. Receding-horizon apply-first-action and warm-start shift-and-pad are correct. The only note is a disclosed MINOR accounting choice for the reported stage cost.
