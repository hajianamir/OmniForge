"""Enterprise Operations Research & Optimization Engine: LP, MILP, NLP, Portfolio, Knapsack, VRP, Assignment."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, linprog, milp, minimize

from omniforge.core.exceptions import OptimizationError
from omniforge.core.logging import get_logger

logger = get_logger(__name__)

# HiGHS uses distinct absolute feasibility tolerances for continuous and
# mixed-integer models. Check the returned vector in the original problem.
_LP_FEASIBILITY_TOLERANCE = 1e-7
_MILP_FEASIBILITY_TOLERANCE = 1e-6
_PORTFOLIO_FEASIBILITY_TOLERANCE = 1e-9
_PORTFOLIO_OPTIMALITY_TOLERANCE = 1e-6


def _numeric_array(values: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(values)
        if np.iscomplexobj(array):
            raise OptimizationError(f"{name} must contain real numeric values.")
        return array.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise OptimizationError(
            f"{name} must contain numeric values.",
            suggestions=["Check the shape and values of the optimization inputs."],
        ) from exc


def _objective_vector(values: list[float] | np.ndarray) -> np.ndarray:
    vector = _numeric_array(values, "c")
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        raise OptimizationError("c must be a non-empty, finite objective vector.")
    return vector


def _constraint_pair(
    matrix: list[list[float]] | np.ndarray | None,
    rhs: list[float] | np.ndarray | None,
    suffix: str,
    size: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    matrix_name, rhs_name = f"A_{suffix}", f"b_{suffix}"
    if matrix is None and rhs is None:
        return None, None
    if matrix is None or rhs is None:
        raise OptimizationError(
            f"{matrix_name} and {rhs_name} must be provided together.",
            suggestions=["Provide one right-hand-side value per constraint row, or omit both fields."],
        )
    coefficients = np.atleast_2d(_numeric_array(matrix, matrix_name))
    limits = np.atleast_1d(_numeric_array(rhs, rhs_name))
    if coefficients.ndim != 2 or coefficients.shape[1] != size or limits.shape != (len(coefficients),):
        raise OptimizationError(f"{matrix_name} must have {size} columns and one row per value in {rhs_name}.")
    if not np.isfinite(coefficients).all() or not np.isfinite(limits).all():
        raise OptimizationError(f"{matrix_name} and {rhs_name} must contain finite values.")
    return coefficients, limits


def _variable_bounds(
    lb: list[float] | np.ndarray, ub: list[float] | np.ndarray, size: int,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        lower = np.broadcast_to(_numeric_array(lb, "lower bounds"), (size,))
        upper = np.broadcast_to(_numeric_array(ub, "upper bounds"), (size,))
    except ValueError as exc:
        raise OptimizationError("Variable bounds must match the objective vector.") from exc
    if np.isnan(lower).any() or np.isnan(upper).any() or np.isposinf(lower).any() or np.isneginf(upper).any():
        raise OptimizationError("Variable bounds must be finite or unbounded in the appropriate direction.")
    if np.any(lower > upper):
        raise OptimizationError("Variable lower bounds cannot exceed upper bounds.")
    return lower, upper


def _lp_bounds(bounds: list[tuple[float | None, float | None]] | None, size: int) -> tuple[np.ndarray, np.ndarray]:
    if bounds is None:
        return np.zeros(size), np.full(size, np.inf)
    try:
        pairs = np.broadcast_to(np.asarray(bounds, dtype=object), (size, 2))
    except ValueError as exc:
        raise OptimizationError("bounds must contain a lower/upper pair for each variable.") from exc
    return _variable_bounds(
        [-np.inf if low is None else low for low in pairs[:, 0]],
        [np.inf if high is None else high for high in pairs[:, 1]],
        size,
    )


def _check_linear_solution(
    x: np.ndarray,
    objective: np.ndarray,
    inequality: tuple[np.ndarray | None, np.ndarray | None],
    equality: tuple[np.ndarray | None, np.ndarray | None],
    lower: np.ndarray,
    upper: np.ndarray,
    tolerance: float,
    integrality: np.ndarray | None = None,
) -> tuple[float, dict[str, float]]:
    if x.shape != objective.shape or not np.isfinite(x).all():
        raise OptimizationError("Solver returned a non-finite or malformed solution.")

    A_ub, b_ub = inequality
    A_eq, b_eq = equality
    upper_violation = float(np.max(A_ub @ x - b_ub, initial=0.0)) if A_ub is not None and b_ub is not None else 0.0
    equality_residual = float(np.max(np.abs(A_eq @ x - b_eq), initial=0.0)) if A_eq is not None and b_eq is not None else 0.0
    bound_violations = np.maximum(lower - x, x - upper)
    integer_residual = 0.0
    if integrality is not None:
        # Semi-continuous and semi-integer variables may be zero outside their box.
        at_semi_zero = (integrality >= 2) & (np.abs(x) <= tolerance)
        bound_violations[at_semi_zero] = 0.0
        integer_x = x[(integrality == 1) | (integrality == 3)]
        integer_residual = float(np.max(np.abs(integer_x - np.rint(integer_x)), initial=0.0))
    residuals = {
        "max_inequality_violation": upper_violation,
        "max_equality_residual": equality_residual,
        "max_bound_violation": float(np.max(bound_violations, initial=0.0)),
        "max_integrality_residual": integer_residual,
    }
    obj_value = float(objective @ x)
    if not np.isfinite([obj_value, *residuals.values()]).all() or max(residuals.values()) > tolerance:
        raise OptimizationError(
            "Solver reported success but the returned solution failed feasibility verification.",
            context={key: value for key, value in residuals.items() if np.isfinite(value)},
            suggestions=["Check constraint scaling and bounds before retrying."],
        )
    return obj_value, {"feasibility_tolerance": tolerance, **residuals}


def _bounded_budget_minimizer(cost: np.ndarray, min_weight: float, max_weight: float) -> np.ndarray:
    """Minimize a linear objective with common box bounds and a unit budget."""
    weights = np.full(len(cost), min_weight, dtype=float)
    remaining = 1.0 - len(cost) * min_weight
    for index in np.argsort(cost, kind="stable"):
        if remaining <= 0:
            break
        increment = min(max_weight - min_weight, remaining)
        weights[index] += increment
        remaining -= increment
    return weights


class OptimizationResult(BaseModel):
    """Standardized optimization solution payload."""

    problem_type: str
    status: str
    optimal: bool
    objective_value: float
    solution: list[float] | dict[str, Any]
    solver: str = "scipy_highs"
    iterations: int = 0
    details: dict[str, Any] = Field(default_factory=dict)


class OptimizationEngine:
    """Unified mathematical optimization and operations research solver suite."""

    def solve_lp(
        self,
        c: list[float] | np.ndarray,
        *,
        A_ub: list[list[float]] | np.ndarray | None = None,
        b_ub: list[float] | np.ndarray | None = None,
        A_eq: list[list[float]] | np.ndarray | None = None,
        b_eq: list[float] | np.ndarray | None = None,
        bounds: list[tuple[float | None, float | None]] | None = None,
        maximize: bool = False,
    ) -> OptimizationResult:
        """Solve a continuous Linear Program using SciPy HiGHS simplex/interior-point solver."""
        c_vec = _objective_vector(c)
        obj_c = -c_vec if maximize else c_vec
        inequality = _constraint_pair(A_ub, b_ub, "ub", c_vec.size)
        equality = _constraint_pair(A_eq, b_eq, "eq", c_vec.size)
        lower, upper = _lp_bounds(bounds, c_vec.size)
        res = linprog(
            c=obj_c, A_ub=inequality[0], b_ub=inequality[1], A_eq=equality[0], b_eq=equality[1],
            bounds=np.column_stack((lower, upper)), method="highs",
        )
        if not res.success:
            raise OptimizationError(
                f"Linear program did not converge: {res.message}",
                suggestions=["Check constraint feasibility and variable bounds."],
            )
        x = np.asarray(res.x, dtype=float)
        obj_val, residuals = _check_linear_solution(
            x, c_vec, inequality, equality, lower, upper, _LP_FEASIBILITY_TOLERANCE,
        )
        return OptimizationResult(
            problem_type="linear_programming",
            status=str(res.message),
            optimal=bool(res.success),
            objective_value=obj_val,
            solution=x.tolist(),
            solver="scipy_highs",
            iterations=int(getattr(res, "nit", 0)),
            details=residuals,
        )

    def solve_milp(
        self,
        c: list[float] | np.ndarray,
        integrality: list[int] | np.ndarray,
        *,
        A_ub: list[list[float]] | np.ndarray | None = None,
        b_ub: list[float] | np.ndarray | None = None,
        A_eq: list[list[float]] | np.ndarray | None = None,
        b_eq: list[float] | np.ndarray | None = None,
        lower_bounds: list[float] | np.ndarray | None = None,
        upper_bounds: list[float] | np.ndarray | None = None,
        maximize: bool = False,
    ) -> OptimizationResult:
        """Solve a Mixed-Integer Linear Program (MILP) using HiGHS branch-and-cut."""
        c_vec = _objective_vector(c)
        obj_c = -c_vec if maximize else c_vec
        codes = _numeric_array(integrality, "integrality")
        if codes.shape != c_vec.shape:
            raise OptimizationError("integrality vector length must match objective vector c.")
        if not np.isin(codes, [0, 1, 2, 3]).all():
            raise OptimizationError("integrality codes must be 0 (continuous), 1 (integer), 2 (semi-continuous), or 3 (semi-integer).")
        integ = codes.astype(int)
        lower, upper = _variable_bounds(
            np.zeros_like(c_vec) if lower_bounds is None else lower_bounds,
            np.full_like(c_vec, np.inf) if upper_bounds is None else upper_bounds,
            c_vec.size,
        )
        inequality = _constraint_pair(A_ub, b_ub, "ub", c_vec.size)
        equality = _constraint_pair(A_eq, b_eq, "eq", c_vec.size)
        constraint_list: list[LinearConstraint] = []
        if inequality[0] is not None and inequality[1] is not None:
            constraint_list.append(LinearConstraint(inequality[0], -np.inf, inequality[1]))
        if equality[0] is not None and equality[1] is not None:
            constraint_list.append(LinearConstraint(equality[0], equality[1], equality[1]))
        res = milp(
            c=obj_c,
            integrality=integ,
            bounds=Bounds(lower, upper),
            constraints=constraint_list if constraint_list else None,
        )
        if not res.success or res.x is None:
            raise OptimizationError(f"MILP optimization failed: {res.message}")
        x = np.asarray(res.x, dtype=float)
        obj_val, residuals = _check_linear_solution(
            x, c_vec, inequality, equality, lower, upper, _MILP_FEASIBILITY_TOLERANCE, integ,
        )
        return OptimizationResult(
            problem_type="mixed_integer_linear_programming",
            status=str(res.message),
            optimal=bool(res.success),
            objective_value=obj_val,
            solution=x.tolist(),
            solver="scipy_highs_milp",
            details=residuals,
        )

    def solve_knapsack(
        self,
        values: list[float],
        weights: list[float],
        capacity: float,
        item_names: list[str] | None = None,
    ) -> OptimizationResult:
        """Solve 0-1 Knapsack / discrete budget allocation to global optimality via MILP."""
        n = len(values)
        if n == 0 or len(weights) != n:
            raise OptimizationError("values and weights must be non-empty lists of equal length.")
        res = self.solve_milp(
            c=values,
            integrality=[1] * n,
            A_ub=[weights],
            b_ub=[capacity],
            lower_bounds=[0.0] * n,
            upper_bounds=[1.0] * n,
            maximize=True,
        )
        names = item_names or [f"item_{i}" for i in range(n)]
        sol_vec = res.solution if isinstance(res.solution, list) else []
        chosen = [names[i] for i, x in enumerate(sol_vec) if float(x) > 0.5]
        total_w = float(sum(float(weights[i]) for i, x in enumerate(sol_vec) if float(x) > 0.5))
        return OptimizationResult(
            problem_type="knapsack_allocation",
            status="optimal",
            optimal=True,
            objective_value=res.objective_value,
            solution={"selected_items": chosen, "binary_vector": res.solution},
            solver="scipy_highs_milp",
            details={"total_weight": round(total_w, 6), "capacity": capacity, "utilization_pct": round(total_w / max(capacity, 1e-12) * 100.0, 2)},
        )

    def solve_assignment(
        self, cost_matrix: list[list[float]] | np.ndarray, maximize: bool = False
    ) -> OptimizationResult:
        """Solve linear sum assignment (resource-to-task matching) via the Hungarian algorithm."""
        mat = np.asarray(cost_matrix, dtype=float)
        if mat.ndim != 2:
            raise OptimizationError("cost_matrix must be 2D.")
        row_ind, col_ind = linear_sum_assignment(-mat if maximize else mat)
        total = float(mat[row_ind, col_ind].sum())
        pairs = [{"row": int(r), "col": int(c), "value": float(mat[r, c])} for r, c in zip(row_ind, col_ind, strict=False)]
        return OptimizationResult(
            problem_type="linear_assignment",
            status="optimal",
            optimal=True,
            objective_value=round(total, 6),
            solution={"assignments": pairs},
            solver="scipy_hungarian",
        )

    def optimize_portfolio(
        self,
        expected_returns: list[float] | np.ndarray,
        cov_matrix: list[list[float]] | np.ndarray | None = None,
        *,
        returns_history: list[list[float]] | np.ndarray | None = None,
        covariance_estimator: str = "ledoit_wolf",
        shrinkage_alpha: float | None = None,
        risk_aversion: float = 2.0,
        risk_free_rate: float = 0.0,
        min_weight: float = 0.0,
        max_weight: float = 1.0,
        asset_names: list[str] | None = None,
    ) -> OptimizationResult:
        """Solve Markowitz Mean-Variance portfolio optimization with Ledoit-Wolf (2004) shrinkage & box constraints."""
        mu = _numeric_array(expected_returns, "expected_returns").ravel()
        n = len(mu)
        if n == 0 or not np.isfinite(mu).all():
            raise OptimizationError("expected_returns must contain finite values for at least one asset.")
        portfolio_parameters = [risk_aversion, risk_free_rate, min_weight, max_weight]
        if shrinkage_alpha is not None:
            portfolio_parameters.append(shrinkage_alpha)
        if not np.isfinite(portfolio_parameters).all():
            raise OptimizationError("Portfolio risk parameters and weight bounds must be finite.")
        shrinkage_used: float = 0.0
        cov_method = "supplied_matrix"
        if returns_history is not None:
            ret_mat = _numeric_array(returns_history, "returns_history")
            if ret_mat.ndim != 2 or ret_mat.shape[1] != n or ret_mat.shape[0] < 2:
                raise OptimizationError(
                    "returns_history must be a 2D (T >= 2, n_assets) array aligned with expected_returns."
                )
            if not np.isfinite(ret_mat).all():
                raise OptimizationError("returns_history must contain finite values.")
            if covariance_estimator.lower() == "ledoit_wolf":
                from sklearn.covariance import LedoitWolf

                lw = LedoitWolf().fit(ret_mat)
                cov = np.asarray(lw.covariance_, dtype=float)
                shrinkage_used = float(lw.shrinkage_)
                cov_method = "ledoit_wolf_2004"
            else:
                cov = np.atleast_2d(np.cov(ret_mat, rowvar=False, ddof=1))
                cov_method = "sample_covariance"
        else:
            if cov_matrix is None:
                raise OptimizationError("Provide either cov_matrix or returns_history.")
            cov = _numeric_array(cov_matrix, "cov_matrix")

        if cov.shape != (n, n) or not np.isfinite(cov).all():
            raise OptimizationError("Covariance matrix must be finite, square, and aligned with expected_returns.")
        if risk_aversion < 0.0:
            raise OptimizationError("risk_aversion must be non-negative for convex mean-variance optimization.")
        if min_weight > max_weight or n * min_weight > 1.0 + 1e-9 or n * max_weight < 1.0 - 1e-9:
            raise OptimizationError(
                f"Infeasible portfolio weight bounds [{min_weight}, {max_weight}] for {n} assets summing to 1."
            )
        cov_sym = 0.5 * cov + 0.5 * cov.T
        if shrinkage_alpha is not None:
            alpha_s = float(np.clip(shrinkage_alpha, 0.0, 1.0))
            mu_trace = float(np.sum(np.diag(cov_sym) / n))
            cov_sym = (1.0 - alpha_s) * cov_sym + alpha_s * mu_trace * np.eye(n, dtype=float)
            shrinkage_used = alpha_s
            cov_method = "linear_identity_shrinkage"
        # Check and repair covariance relative to its scale, before solving.
        covariance_scale = float(np.max(np.abs(cov_sym))) or 1.0
        eigvals, eigvecs = np.linalg.eigh(cov_sym / covariance_scale)
        if float(eigvals[0]) < -1e-8:
            raise OptimizationError("Covariance matrix is not positive semi-definite.")
        if float(eigvals[0]) < 0.0:
            repaired = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
            cov_sym = (0.5 * repaired + 0.5 * repaired.T) * covariance_scale

        # Express the objective in deviations from equal weights. Feasible
        # deviations sum to zero, so constants and common covariance components
        # may be removed before choosing the objective's numerical scale.
        w0 = np.full(n, 1.0 / n)
        cov_rows_centered = cov_sym - np.sum(cov_sym / n, axis=1, keepdims=True)
        cov_budget = cov_rows_centered - np.sum(cov_rows_centered / n, axis=0, keepdims=True)
        marginal_risk = cov_rows_centered.T @ w0

        if risk_aversion == 0.0:
            linear = -mu
            hessian = np.zeros_like(cov_budget)
        else:
            linear = (mu[0] - mu) + risk_aversion * marginal_risk
            hessian = risk_aversion * (0.5 * cov_budget + 0.5 * cov_budget.T)
        if not np.isfinite(linear).all() or not np.isfinite(hessian).all():
            raise OptimizationError("Portfolio objective could not be represented at the supplied numerical scale.")

        linear_cost = linear
        scale = max(float(np.max(np.abs(linear))), float(np.max(np.abs(hessian)))) or 1.0
        linear = linear / scale
        hessian = hessian / scale

        def objective(w: np.ndarray) -> float:
            deviation = w - w0
            return float(linear @ deviation + 0.5 * deviation @ hessian @ deviation)

        def gradient(w: np.ndarray) -> np.ndarray:
            return np.asarray(linear + hessian @ (w - w0), dtype=float)

        if not np.any(hessian):
            # The greedy allocation is exact for the box-constrained linear
            # problem and does not depend on a numerical solver's tolerances.
            w_opt = w0 if np.all(linear_cost == linear_cost[0]) else _bounded_budget_minimizer(linear_cost, min_weight, max_weight)
            solver, iterations = "bounded_budget_linear", 0
        else:
            res = minimize(
                objective,
                w0,
                jac=gradient,
                method="SLSQP",
                bounds=[(min_weight, max_weight)] * n,
                constraints=[{
                    "type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(n),
                }],
                options={"ftol": 1e-12, "maxiter": 500},
            )
            if not res.success:
                raise OptimizationError(f"Portfolio optimization failed: {res.message}")
            w_opt = np.asarray(res.x, dtype=float)
            solver, iterations = "scipy_slsqp", int(res.nit)

        if w_opt.shape != mu.shape or not np.isfinite(w_opt).all():
            raise OptimizationError("Portfolio solver returned a non-finite or malformed solution.")
        budget_residual = abs(float(w_opt.sum()) - 1.0)
        bound_violation = float(np.max(np.maximum(min_weight - w_opt, w_opt - max_weight), initial=0.0))
        if max(budget_residual, bound_violation) > _PORTFOLIO_FEASIBILITY_TOLERANCE:
            raise OptimizationError(
                "Portfolio solver reported success but the returned weights violate the budget or bounds.",
                context={"budget_residual": budget_residual, "max_bound_violation": bound_violation},
            )
        # For a convex objective the linearized improvement over the feasible
        # set bounds the distance in objective value to the global optimum.
        grad = gradient(w_opt)
        direction = w_opt - _bounded_budget_minimizer(grad, min_weight, max_weight)
        raw_gap = float(grad @ direction)
        if not np.isfinite(raw_gap) or raw_gap > _PORTFOLIO_OPTIMALITY_TOLERANCE:
            raise OptimizationError(
                "Portfolio solver did not meet the normalized optimality tolerance.",
                context={"normalized_optimality_gap": raw_gap} if np.isfinite(raw_gap) else {},
            )
        optimality_gap = max(0.0, raw_gap)
        port_ret = float(w_opt @ mu)
        port_var = max(float(w_opt @ cov_sym @ w_opt), 0.0)
        port_vol = float(np.sqrt(port_var))
        utility = port_ret - (0.5 * risk_aversion) * port_var
        sharpe = (port_ret - float(risk_free_rate)) / port_vol if port_vol > 0.0 else None
        if not np.isfinite([port_ret, port_vol, utility]).all():
            raise OptimizationError("Portfolio solver returned non-finite return, volatility, or utility.")
        sharpe_status = "undefined_zero_volatility" if sharpe is None else "available"
        if sharpe is not None and not np.isfinite(sharpe):
            sharpe, sharpe_status = None, "undefined_nonfinite_ratio"
        names = asset_names or [f"asset_{i}" for i in range(n)]
        if len(names) != n:
            raise OptimizationError(
                f"asset_names length ({len(names)}) must match number of assets ({n})."
            )
        if len(set(names)) != len(names):
            raise OptimizationError("asset_names must contain unique names.")
        weights_map = dict(zip(names, w_opt.tolist(), strict=True))
        return OptimizationResult(
            problem_type="portfolio_mean_variance",
            status="optimal",
            optimal=True,
            objective_value=utility,
            solution=weights_map,
            solver=solver,
            iterations=iterations,
            details={
                "expected_return": port_ret,
                "volatility": port_vol,
                "sharpe_ratio": sharpe,
                "sharpe_status": sharpe_status,
                "feasibility_tolerance": _PORTFOLIO_FEASIBILITY_TOLERANCE,
                "budget_residual": budget_residual,
                "max_bound_violation": bound_violation,
                "normalized_optimality_gap": optimality_gap,
                "normalized_optimality_tolerance": _PORTFOLIO_OPTIMALITY_TOLERANCE,
                "covariance_estimator": cov_method,
                "shrinkage_intensity": round(shrinkage_used, 6),
            },
        )

    def solve_transportation(
        self,
        supply: list[float],
        demand: list[float],
        cost_matrix: list[list[float]] | np.ndarray,
    ) -> OptimizationResult:
        """Solve minimum-cost supply chain transportation flow problem via LP."""
        s = np.asarray(supply, dtype=float)
        d = np.asarray(demand, dtype=float)
        costs = np.asarray(cost_matrix, dtype=float)
        m, n = costs.shape
        if len(s) != m or len(d) != n:
            raise OptimizationError("Supply/demand lengths must match cost_matrix dimensions.")
        if float(s.sum()) + 1e-9 < float(d.sum()):
            raise OptimizationError("Total supply is less than total demand (infeasible).")

        # Decision variables x_{i,j} flattened row-major
        c = costs.ravel()
        A_ub = np.zeros((m, m * n), dtype=float)
        for i in range(m):
            A_ub[i, i * n : (i + 1) * n] = 1.0
        A_eq = np.zeros((n, m * n), dtype=float)
        for j in range(n):
            for i in range(m):
                A_eq[j, i * n + j] = 1.0

        res = self.solve_lp(c, A_ub=A_ub, b_ub=s, A_eq=A_eq, b_eq=d, bounds=[(0.0, None)] * (m * n))
        flow = np.asarray(res.solution, dtype=float).reshape(m, n)
        return OptimizationResult(
            problem_type="supply_chain_transportation",
            status="optimal",
            optimal=True,
            objective_value=res.objective_value,
            solution={"flow_matrix": flow.tolist()},
            solver="scipy_highs",
            details=res.details,
        )

    @staticmethod
    def _two_opt_route(route: list[int], dist: np.ndarray) -> list[int]:
        """Improve a single depot-to-depot route [0, ..., 0] via exact 2-opt local search."""
        best = list(route)
        m = len(best)
        if m <= 4:
            return best

        def _cost(seq: list[int]) -> float:
            return sum(float(dist[seq[k], seq[k + 1]]) for k in range(len(seq) - 1))

        best_cost = _cost(best)
        improved = True
        while improved:
            improved = False
            for a in range(1, m - 2):
                for b in range(a + 1, m - 1):
                    candidate = best[:a] + best[a : b + 1][::-1] + best[b + 1 :]
                    cand_cost = _cost(candidate)
                    if cand_cost + 1e-12 < best_cost:
                        best = candidate
                        best_cost = cand_cost
                        improved = True
                        break
                if improved:
                    break
        return best

    def solve_vrp_savings(
        self,
        distance_matrix: list[list[float]] | np.ndarray,
        demands: list[float],
        vehicle_capacity: float,
    ) -> OptimizationResult:
        """Solve Capacitated Vehicle Routing Problem (CVRP) via Clarke-Wright Savings + 2-opt."""
        dist = np.asarray(distance_matrix, dtype=float)
        n = dist.shape[0]
        if dist.ndim != 2 or dist.shape[1] != n or n < 2 or len(demands) != n:
            raise OptimizationError("distance_matrix (NxN) and demands (length N, depot=0) required.")
        if vehicle_capacity <= 0.0:
            raise OptimizationError("vehicle_capacity must be positive.")
        if any(float(d) > vehicle_capacity + 1e-12 for d in demands[1:]):
            raise OptimizationError("At least one customer demand exceeds vehicle_capacity (infeasible CVRP).")

        is_symmetric = bool(np.allclose(dist, dist.T, atol=1e-9))

        # Initial routes: depot -> customer -> depot
        routes: dict[int, list[int]] = {i: [i] for i in range(1, n)}
        route_load: dict[int, float] = {i: float(demands[i]) for i in range(1, n)}
        cust_to_route: dict[int, int] = {i: i for i in range(1, n)}

        savings: list[tuple[float, int, int]] = []
        if is_symmetric:
            for i in range(1, n):
                for j in range(i + 1, n):
                    sav = float(dist[0, i] + dist[0, j] - dist[i, j])
                    if sav > 1e-12:
                        savings.append((sav, i, j))
        else:
            for i in range(1, n):
                for j in range(1, n):
                    if i == j:
                        continue
                    sav = float(dist[i, 0] + dist[0, j] - dist[i, j])
                    if sav > 1e-12:
                        savings.append((sav, i, j))
        savings.sort(key=lambda t: t[0], reverse=True)

        for _, i, j in savings:
            ri, rj = cust_to_route[i], cust_to_route[j]
            if ri == rj:
                continue
            route_i, route_j = routes[ri], routes[rj]
            if route_load[ri] + route_load[rj] > vehicle_capacity + 1e-12:
                continue
            if route_i[-1] == i and route_j[0] == j:
                merged = route_i + route_j
            elif is_symmetric and route_j[-1] == j and route_i[0] == i:
                merged = route_j + route_i
            elif is_symmetric and route_i[-1] == i and route_j[-1] == j:
                merged = route_i + route_j[::-1]
            elif is_symmetric and route_i[0] == i and route_j[0] == j:
                merged = route_i[::-1] + route_j
            else:
                continue
            routes[ri] = merged
            route_load[ri] += route_load[rj]
            del routes[rj]
            del route_load[rj]
            for c_id in merged:
                cust_to_route[c_id] = ri

        final_routes: list[list[int]] = []
        total_dist = 0.0
        for r in routes.values():
            full = self._two_opt_route([0, *r, 0], dist)
            route_d = sum(float(dist[full[k], full[k + 1]]) for k in range(len(full) - 1))
            total_dist += route_d
            final_routes.append(full)

        return OptimizationResult(
            problem_type="capacitated_vrp",
            status="heuristic_feasible",
            optimal=False,
            objective_value=round(total_dist, 4),
            solution={"routes": final_routes},
            solver="clarke_wright_savings_2opt",
            details={"n_vehicles_used": len(final_routes)},
        )

    def solve_nonlinear(
        self,
        objective: Callable[[np.ndarray], float],
        x0: list[float],
        *,
        bounds: list[tuple[float | None, float | None]] | None = None,
        constraints: list[dict[str, Any]] | None = None,
    ) -> OptimizationResult:
        """Solve smooth nonlinear constrained optimization via SLSQP."""
        res = minimize(objective, np.asarray(x0, dtype=float), method="SLSQP", bounds=bounds, constraints=constraints or ())
        if not res.success:
            raise OptimizationError(f"Nonlinear optimization failed: {res.message}")
        return OptimizationResult(
            problem_type="nonlinear_programming",
            status="locally_converged",
            optimal=False,
            objective_value=round(float(res.fun), 6),
            solution=[round(float(v), 6) for v in res.x],
            solver="scipy_slsqp",
            iterations=int(res.nit),
            details={"solver_message": str(res.message)},
        )
