"""Predict-then-optimize and stochastic dual dynamic programming (SDDP).

Two distinct capabilities share one theme: *the decision depends on a prediction, so the
prediction's error is the decision's risk*. Both are implemented so that the error is visible
rather than assumed away.

Predict-then-optimize
---------------------
:func:`predict_then_optimize` takes a prediction function and an LP, and reports:
the solution at the point prediction (**optimistic**: plugging in a point estimate ignores
uncertainty), and, when a ``PredictorUncertainty`` is supplied, the solution under the worst case
for each uncertain coefficient (**robust**). The robust solution is what a decision-maker should
use when under-delivering is worse than the cost of hedging. The two are reported side by side, and
the *price of robustness* is the explicit difference in objective value.

SDDP
----
:class:`SDDPPlanner` implements stochastic dual dynamic programming for a linear multistage
problem. It is validated against an **extensive-form** solution: for a small instance the
deterministic equivalent can be solved exactly as a single LP, so the SDDP bound is compared to an
externally computed optimum rather than to itself. That comparison is the reason to trust it.

The guarantees and the limits
-----------------------------
**Claimed:** for a finite-horizon linear problem whose uncertainty is stage-wise independent and
discretised into a finite set of scenarios (a scenario tree), SDDP converges to the tree's optimal
value from below, and the returned policy is *feasible and non-anticipative*: the decision at a
stage depends only on information available at that stage.

**Not claimed:**

* **No global optimality for multistage problems.** A single SDDP run yields a *lower bound*
  together with a policy. The policy's simulated cost is an upper bound estimate. Cut sharing
  (the usual "one cut set for all forward passes") plus stage-wise independence give asymptotic
  convergence, but any finite run is a bound plus a heuristic policy, and this module reports both
  rather than declaring optimality.
* **No general nonlinear recourse.** Recourse must be linear and the uncertainty must enter the
  right-hand side only, which is what makes the cut generation valid.
* **No stage-wise dependent uncertainty.** Serially correlated uncertainty needs a Markovian
  scenario tree; this implementation assumes independence.
* **No integer decisions.** That is SDDiP territory (Lagrangian cuts), not implemented here.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from scipy.optimize import linprog

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.logging import get_logger
from omniforge.optimization.solvers import OptimizationResult

logger = get_logger(__name__)

#: HiGHS feasibility tolerance used when checking a returned solution in the original problem,
#: mirroring the tolerance discipline in :mod:`omniforge.optimization.solvers`.
_FEASIBILITY_TOLERANCE = 1e-7


class PredictOptimizeError(OmniForgeError):
    """Base class for predict-then-optimize failures."""

    default_error_code = "OmniForge-PTO-001"


class SDDPError(OmniForgeError):
    """Base class for SDDP failures."""

    default_error_code = "OmniForge-SDDP-001"


class NonAnticipativeError(SDDPError):
    """Raised when a policy would use information not yet available at its stage."""

    default_error_code = "OmniForge-SDDP-002"


class RobustnessMode(StrEnum):
    """How a predicted coefficient is treated by the optimiser."""

    POINT = "point"
    ROBUST = "robust"


# ----------------------------------------------------------------------------------------------
# Predict-then-optimize
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PredictorUncertainty:
    """Per-coefficient uncertainty of a prediction, as half-widths.

    Half-widths are *absolute* deviations, not standard deviations: the robust model is
    distribution-free (a box), which is what makes it valid without assuming a noise law.
    """

    half_widths: Mapping[str, float]
    coverage: str = "box: every coefficient may deviate by at most half_width"

    def __post_init__(self) -> None:
        if not self.half_widths:
            raise PredictOptimizeError("PredictorUncertainty needs at least one half-width.")
        for name, value in self.half_widths.items():
            if not isinstance(name, str) or not name:
                raise PredictOptimizeError("Uncertainty keys must be non-empty coefficient names.")
            if not np.isfinite(value) or value < 0.0:
                raise PredictOptimizeError(
                    f"Half-width for {name!r} must be a finite non-negative number.",
                    context={"coefficient": name, "value": value},
                )

    def as_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in sorted(self.half_widths.items())}


@dataclass(frozen=True, slots=True)
class PredictThenOptimizeResult:
    """Both the point and robust solutions, so the hedge is visible."""

    mode: RobustnessMode
    objective: float
    solution: tuple[float, ...]
    point_objective: float
    point_solution: tuple[float, ...]
    price_of_robustness: float
    predictions: Mapping[str, float]
    uncertainty: Mapping[str, float]
    feasible: bool
    method: str = "scipy_highs"

    @property
    def degraded(self) -> bool:
        """True when hedging changed the decision, which is the case worth reporting."""
        return self.price_of_robustness > 1e-9 or self.solution != self.point_solution

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "objective": self.objective,
            "solution": list(self.solution),
            "point_objective": self.point_objective,
            "point_solution": list(self.point_solution),
            "price_of_robustness": self.price_of_robustness,
            "predictions": dict(sorted(self.predictions.items())),
            "uncertainty": dict(sorted(self.uncertainty.items())),
            "feasible": self.feasible,
            "method": self.method,
            "degraded": self.degraded,
        }


def _solve_lp(
    c: np.ndarray,
    bounds: Sequence[tuple[float | None, float | None]],
    constraints: Mapping[str, tuple[np.ndarray, np.ndarray]],
    *,
    maximize: bool,
) -> tuple[np.ndarray, float]:
    objective = -c if maximize else c
    rows_ub = [matrix for name, (matrix, _) in constraints.items() if name.endswith("_ub")]
    rhs_ub = [rhs for name, (_, rhs) in constraints.items() if name.endswith("_ub")]
    rows_eq = [matrix for name, (matrix, _) in constraints.items() if name.endswith("_eq")]
    rhs_eq = [rhs for name, (_, rhs) in constraints.items() if name.endswith("_eq")]
    result = linprog(
        c=objective,
        A_ub=np.vstack(rows_ub) if rows_ub else None,
        b_ub=np.concatenate(rhs_ub) if rhs_ub else None,
        A_eq=np.vstack(rows_eq) if rows_eq else None,
        b_eq=np.concatenate(rhs_eq) if rhs_eq else None,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise PredictOptimizeError(
            f"The linear program could not be solved: {result.message}",
            suggestions=["Check that the constraints admit a feasible point under these coefficients."],
            context={"status": str(result.status)},
        )
    solution = np.asarray(result.x, dtype=float)
    return solution, float(c @ solution)


def predict_then_optimize(
    *,
    predictions: Mapping[str, float],
    objective: Mapping[str, float],
    bounds: Mapping[str, tuple[float | None, float | None]],
    constraints: Mapping[str, Mapping[str, float]],
    constraint_bounds: Mapping[str, tuple[float | str | None, float | str | None]],
    uncertainty: PredictorUncertainty | None = None,
    maximize: bool = True,
    pessimistic_direction: Mapping[str, str] | None = None,
) -> PredictThenOptimizeResult:
    """Optimise a linear decision given predicted coefficients, with an optional robust hedge.

    Args:
        predictions: Predicted coefficient values, keyed by name.
        objective: Objective coefficient per decision variable (a constant objective term).
        bounds: ``(lower, upper)`` per decision variable; ``None`` means unbounded on that side.
        constraints: ``{constraint: {variable: coefficient}}``, the left-hand side of each row.
        constraint_bounds: ``{constraint: (lower, upper)}``. A bound may be a number, or the *name*
            of a predicted coefficient, in which case that prediction supplies the value. ``None``
            leaves the side unbounded. Naming a coefficient is how a prediction enters the model:
            it is either an objective coefficient or a right-hand side, and this is the only
            ambiguity the caller has to resolve explicitly.
        uncertainty: Optional per-coefficient half-widths. Only coefficients that actually feed the
            model may be perturbed.
        maximize: Direction of the objective.
        pessimistic_direction: Optional ``{coefficient: "lower"|"upper"}`` overrides. For an
            *objective* coefficient the worst side follows from its sign; for a right-hand-side
            coefficient it does not -- a smaller demand is worse when maximising revenue but a
            smaller capacity is not -- so the direction is a modelling statement the caller must be
            able to make. Without an override a right-hand-side coefficient is assumed to be
            "more is better", which is the common case but is written down rather than guessed.

    Returns:
        A :class:`PredictThenOptimizeResult` with both the point and robust solutions and the price
        of robustness. The robust solution is worst case over the *box*, so it is a guarantee over
        everything inside the box and says nothing about what happens outside it.
    """
    if not predictions:
        raise PredictOptimizeError("predictions must not be empty.")
    variables = tuple(objective)
    if not variables:
        raise PredictOptimizeError("objective must declare at least one decision variable.")
    for name, value in predictions.items():
        if not np.isfinite(value):
            raise PredictOptimizeError(f"Prediction for {name!r} must be finite.")
    missing = [name for name in variables if name not in bounds]
    if missing:
        raise PredictOptimizeError(
            f"No bounds declared for decision variable(s) {sorted(missing)}.",
            context={"missing": sorted(missing)},
        )

    c = np.array([float(objective[name]) for name in variables], dtype=float)
    ordered_bounds = [bounds[name] for name in variables]
    names_sorted = sorted(constraint_bounds)

    # Resolve each side to either a literal number or a coefficient name that will be substituted.
    resolved: dict[str, tuple[tuple[str, float | str | None], tuple[str, float | str | None]]] = {}
    for name in names_sorted:
        if name not in constraints:
            raise PredictOptimizeError(
                f"Bounds declared for constraint {name!r}, which has no left-hand side.",
                context={"constraint": name, "declared": sorted(constraints)},
            )
        declared_lower, declared_upper = constraint_bounds[name]
        sides: list[tuple[str, float | str | None]] = []
        for declared in (declared_lower, declared_upper):
            if declared is None:
                sides.append(("none", None))
            elif isinstance(declared, str):
                if declared not in predictions:
                    raise PredictOptimizeError(
                        f"Constraint {name!r} refers to unknown predicted coefficient {declared!r}.",
                        context={"constraint": name, "coefficient": declared, "predicted": sorted(predictions)},
                    )
                sides.append(("coef", declared))
            else:
                if not np.isfinite(declared):
                    raise PredictOptimizeError(f"Bound for constraint {name!r} must be finite or None.")
                sides.append(("const", float(declared)))
        if sides[0][0] == "none" and sides[1][0] == "none":
            raise PredictOptimizeError(f"Constraint {name!r} has no finite side.")
        resolved[name] = (sides[0], sides[1])

    # Build the inequality rows once: only the right-hand side moves between the point and the
    # robust problem, which is exactly the structure of a box uncertainty model.
    rows: list[np.ndarray] = []
    row_spec: list[tuple[str, str, str]] = []  # (constraint, side, mode)
    for name in names_sorted:
        row = np.array([float(constraints[name].get(variable, 0.0)) for variable in variables], dtype=float)
        for side, (mode, _payload) in zip(("lower", "upper"), resolved[name], strict=True):
            if mode == "none":
                continue
            rows.append(-row if side == "lower" else row)
            row_spec.append((name, side, mode))
    matrix_ub = np.vstack(rows)

    def _rhs(coefficients: Mapping[str, float]) -> np.ndarray:
        rhs = np.empty(len(row_spec), dtype=float)
        for index, (name, side, mode) in enumerate(row_spec):
            payload = resolved[name][0 if side == "lower" else 1][1]
            value = coefficients[str(payload)] if mode == "coef" else float(str(payload))
            rhs[index] = -value if side == "lower" else value
        return rhs

    rhs_point = _rhs(predictions)
    solution, objective_value = _solve_lp(
        c, ordered_bounds, {"constraint_ub": (matrix_ub, rhs_point)}, maximize=maximize,
    )
    point_solution = tuple(float(value) for value in solution)
    feasible = _check_feasible(solution, ordered_bounds, matrix_ub, rhs_point)

    if uncertainty is None:
        return PredictThenOptimizeResult(
            mode=RobustnessMode.POINT,
            objective=objective_value,
            solution=point_solution,
            point_objective=objective_value,
            point_solution=point_solution,
            price_of_robustness=0.0,
            predictions=dict(predictions),
            uncertainty={},
            feasible=feasible,
        )

    rhs_names = {str(payload) for (mode, payload) in (side for pair in resolved.values() for side in pair) if mode == "coef"}
    for name in uncertainty.half_widths:
        if name not in predictions:
            raise PredictOptimizeError(
                f"Uncertainty declared for {name!r}, which is not a predicted coefficient.",
                context={"coefficient": name, "predicted": sorted(predictions)},
            )
        if name not in variables and name not in rhs_names:
            raise PredictOptimizeError(
                f"Uncertainty declared for {name!r}, which feeds neither the objective nor a "
                "constraint right-hand side, so it cannot affect the decision.",
                context={"coefficient": name, "objective": list(variables), "rhs": sorted(rhs_names)},
            )

    direction = dict(pessimistic_direction or {})
    unknown = sorted(set(direction) - set(uncertainty.half_widths))
    if unknown:
        raise PredictOptimizeError(
            f"pessimistic_direction names coefficient(s) {unknown} with no declared uncertainty.",
            context={"unknown": unknown},
        )
    for name, chosen in direction.items():
        if chosen not in {"lower", "upper"}:
            raise PredictOptimizeError(
                f"pessimistic_direction for {name!r} must be 'lower' or 'upper', not {chosen!r}."
            )

    worst_case = dict(predictions)
    for name, half_width in uncertainty.half_widths.items():
        if name in direction:
            chosen = direction[name]
        elif name in variables:
            chosen = _pessimistic_side(float(objective[name]), maximize)
        else:
            # A right-hand-side coefficient: with no override, take "more is better", so the
            # pessimistic side is the lower one for a maximisation and the upper one otherwise.
            chosen = "lower" if maximize else "upper"
        worst_case[name] = predictions[name] + (half_width if chosen == "upper" else -half_width)

    rhs_robust = _rhs(worst_case)
    robust_solution, robust_objective = _solve_lp(
        c, ordered_bounds, {"constraint_ub": (matrix_ub, rhs_robust)}, maximize=maximize,
    )
    robust_feasible = _check_feasible(robust_solution, ordered_bounds, matrix_ub, rhs_robust)
    return PredictThenOptimizeResult(
        mode=RobustnessMode.ROBUST,
        objective=robust_objective,
        solution=tuple(float(value) for value in robust_solution),
        point_objective=objective_value,
        point_solution=point_solution,
        # The price of robustness is how much objective the hedge gives up; it is defined to be
        # non-negative so that it reads as a cost regardless of optimisation direction.
        price_of_robustness=objective_value - robust_objective if maximize else robust_objective - objective_value,
        predictions=dict(predictions),
        uncertainty=uncertainty.as_dict(),
        feasible=robust_feasible,
    )


def _pessimistic_side(objective_weight: float, maximize: bool) -> str:
    """Which side of a coefficient's uncertainty is worst for a linear objective."""
    if objective_weight == 0.0:
        # A coefficient with no objective weight cannot change the objective, so the choice is
        # arbitrary; padding downward is the conservative default for a demand-like quantity.
        return "lower"
    worsen_with_lower = (objective_weight > 0) == bool(maximize)
    return "lower" if worsen_with_lower else "upper"


def _check_feasible(
    solution: np.ndarray,
    bounds: Sequence[tuple[float | None, float | None]],
    matrix_ub: np.ndarray,
    rhs_ub: np.ndarray,
) -> bool:
    """Verify the returned vector in the original problem, not just the solver's report."""
    if not np.all(np.isfinite(solution)):
        return False
    for value, (lower, upper) in zip(solution, bounds, strict=True):
        if lower is not None and value < lower - _FEASIBILITY_TOLERANCE:
            return False
        if upper is not None and value > upper + _FEASIBILITY_TOLERANCE:
            return False
    residual = matrix_ub @ solution - rhs_ub
    return bool(np.all(residual <= _FEASIBILITY_TOLERANCE))


# ----------------------------------------------------------------------------------------------
# SDDP
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StageProblem:
    """One stage of the multistage problem.

    The stage decides ``x`` (continuous, bounded) subject to ``A_ub x <= b_ub + noise`` and
    ``A_eq x = b_eq``; the noise is the stage's uncertain coefficient and must enter the
    right-hand side, which is what makes SDDP's affine cuts valid.
    """

    name: str
    objective: np.ndarray
    bounds: tuple[tuple[float | None, float | None], ...]
    a_ub: np.ndarray
    b_ub: np.ndarray
    a_eq: np.ndarray | None = None
    b_eq: np.ndarray | None = None
    #: ``(n_inequalities, n_previous_variables)`` matrix coupling this stage to the previous
    #: decision: the inequalities become ``a_ub x_t + a_link x_{t-1} <= b_ub + noise``. It is applied
    #: to the *whole* previous decision vector, so any linear carried state (inventory as
    #: ``buys - sales``, say) can be expressed. Without a link the stages are statistically
    #: independent, the optimal value is just the sum of per-stage optima, and SDDP's cut machinery
    #: is pointless -- so its absence is a modelling statement, not an oversight.
    a_link: np.ndarray | None = None

    def __post_init__(self) -> None:
        objective = np.asarray(self.objective, dtype=float)
        a_ub = np.asarray(self.a_ub, dtype=float)
        b_ub = np.asarray(self.b_ub, dtype=float)
        if objective.ndim != 1 or objective.size == 0:
            raise SDDPError(f"Stage {self.name!r} needs a non-empty objective vector.")
        if a_ub.ndim != 2 or a_ub.shape[1] != objective.size:
            raise SDDPError(
                f"Stage {self.name!r} has an a_ub with the wrong shape.",
                context={"stage": self.name, "a_ub": list(a_ub.shape), "variables": int(objective.size)},
            )
        if b_ub.shape != (a_ub.shape[0],):
            raise SDDPError(f"Stage {self.name!r} has a b_ub whose length does not match a_ub.")
        if len(self.bounds) != objective.size:
            raise SDDPError(f"Stage {self.name!r} needs one bound pair per variable.")
        object.__setattr__(self, "objective", objective)
        object.__setattr__(self, "a_ub", a_ub)
        object.__setattr__(self, "b_ub", b_ub)
        if self.a_eq is not None:
            object.__setattr__(self, "a_eq", np.asarray(self.a_eq, dtype=float))
            object.__setattr__(self, "b_eq", np.asarray(self.b_eq, dtype=float))
        if self.a_link is not None:
            link = np.asarray(self.a_link, dtype=float)
            if link.ndim != 2 or link.shape[0] != a_ub.shape[0]:
                raise SDDPError(
                    f"Stage {self.name!r} has an a_link with the wrong row count.",
                    context={"stage": self.name, "a_link": list(link.shape), "rows": int(a_ub.shape[0])},
                )
            object.__setattr__(self, "a_link", link)

    @property
    def n_variables(self) -> int:
        return int(self.objective.size)

    def shifted(self, noise: float) -> StageProblem:
        """The same stage with its inequality right-hand side shifted by ``noise``."""
        return StageProblem(
            name=self.name,
            objective=self.objective,
            bounds=self.bounds,
            a_ub=self.a_ub,
            b_ub=self.b_ub + noise,
            a_eq=self.a_eq,
            b_eq=self.b_eq,
            a_link=self.a_link,
        )

    def digest(self) -> str:
        payload = {
            "name": self.name,
            "objective": [round(float(v), 12) for v in self.objective.tolist()],
            "bounds": [[None if b[0] is None else float(b[0]), None if b[1] is None else float(b[1])] for b in self.bounds],
            "a_ub": [[round(float(v), 12) for v in row] for row in self.a_ub.tolist()],
            "b_ub": [round(float(v), 12) for v in self.b_ub.tolist()],
            "a_eq": None if self.a_eq is None else [[round(float(v), 12) for v in row] for row in self.a_eq.tolist()],
            "b_eq": None if self.b_eq is None else [round(float(v), 12) for v in self.b_eq.tolist()],
        }
        return hashlib.sha256(
            b"omniforge-sddp-stage-v1|" + json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class Cut:
    """An affine lower bound on the future-cost function: ``theta >= intercept + slope @ x``."""

    stage: int
    intercept: float
    slope: np.ndarray

    def evaluate(self, x: np.ndarray) -> float:
        return float(self.intercept + self.slope @ x)


@dataclass(frozen=True, slots=True)
class ScenarioTree:
    """Stage-wise independent discrete uncertainty.

    ``values[stage][scenario]`` is the RHS shift for that scenario, and ``probabilities[stage]``
    holds the scenario probabilities. Stage 0 is the first stage and is typically deterministic
    (a single scenario), which is how a "here-and-now" decision is expressed.
    """

    values: tuple[tuple[float, ...], ...]
    probabilities: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(self.probabilities):
            raise SDDPError("The scenario tree needs one probability vector per stage.")
        if not self.values:
            raise SDDPError("The scenario tree needs at least one stage.")
        for index, (values, probabilities) in enumerate(zip(self.values, self.probabilities, strict=True)):
            if len(values) != len(probabilities):
                raise SDDPError(f"Stage {index} has {len(values)} scenarios but {len(probabilities)} probabilities.")
            if not values:
                raise SDDPError(f"Stage {index} has no scenarios.")
            if any(not np.isfinite(value) for value in values):
                raise SDDPError(f"Stage {index} has a non-finite scenario value.")
            if abs(sum(probabilities) - 1.0) > 1e-9:
                raise SDDPError(
                    f"Stage {index} probabilities sum to {sum(probabilities)}, not 1.",
                    context={"stage": index},
                )
            if any(p < 0.0 for p in probabilities):
                raise SDDPError(f"Stage {index} has a negative scenario probability.")

    @property
    def n_stages(self) -> int:
        return len(self.values)

    def expected_value(self, stage: int) -> float:
        return float(sum(p * v for v, p in zip(self.values[stage], self.probabilities[stage], strict=True)))


@dataclass(frozen=True, slots=True)
class PolicyStep:
    """The decision prescribed at one stage for the realised history."""

    stage: int
    values: tuple[float, ...]
    theta: float

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "values": list(self.values), "theta": self.theta}


@dataclass(frozen=True, slots=True)
class SDDPResult:
    """An SDDP run: a lower bound, a simulated upper bound, and a non-anticipative policy.

    ``lower_bound`` is the optimal value of the first-stage problem with the current cut set; it is
    a valid lower bound on the tree's optimum. ``simulated_cost`` is the mean cost of the forward
    policy over the sampled scenarios and is an *estimate* of the policy's value, not a bound: it
    can sit below the optimum by a sampling error, which is why ``standard_error`` is reported
    alongside it. ``gap`` is clamped at zero and is therefore a point estimate, not a proof.
    """

    lower_bound: float
    simulated_cost: float
    gap: float
    standard_error: float
    iterations: int
    converged: bool
    n_cuts: int
    first_stage: PolicyStep
    policy_digest: str
    tree_digest: str
    scenario_count: int

    @property
    def relative_gap(self) -> float:
        denominator = max(abs(self.simulated_cost), 1e-12)
        return self.gap / denominator

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower_bound": self.lower_bound,
            "simulated_cost": self.simulated_cost,
            "gap": self.gap,
            "standard_error": self.standard_error,
            "relative_gap": self.relative_gap,
            "iterations": self.iterations,
            "converged": self.converged,
            "n_cuts": self.n_cuts,
            "first_stage": self.first_stage.to_dict(),
            "policy_digest": self.policy_digest,
            "tree_digest": self.tree_digest,
            "scenario_count": self.scenario_count,
        }


def _stage_relaxation_bound(stage: StageProblem) -> float:
    """A valid lower bound on the stage's optimal cost, from its variable bounds alone.

    Ignoring the constraints cannot make a minimisation easier, so ``min c'x`` over the box is a
    lower bound on the true stage optimum. It is weak but *always finite and always valid*, which
    is exactly what the cut set needs before the first cut exists.

    Assuming ``theta >= 0`` instead would be wrong whenever costs are negative (a profit written as
    a negative cost), which is the common case in planning problems: it silently floors the bound at
    the first stage's own cost and the algorithm never recovers.
    """
    total = 0.0
    for coefficient, (lower, upper) in zip(stage.objective, stage.bounds, strict=True):
        if coefficient > 0:
            # Minimising a positive coefficient: the cheapest choice is the lower bound.
            if lower is None:
                return -math.inf
            total += coefficient * lower
        elif coefficient < 0:
            if upper is None:
                return -math.inf
            total += coefficient * upper
    return float(total)


#: How many standard errors below a valid bound the sampled upper-bound estimate may sit.
_GAP_GUARD_SIGMA = 4.0


class SDDPPlanner:
    """Stochastic dual dynamic programming over a linear, stage-wise independent scenario tree.

    Args:
        stages: One :class:`StageProblem` per stage, in order.
        tree: The scenario tree; ``tree.n_stages`` must equal ``len(stages)``.
        seed: RNG seed for the forward sampling. A run is a deterministic function of the seed.
        max_iterations: Forward/backward passes to perform.
        tolerance: Stop when ``simulated_cost - lower_bound`` is within this absolute tolerance.
        evaluation_paths: Independent paths averaged to estimate the upper bound each iteration. A
            *single* path's cost is not an upper bound on the optimal value -- one lucky scenario can
            beat the expectation -- so the mean over many paths is used instead.

    The planner maintains one cut set per stage, shared across scenarios (the standard SDDP cut
    sharing assumption). Because the value function is convex in the incoming state for a linear
    problem, the maximum of its supporting hyperplanes is a valid lower approximation — that is why
    the bound is a bound and not a guess.
    """

    def __init__(
        self,
        stages: Sequence[StageProblem],
        tree: ScenarioTree,
        *,
        seed: int = 0,
        max_iterations: int = 50,
        tolerance: float = 1e-6,
        evaluation_paths: int = 200,
    ) -> None:
        if not stages:
            raise SDDPError("SDDP needs at least one stage.")
        if len(stages) != tree.n_stages:
            raise SDDPError(
                "The scenario tree must have one stage per stage problem.",
                context={"stages": len(stages), "tree_stages": tree.n_stages},
            )
        if max_iterations < 1:
            raise SDDPError("max_iterations must be at least 1.")
        if tolerance < 0.0:
            raise SDDPError("tolerance must be non-negative.")
        if evaluation_paths < 1:
            raise SDDPError("evaluation_paths must be at least 1.")
        self.stages = tuple(stages)
        self.tree = tree
        self.seed = seed
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.evaluation_paths = evaluation_paths
        # cuts[stage] holds the cuts describing the cost-to-go *from* that stage onward.
        self.cuts: list[list[Cut]] = [[] for _ in self.stages]

    # -- public API ---------------------------------------------------------------------------

    def solve(self) -> SDDPResult:
        """Run forward/backward passes and return the bound, the policy, and their gap."""
        rng = np.random.default_rng(self.seed)
        best_lower = -math.inf
        iterations = 0
        converged = False
        simulated = math.inf
        standard_error = 0.0

        for iteration in range(1, self.max_iterations + 1):
            iterations = iteration
            # The first pass is a *sampling* step that seeds the cut generation: it records the
            # scenario-optimal decisions, and the backward pass uses their duals. The resulting
            # cut is a policy statement -- "theta >= support of the value function at these
            # states" -- and is not general, so the greedy trajectory is not itself a policy.
            trajectory, _single_path_cost = self._forward_pass(rng)
            self._backward_pass(trajectory)
            lower, first_stage = self._first_stage_bound()
            best_lower = max(best_lower, lower)
            simulated, standard_error = self._evaluate(rng)
            gap = simulated - best_lower
            # A valid lower bound can never exceed the true optimal value, and the simulated cost is
            # an unbiased estimate of the policy's expected cost, so the gap is non-negative in
            # expectation. But the estimate itself has sampling error, so the guard has to be stated
            # in standard errors: a mean of a few hundred paths routinely dips a couple of standard
            # errors below the bound without anything being wrong. Only a gap that is negative by
            # more than a few standard errors indicates the cut machinery is invalid.
            slack = max(_GAP_GUARD_SIGMA * standard_error, 1e-6 * max(1.0, abs(simulated)))
            if gap < -slack:
                raise SDDPError(
                    "SDDP produced a lower bound above the simulated policy cost by more than the "
                    "sampling error, which is impossible for a valid bound.",
                    suggestions=["Check that the cuts are being applied and that theta is bounded correctly."],
                    context={
                        "lower_bound": best_lower,
                        "simulated_cost": simulated,
                        "standard_error": standard_error,
                        "iteration": iteration,
                    },
                )
            if gap <= self.tolerance + 1e-9 * max(1.0, abs(simulated)):
                converged = True
                break

        lower, first_stage = self._first_stage_bound()
        # Report the gap as the conventional non-negative quantity. The sampled cost is an estimate
        # with a standard error of its own, so it may sit a hair below a valid bound; clamping keeps
        # the reported number interpretable without pretending the estimate is exact.
        gap = max(0.0, simulated - lower)
        policy_digest = hashlib.sha256(
            b"omniforge-sddp-policy-v1|"
            + json.dumps(
                [
                    {"stage": cut.stage, "intercept": round(cut.intercept, 12), "slope": [round(float(s), 12) for s in cut.slope]}
                    for stage in self.cuts
                    for cut in stage
                ],
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        logger.info(
            "sddp_solved",
            lower_bound=lower,
            simulated=simulated,
            iterations=iterations,
            converged=converged,
            cuts=sum(len(stage) for stage in self.cuts),
        )
        return SDDPResult(
            lower_bound=lower,
            simulated_cost=simulated,
            gap=gap,
            standard_error=standard_error,
            iterations=iterations,
            converged=converged,
            n_cuts=sum(len(stage) for stage in self.cuts),
            first_stage=first_stage,
            policy_digest=policy_digest,
            tree_digest=self._tree_digest(),
            scenario_count=int(sum(len(stage) for stage in self.tree.values)),
        )

    def policy(self, noise_sequence: Sequence[float]) -> tuple[PolicyStep, ...]:
        """Apply the learned policy to a realised noise sequence.

        This is non-anticipativity made executable. The decision at stage ``t`` is a function of the
        cuts at ``t`` and of the state carried from ``t-1`` -- never of ``noise_sequence[t:]`` or
        later. A test perturbs the future and asserts the past is unchanged.

        Args:
            noise_sequence: One realised noise value per *transition*, so length ``n_stages - 1``.
                Stage 0 is deterministic and takes no noise.
        """
        if len(noise_sequence) != len(self.stages) - 1:
            raise NonAnticipativeError(
                "A realised noise sequence needs exactly one value per transition.",
                context={"expected": len(self.stages) - 1, "got": len(noise_sequence)},
            )
        steps: list[PolicyStep] = []
        incoming: np.ndarray | None = None
        for stage_index in range(len(self.stages)):
            # Stage t is solved *before* its own noise is known; the noise on transition t only
            # affects stage t+1. Reading noise_sequence[t] here would be exactly the anticipation
            # this module forbids.
            noise = 0.0 if stage_index == 0 else float(noise_sequence[stage_index - 1])
            values, theta = self._solve_stage(stage_index, noise, incoming=incoming)
            steps.append(PolicyStep(stage=stage_index, values=tuple(float(v) for v in values), theta=theta))
            incoming = values
        return tuple(steps)

    def simulate(self, noise_paths: Sequence[Sequence[float]]) -> float:
        """Mean cost of the policy over supplied noise paths (an upper-bound estimate)."""
        if not noise_paths:
            raise SDDPError("simulate needs at least one noise path.")
        costs = [self.cost_of_path(path) for path in noise_paths]
        return float(np.mean(costs))

    def cost_of_path(self, noise_sequence: Sequence[float]) -> float:
        """Total cost of following the policy along one realised noise sequence."""
        steps = self.policy(noise_sequence)
        total = 0.0
        for stage_index, step in enumerate(steps):
            stage = self.stages[stage_index]
            if stage_index > 0:
                stage = stage.shifted(float(noise_sequence[stage_index - 1]))
            total += float(stage.objective @ np.asarray(step.values))
        return total

    # -- internals ----------------------------------------------------------------------------

    def _apply_link(self, stage_index: int, stage: StageProblem, b_ub: np.ndarray, previous: np.ndarray) -> np.ndarray:
        """Shift the stage right-hand side by the incoming decision through ``a_link``."""
        link = stage.a_link
        if link is None:
            return b_ub
        expected = self.stages[stage_index - 1].n_variables
        if link.shape[1] != expected:
            raise SDDPError(
                f"Stage {stage_index} has a_link of width {link.shape[1]}, but the previous stage has "
                f"{expected} variables.",
                context={"stage": stage_index, "a_link_width": int(link.shape[1]), "previous_width": expected},
            )
        return np.asarray(b_ub - link @ np.asarray(previous, dtype=float), dtype=float)

    def _theta_floor(self, stage_index: int) -> float:
        """Valid lower bound on the cost-to-go after ``stage_index``."""
        floor = 0.0
        for later in self.stages[stage_index + 1 :]:
            bound = _stage_relaxation_bound(later)
            if math.isinf(bound):
                # An unbounded later stage makes the cost-to-go unbounded below; returning -inf
                # leaves theta free, and the LP will report the infeasibility/unboundedness that
                # the formulation genuinely has rather than hiding it behind a fake floor.
                return -math.inf
            floor += bound
        return floor

    def _tree_digest(self) -> str:
        payload = {
            "stages": [stage.digest() for stage in self.stages],
            "values": [list(stage) for stage in self.tree.values],
            "probabilities": [list(stage) for stage in self.tree.probabilities],
            "seed": self.seed,
        }
        return hashlib.sha256(
            b"omniforge-sddp-tree-v1|" + json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def _solve_stage(
        self,
        stage_index: int,
        noise: float,
        *,
        incoming: np.ndarray | None = None,
        apply_cuts: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Solve one stage, returning ``(x_t, theta_t)``.

        The stage is ``min c'x + theta`` subject to ``A_ub x + A_link x_prev <= b + noise`` and
        ``theta >= intercept + slope'x`` for each cut already generated *at this stage*. ``theta`` is
        the optimal cost-to-go from the next stage onward, so it belongs to the stage that pays it.
        """
        stage = self.stages[stage_index].shifted(noise) if noise else self.stages[stage_index]
        n = stage.n_variables
        objective = np.concatenate([stage.objective, [1.0]])
        a_ub = np.hstack([stage.a_ub, np.zeros((stage.a_ub.shape[0], 1))])
        b_ub = stage.b_ub.copy()
        if stage.a_link is not None and incoming is not None and stage_index > 0:
            b_ub = self._apply_link(stage_index, stage, b_ub, incoming)
        active = self.cuts[stage_index] if apply_cuts else []
        if active:
            cut_rows = np.array([[*cut.slope.tolist(), -1.0] for cut in active], dtype=float)
            cut_rhs = np.array([-cut.intercept for cut in active], dtype=float)
            a_ub = np.vstack([a_ub, cut_rows])
            b_ub = np.concatenate([b_ub, cut_rhs])
        a_eq = None
        if stage.a_eq is not None:
            a_eq = np.hstack([stage.a_eq, np.zeros((stage.a_eq.shape[0], 1))])
        # theta must be bounded below before the first cut exists. The floor is the box relaxation of
        # all later stages, which is a valid lower bound on any realisable cost-to-go.
        bounds = [*stage.bounds, (self._theta_floor(stage_index), None)]
        result = linprog(
            c=objective, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=stage.b_eq, bounds=bounds, method="highs",
        )
        if not result.success:
            raise SDDPError(
                f"Stage {stage_index} could not be solved: {result.message}",
                suggestions=["Check that the stage constraints admit a feasible decision."],
                context={"stage": stage_index, "noise": noise},
            )
        values = np.asarray(result.x, dtype=float)
        return values[:n], float(values[n])

    def _stage_duals(
        self, stage_index: int, noise: float, *, incoming: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Solve one stage and return ``(x, theta, value, inequality duals)``."""
        stage = self.stages[stage_index].shifted(noise) if noise else self.stages[stage_index]
        n = stage.n_variables
        objective = np.concatenate([stage.objective, [1.0]])
        a_ub = np.hstack([stage.a_ub, np.zeros((stage.a_ub.shape[0], 1))])
        b_ub = stage.b_ub.copy()
        if stage.a_link is not None and incoming is not None and stage_index > 0:
            b_ub = self._apply_link(stage_index, stage, b_ub, incoming)
        active = self.cuts[stage_index]
        if active:
            a_ub = np.vstack([a_ub, np.array([[*cut.slope.tolist(), -1.0] for cut in active], dtype=float)])
            b_ub = np.concatenate([b_ub, np.array([-cut.intercept for cut in active], dtype=float)])
        a_eq = None if stage.a_eq is None else np.hstack([stage.a_eq, np.zeros((stage.a_eq.shape[0], 1))])
        bounds = [*stage.bounds, (self._theta_floor(stage_index), None)]
        result = linprog(
            c=objective, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=stage.b_eq, bounds=bounds, method="highs",
        )
        if not result.success:  # pragma: no cover - the forward pass already solved this stage
            raise SDDPError(f"Stage {stage_index} duals are unavailable: {result.message}")
        values = np.asarray(result.x, dtype=float)
        duals = np.asarray(result.ineqlin.marginals, dtype=float)
        return values[:n], float(values[n]), float(result.fun), duals[: stage.a_ub.shape[0]]

    def _forward_pass(self, rng: np.random.Generator) -> tuple[list[np.ndarray], float]:
        """Sample one scenario and follow the current policy, accumulating cost."""
        trajectory: list[np.ndarray] = []
        total = 0.0
        incoming: np.ndarray | None = None
        for stage_index in range(len(self.stages)):
            noise = 0.0 if stage_index == 0 else self._sample_noise(rng, stage_index)
            values, _theta = self._solve_stage(stage_index, noise, incoming=incoming)
            trajectory.append(values)
            stage = self.stages[stage_index].shifted(noise) if noise else self.stages[stage_index]
            total += float(stage.objective @ values)
            incoming = values
        return trajectory, total

    def _evaluate(self, rng: np.random.Generator) -> tuple[float, float]:
        """Mean policy cost over independent sampled paths, and the standard error of that mean.

        The mean is an *estimate* of the policy's expected cost, and it is the standard error -- not
        an arbitrary epsilon -- that says how much the estimate may sit below a valid bound.
        """
        costs = np.array([self._forward_pass(rng)[1] for _ in range(self.evaluation_paths)], dtype=float)
        mean = float(costs.mean())
        if costs.size < 2 or not np.all(np.isfinite(costs)):
            return mean, 0.0
        return mean, float(costs.std(ddof=1) / np.sqrt(costs.size))

    def _sample_noise(self, rng: np.random.Generator, stage_index: int) -> float:
        values = self.tree.values[stage_index]
        probabilities = self.tree.probabilities[stage_index]
        index = int(rng.choice(len(values), p=probabilities))
        return float(values[index])

    def _backward_pass(self, trajectory: Sequence[np.ndarray]) -> None:
        """Build one cut per stage from the expected cost-to-go across next-stage scenarios.

        For each scenario at stage ``t+1`` the stage LP is solved with ``x_t`` fixed, yielding a
        value ``Q_s`` and dual prices ``pi_s`` on that stage's inequalities. Because the right-hand
        side moves affinely in ``x_t`` through ``A_link``, the affine lower bound is
        ``theta_t >= Q_s + (A_link' pi_s)'(x' - x_t)``. The *expected* cut averages the slopes and
        the constants separately; averaging the dual prices before forming the cut is what keeps the
        aggregated inequality a valid lower bound rather than a convex combination of bounds that
        does not support the value function at any single point.

        When a stage has no ``a_link`` its decision cannot react to the incoming state, so the
        cost-to-go is genuinely flat and the cut records that rather than inventing a slope.
        """
        for stage_index in range(len(self.stages) - 2, -1, -1):
            state = np.asarray(trajectory[stage_index], dtype=float)
            future = self.stages[stage_index + 1]
            if future.a_link is None:
                constant = self._future_value_at(stage_index + 1, state)
                self.cuts[stage_index].append(
                    Cut(stage=stage_index, intercept=constant, slope=np.zeros_like(state))
                )
                continue
            expected_slope = np.zeros(future.a_link.shape[1], dtype=float)
            expected_value = 0.0
            for noise, probability in zip(
                self.tree.values[stage_index + 1], self.tree.probabilities[stage_index + 1], strict=True
            ):
                _x_next, _theta_next, value, duals = self._stage_duals(
                    stage_index + 1, float(noise), incoming=state,
                )
                # scipy's ineqlin.marginals are d(value)/d(b_ub). The link enters as
                # b(x) = b_ub - A_link x, so d(value)/dx = -A_link' pi. Getting this sign wrong
                # yields a cut that does not support the value function and an over-tight bound,
                # which the validity guard below then catches.
                expected_slope += probability * (-(future.a_link.T @ duals))
                expected_value += probability * value
            # The cut lives at stage_index and is a function of that stage's full decision vector,
            # so the state-space slope is embedded back into the wider decision space (zeros on the
            # components that do not carry over).
            intercept = expected_value - float(expected_slope @ state)
            self.cuts[stage_index].append(
                Cut(stage=stage_index, intercept=float(intercept), slope=np.asarray(expected_slope, dtype=float))
            )

    def _future_value_at(self, stage_index: int, state: np.ndarray) -> float:
        """Recursive value of stages ``stage_index..end`` with the incoming decision ``state``."""
        total = 0.0
        incoming: np.ndarray = np.asarray(state, dtype=float)
        for index in range(stage_index, len(self.stages)):
            subtotal = 0.0
            for noise, probability in zip(
                self.tree.values[index], self.tree.probabilities[index], strict=True
            ):
                values, theta = self._solve_stage(index, float(noise), incoming=incoming)
                stage = self.stages[index].shifted(float(noise))
                subtotal += probability * (float(stage.objective @ values) + theta)
            total += subtotal
            incoming = np.zeros(self.stages[index].n_variables)
        return float(total)

    def _first_stage_bound(self) -> tuple[float, PolicyStep]:
        values, theta = self._solve_stage(0, 0.0)
        total = float(self.stages[0].objective @ values + theta)
        return total, PolicyStep(stage=0, values=tuple(float(v) for v in values), theta=theta)


@dataclass(frozen=True, slots=True)
class ExtensiveFormSolution:
    """Exact optimum of a discretised multistage problem, solved as one LP."""

    objective: float
    first_stage: tuple[float, ...]
    n_scenarios: int
    method: str = "extensive_form_lp"

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "first_stage": list(self.first_stage),
            "n_scenarios": self.n_scenarios,
            "method": self.method,
        }


def solve_extensive_form(
    stages: Sequence[StageProblem], tree: ScenarioTree,
) -> ExtensiveFormSolution:
    """Solve the deterministic equivalent exactly as a single LP.

    Only intended for *small* trees: the LP has one decision block per (stage, node), so the number
    of variables grows as the product of the scenario counts. Its purpose here is to provide an
    independent oracle for :class:`SDDPPlanner`, not to be a production solver.
    """
    if not stages or len(stages) != tree.n_stages:
        raise SDDPError("solve_extensive_form needs one stage problem per tree stage.")
    # Enumerate every root-to-leaf path and its probability.
    paths: list[tuple[tuple[int, ...], float]] = [((), 1.0)]
    for stage_index in range(tree.n_stages):
        expanded: list[tuple[tuple[int, ...], float]] = []
        for prefix, probability in paths:
            for scenario_index, scenario_probability in enumerate(tree.probabilities[stage_index]):
                expanded.append(((*prefix, scenario_index), probability * scenario_probability))
        paths = expanded

    # Variables: for each path, the decision at every stage (stage 0 is duplicated per path but
    # constrained equal, which enforces non-anticipativity of the here-and-now decision).
    n_vars_per_stage = [stage.n_variables for stage in stages]
    total_per_path = sum(n_vars_per_stage)
    n_vars = total_per_path * len(paths)

    def _index(path_position: int, stage_index: int) -> int:
        offset = sum(n_vars_per_stage[:stage_index])
        return path_position * total_per_path + offset

    objective = np.zeros(n_vars)
    a_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    a_eq: list[np.ndarray] = []
    b_eq: list[float] = []
    bounds: list[tuple[float | None, float | None]] = []

    for path_position, (path, probability) in enumerate(paths):
        for stage_index, stage in enumerate(stages):
            start = _index(path_position, stage_index)
            objective[start : start + stage.n_variables] += probability * stage.objective
            for row_index in range(stage.a_ub.shape[0]):
                row = np.zeros(n_vars)
                row[start : start + stage.n_variables] = stage.a_ub[row_index]
                if stage.a_link is not None and stage_index > 0:
                    previous_start = _index(path_position, stage_index - 1)
                    previous_width = n_vars_per_stage[stage_index - 1]
                    row[previous_start : previous_start + previous_width] = stage.a_link[row_index]
                a_ub.append(row)
                noise = tree.values[stage_index][path[stage_index]] if stage_index > 0 else 0.0
                b_ub.append(float(stage.b_ub[row_index] + noise))
            if stage.a_eq is not None and stage.b_eq is not None:
                for row_index in range(stage.a_eq.shape[0]):
                    row = np.zeros(n_vars)
                    row[start : start + stage.n_variables] = stage.a_eq[row_index]
                    a_eq.append(row)
                    b_eq.append(float(stage.b_eq[row_index]))
            bounds.extend(stage.bounds)

    # Non-anticipativity: every path shares the stage-0 decision.
    first = stages[0].n_variables
    for path_position in range(1, len(paths)):
        for variable in range(first):
            row = np.zeros(n_vars)
            row[_index(0, 0) + variable] = 1.0
            row[_index(path_position, 0) + variable] = -1.0
            a_eq.append(row)
            b_eq.append(0.0)

    result = linprog(
        c=objective,
        A_ub=np.vstack(a_ub) if a_ub else None,
        b_ub=np.asarray(b_ub) if b_ub else None,
        A_eq=np.vstack(a_eq) if a_eq else None,
        b_eq=np.asarray(b_eq) if b_eq else None,
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise SDDPError(
            f"The extensive form could not be solved: {result.message}",
            suggestions=["Reduce the tree size or check stage feasibility."],
        )
    solution = np.asarray(result.x, dtype=float)
    return ExtensiveFormSolution(
        objective=float(result.fun),
        first_stage=tuple(float(value) for value in solution[_index(0, 0) : _index(0, 0) + first]),
        n_scenarios=len(paths),
    )


def to_optimization_result(result: PredictThenOptimizeResult) -> OptimizationResult:
    """Render a predict-then-optimize result in the repository's standard result envelope."""
    return OptimizationResult(
        problem_type="predict_then_optimize",
        status="optimal" if result.feasible else "infeasible_check_failed",
        optimal=result.feasible,
        objective_value=result.objective,
        solution=list(result.solution),
        solver=result.method,
        details={
            "mode": result.mode.value,
            "price_of_robustness": result.price_of_robustness,
            "uncertainty": dict(sorted(result.uncertainty.items())),
        },
    )


__all__ = [
    "Cut",
    "ExtensiveFormSolution",
    "NonAnticipativeError",
    "PolicyStep",
    "PredictOptimizeError",
    "PredictThenOptimizeResult",
    "PredictorUncertainty",
    "RobustnessMode",
    "SDDPError",
    "SDDPPlanner",
    "SDDPResult",
    "ScenarioTree",
    "StageProblem",
    "predict_then_optimize",
    "solve_extensive_form",
    "to_optimization_result",
]
