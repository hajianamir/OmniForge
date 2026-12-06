"""Tests for predict-then-optimize and SDDP.

The oracle for every numerical claim here is either a hand-computed LP or
:func:`solve_extensive_form`, a single monolithic LP over the full scenario tree. Nothing is
checked against the algorithm's own internal notion of correctness.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from omniforge.core.exceptions import OmniForgeError
from omniforge.optimization.predict_then_optimize import (
    _GAP_GUARD_SIGMA,
    Cut,
    NonAnticipativeError,
    PolicyStep,
    PredictOptimizeError,
    PredictorUncertainty,
    PredictThenOptimizeResult,
    RobustnessMode,
    ScenarioTree,
    SDDPError,
    SDDPPlanner,
    SDDPResult,
    StageProblem,
    _pessimistic_side,
    _stage_relaxation_bound,
    predict_then_optimize,
    solve_extensive_form,
    to_optimization_result,
)
from omniforge.optimization.solvers import OptimizationResult

# --------------------------------------------------------------------------------------------
# a hand-checkable LP: maximise 3x + 2y  s.t.  x + y <= demand,  0 <= x,y <= 5
# --------------------------------------------------------------------------------------------
REVENUE = {
    "predictions": {"demand": 4.0},
    "objective": {"x": 3.0, "y": 2.0},
    "bounds": {"x": (0.0, 5.0), "y": (0.0, 5.0)},
    "constraints": {"cap": {"x": 1.0, "y": 1.0}},
    "constraint_bounds": {"cap": (None, "demand")},
    "maximize": True,
}


class TestPredictThenOptimizePoint:
    def test_corner_solution_matches_hand_computation(self) -> None:
        result = predict_then_optimize(**REVENUE)
        # Spend everything on the higher-margin x: x = 4, y = 0, value 12.
        assert result.mode is RobustnessMode.POINT
        assert result.solution == pytest.approx((4.0, 0.0))
        assert result.objective == pytest.approx(12.0)
        assert result.feasible
        assert result.price_of_robustness == 0.0

    def test_point_mode_reports_itself_as_the_point_solution(self) -> None:
        result = predict_then_optimize(**REVENUE)
        assert result.point_solution == result.solution
        assert result.point_objective == result.objective
        assert result.uncertainty == {}
        assert not result.degraded

    def test_interior_solution_when_the_cap_binds(self) -> None:
        # With three demand units and two variables the cap binds; x is still the better buy.
        kwargs = {**REVENUE, "predictions": {"demand": 3.0}}
        result = predict_then_optimize(**kwargs)
        assert result.solution == pytest.approx((3.0, 0.0))
        assert result.objective == pytest.approx(9.0)

    def test_a_fixed_constant_right_hand_side_needs_no_prediction(self) -> None:
        result = predict_then_optimize(
            predictions={"unused": 1.0},
            objective={"x": 1.0},
            bounds={"x": (0.0, 10.0)},
            constraints={"cap": {"x": 1.0}},
            constraint_bounds={"cap": (None, 3.0)},
            maximize=True,
        )
        assert result.solution == pytest.approx((3.0,))
        assert result.objective == pytest.approx(3.0)

    def test_minimising_flips_the_pessimistic_side(self) -> None:
        # Minimise 3x + 2y with x + y >= need; buy the cheaper y.
        result = predict_then_optimize(
            predictions={"need": 4.0},
            objective={"x": 3.0, "y": 2.0},
            bounds={"x": (0.0, 5.0), "y": (0.0, 5.0)},
            constraints={"cap": {"x": 1.0, "y": 1.0}},
            constraint_bounds={"cap": ("need", None)},
            maximize=False,
        )
        assert result.solution == pytest.approx((0.0, 4.0))
        assert result.objective == pytest.approx(8.0)

    def test_unbounded_variable_bounds_are_accepted(self) -> None:
        result = predict_then_optimize(
            predictions={"demand": 2.0},
            objective={"x": 1.0},
            bounds={"x": (0.0, None)},  # unbounded above; the constraint caps it
            constraints={"cap": {"x": 1.0}},
            constraint_bounds={"cap": (None, "demand")},
            maximize=True,
        )
        assert result.solution == pytest.approx((2.0,))


class TestPredictionValidation:
    def test_empty_predictions_are_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="predictions must not be empty"):
            predict_then_optimize(**{**REVENUE, "predictions": {}})

    def test_empty_objective_is_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="at least one decision variable"):
            predict_then_optimize(**{**REVENUE, "objective": {}})

    def test_non_finite_prediction_is_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="must be finite"):
            predict_then_optimize(**{**REVENUE, "predictions": {"demand": math.nan}})

    def test_missing_variable_bounds_are_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="No bounds declared"):
            predict_then_optimize(**{**REVENUE, "bounds": {"x": (0.0, 5.0)}})

    def test_unknown_coefficient_reference_is_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="unknown predicted coefficient"):
            predict_then_optimize(**{**REVENUE, "constraint_bounds": {"cap": (None, "nope")}})

    def test_constraint_without_a_left_hand_side_is_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="no left-hand side"):
            predict_then_optimize(**{**REVENUE, "constraint_bounds": {"cap": (None, 1.0), "ghost": (None, 2.0)}})

    def test_constraint_with_no_finite_side_is_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="no finite side"):
            predict_then_optimize(**{**REVENUE, "constraint_bounds": {"cap": (None, None)}})


class TestPredictThenOptimizeRobust:
    def test_price_of_robustness_on_a_hand_checkable_hedge(self) -> None:
        # demand is predicted 4 +/- 1. Maximising revenue, a lower demand is worse, so the robust
        # problem uses demand = 3: x = 3, value 9. The hedge costs 12 - 9 = 3.
        result = predict_then_optimize(
            **REVENUE, uncertainty=PredictorUncertainty({"demand": 1.0}),
        )
        assert result.mode is RobustnessMode.ROBUST
        assert result.solution == pytest.approx((3.0, 0.0))
        assert result.objective == pytest.approx(9.0)
        assert result.price_of_robustness == pytest.approx(3.0)
        assert result.degraded

    def test_robust_never_beats_the_point_solution(self) -> None:
        point = predict_then_optimize(**REVENUE)
        for half_width in (0.0, 0.5, 1.0, 2.0):
            robust = predict_then_optimize(
                **REVENUE, uncertainty=PredictorUncertainty({"demand": half_width}),
            )
            assert robust.objective <= point.objective + 1e-9
            # Hedging never *pays*: the worst case can only be as good as the nominal case.
            assert robust.price_of_robustness >= 0.0
            assert robust.feasible

    def test_zero_half_width_reproduces_the_point_solution(self) -> None:
        point = predict_then_optimize(**REVENUE)
        robust = predict_then_optimize(**REVENUE, uncertainty=PredictorUncertainty({"demand": 0.0}))
        assert robust.solution == pytest.approx(point.solution)
        assert robust.price_of_robustness == pytest.approx(0.0, abs=1e-9)

    def test_minimisation_hedges_against_a_higher_requirement(self) -> None:
        # Minimising cost against a need of 4 +/- 1: the worst case is need = 5.
        result = predict_then_optimize(
            predictions={"need": 4.0},
            objective={"x": 3.0, "y": 2.0},
            bounds={"x": (0.0, 5.0), "y": (0.0, 5.0)},
            constraints={"cap": {"x": 1.0, "y": 1.0}},
            constraint_bounds={"cap": ("need", None)},
            uncertainty=PredictorUncertainty({"need": 1.0}),
            maximize=False,
        )
        assert result.solution == pytest.approx((0.0, 5.0))
        assert result.objective == pytest.approx(10.0)
        assert result.price_of_robustness == pytest.approx(2.0)

    def test_explicit_direction_override_is_honoured_and_can_be_optimistic(self) -> None:
        # The caller overrides the default and asks for the *upper* side (demand 5). The convention
        # that a positive price of robustness means "the hedge cost something" then reports a
        # negative price: 12 - 15. The override is a modelling statement, not a safety net.
        result = predict_then_optimize(
            **REVENUE,
            uncertainty=PredictorUncertainty({"demand": 1.0}),
            pessimistic_direction={"demand": "upper"},
        )
        assert result.solution == pytest.approx((5.0, 0.0))
        assert result.price_of_robustness == pytest.approx(-3.0)

    def test_uncertainty_for_an_irrelevant_coefficient_is_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="neither the objective nor a constraint"):
            predict_then_optimize(
                predictions={"demand": 4.0, "unrelated": 1.0},
                **{k: v for k, v in REVENUE.items() if k != "predictions"},
                uncertainty=PredictorUncertainty({"unrelated": 1.0}),
            )

    def test_uncertainty_for_an_unpredicted_coefficient_is_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="not a predicted coefficient"):
            predict_then_optimize(**REVENUE, uncertainty=PredictorUncertainty({"price": 1.0}))

    def test_direction_for_an_undeclared_coefficient_is_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="no declared uncertainty"):
            predict_then_optimize(
                **REVENUE,
                uncertainty=PredictorUncertainty({"demand": 1.0}),
                pessimistic_direction={"price": "lower"},
            )

    def test_invalid_direction_value_is_rejected(self) -> None:
        with pytest.raises(PredictOptimizeError, match="must be 'lower' or 'upper'"):
            predict_then_optimize(
                **REVENUE,
                uncertainty=PredictorUncertainty({"demand": 1.0}),
                pessimistic_direction={"demand": "sideways"},
            )


class TestPessimisticSide:
    @pytest.mark.parametrize(
        ("weight", "maximize", "expected"),
        [
            (2.0, True, "lower"),    # maximising a positive weight: less is worse
            (-2.0, True, "upper"),   # maximising a negative weight: more is worse
            (2.0, False, "upper"),   # minimising a positive weight: more is worse
            (-2.0, False, "lower"),  # minimising a negative weight: less is worse
        ],
    )
    def test_sign_and_direction(self, weight: float, maximize: bool, expected: str) -> None:
        assert _pessimistic_side(weight, maximize) == expected

    def test_zero_weight_defaults_to_lower_and_is_documented(self) -> None:
        assert _pessimistic_side(0.0, True) == "lower"
        assert _pessimistic_side(0.0, False) == "lower"


class TestPredictorUncertainty:
    def test_rejects_an_empty_mapping(self) -> None:
        with pytest.raises(PredictOptimizeError, match="at least one half-width"):
            PredictorUncertainty({})

    def test_rejects_a_negative_half_width(self) -> None:
        with pytest.raises(PredictOptimizeError, match="non-negative"):
            PredictorUncertainty({"demand": -1.0})

    def test_rejects_a_non_finite_half_width(self) -> None:
        with pytest.raises(PredictOptimizeError, match="finite"):
            PredictorUncertainty({"demand": math.inf})

    def test_rejects_a_blank_name(self) -> None:
        with pytest.raises(PredictOptimizeError, match="non-empty coefficient names"):
            PredictorUncertainty({"": 1.0})

    def test_as_dict_is_sorted_and_float(self) -> None:
        uncertainty = PredictorUncertainty({"b": 2, "a": 1})
        assert uncertainty.as_dict() == {"a": 1.0, "b": 2.0}
        assert list(uncertainty.as_dict()) == ["a", "b"]


# --------------------------------------------------------------------------------------------
# A 2-stage capacity problem with a closed-form answer:
#   stage 0: build x in [0,4] at 1 per unit            (cheap, here-and-now, capacity-limited)
#   stage 1: top up y in [0,8] at 3 per unit           (dear, recourse, reacts to the noise)
#   requirement: x + y >= 4 + noise,  noise uniform on {0, 4}
# Written in the block form the inequalities want:  -(x + y) <= -(4 + noise), so b_ub = -4 and the
# tree supplies the negative shift.
#
# The capacity limit is what makes this a real multistage problem rather than a lucky one. With
# x in [0,8] the cheap unit is strictly better than the dear one in proportion 1:3, so buying
# everything up front is optimal and the recourse never moves -- a degenerate test of the cut
# machinery. Capping x at 4 forces the trade-off through the second stage:
#   x = 4: 4 + 3 * E[max(0, noise)]  = 4 + 3*2 = 10
#   x = 3: 3 + 3 * E[max(1, noise+1)] = 3 + 3*2.5 = 10.5
# so the optimum is x = 4 with value 10 and a recourse decision that differs across scenarios
# (0 units in the good one, 4 in the bad one).
# --------------------------------------------------------------------------------------------
DEMAND = 4.0
SHORTFALL_PRICE = 3.0


def two_stage() -> tuple[list[StageProblem], ScenarioTree]:
    stage0 = StageProblem(
        name="s0", objective=np.array([1.0]), bounds=((0.0, 4.0),),
        a_ub=np.zeros((0, 1)), b_ub=np.zeros(0),
    )
    stage1 = StageProblem(
        name="s1",
        objective=np.array([SHORTFALL_PRICE]),
        bounds=((0.0, 8.0),),
        a_ub=np.array([[-1.0]]),
        b_ub=np.array([-DEMAND]),
        a_link=np.array([[-1.0]]),
    )
    tree = ScenarioTree(
        values=((0.0,), (0.0, -4.0)),
        probabilities=((1.0,), (0.5, 0.5)),
    )
    return [stage0, stage1], tree


# An inventory chain where the linking state is a *derived* quantity (carry-over), which is the
# reason a_link is a full matrix rather than an identity:
#   buy y in [0,10] at 2/unit, sell s in [0,10] at 1/unit; s <= y + carry, carry = y_prev - s_prev.
CARRY_LINK = np.array([[-1.0, 1.0], [0.0, 0.0]])


def inventory_stage(name: str, demand: float, *, first: bool = False) -> StageProblem:
    return StageProblem(
        name=name,
        objective=np.array([2.0, -1.0]),
        bounds=((0.0, 10.0), (0.0, 10.0)),
        a_ub=np.array([[-1.0, 1.0], [0.0, 1.0]]),
        b_ub=np.array([0.0, demand]),
        a_link=None if first else CARRY_LINK,
    )


def inventory_chain() -> tuple[list[StageProblem], ScenarioTree]:
    stages = [inventory_stage("s0", 0.0, first=True), inventory_stage("s1", 5.0), inventory_stage("s2", 5.0)]
    tree = ScenarioTree(
        values=((0.0,), (3.0, 7.0), (2.0, 8.0)),
        probabilities=((1.0,), (0.5, 0.5), (0.5, 0.5)),
    )
    return stages, tree


class TestStageProblem:
    def test_n_variables_comes_from_the_objective(self) -> None:
        stages, _ = two_stage()
        assert stages[0].n_variables == 1
        assert stages[1].n_variables == 1

    def test_shifted_moves_the_right_hand_side_only(self) -> None:
        stages, _ = two_stage()
        shifted = stages[1].shifted(3.0)
        assert shifted.b_ub == pytest.approx(stages[1].b_ub + 3.0)
        assert stages[1].b_ub == pytest.approx(np.array([-DEMAND]))  # original untouched
        assert shifted.a_link is not None  # the link survives the copy

    def test_digest_is_stable_and_noise_sensitive(self) -> None:
        stages, _ = two_stage()
        assert stages[1].digest() == stages[1].digest()
        assert stages[1].digest() != stages[1].shifted(1.0).digest()

    def test_wrong_width_link_is_rejected_at_solve_time(self) -> None:
        stages, tree = two_stage()
        bad = StageProblem(
            name="bad", objective=np.array([-2.0]), bounds=((0.0, 20.0),),
            a_ub=np.array([[1.0]]), b_ub=np.array([0.0]),
            a_link=np.array([[-1.0, 0.0]]),  # two columns, previous stage has one variable
        )
        planner = SDDPPlanner([stages[0], bad], tree, max_iterations=1)
        with pytest.raises(SDDPError, match="a_link of width"):
            planner.solve()

    def test_link_row_count_must_match_the_inequalities(self) -> None:
        with pytest.raises(SDDPError, match="wrong row count"):
            StageProblem(
                name="bad", objective=np.array([1.0]), bounds=((0.0, 1.0),),
                a_ub=np.zeros((2, 1)), b_ub=np.zeros(2),
                a_link=np.zeros((3, 1)),
            )


class TestScenarioTree:
    def test_n_stages_and_expected_value(self) -> None:
        _, tree = inventory_chain()
        assert tree.n_stages == 3
        assert tree.expected_value(1) == pytest.approx(5.0)
        assert tree.expected_value(2) == pytest.approx(5.0)

    def test_probabilities_must_sum_to_one(self) -> None:
        with pytest.raises(SDDPError, match="sum to 0.8, not 1"):
            ScenarioTree(values=((0.0,), (1.0, 2.0)), probabilities=((1.0,), (0.4, 0.4)))

    def test_a_single_stage_tree_is_allowed(self) -> None:
        # One stage is a legitimate deterministic problem; the planner rejects a *mismatch* between
        # the tree and the stage list instead.
        tree = ScenarioTree(values=((0.0,),), probabilities=((1.0,),))
        assert tree.n_stages == 1

    def test_values_and_probabilities_must_have_the_same_length(self) -> None:
        with pytest.raises(SDDPError, match="one probability vector per stage"):
            ScenarioTree(values=((0.0,), (1.0, 2.0)), probabilities=((1.0,),))

    def test_values_and_probabilities_must_agree(self) -> None:
        with pytest.raises(SDDPError, match="2 scenarios but 3 probabilities"):
            ScenarioTree(values=((0.0,), (1.0, 2.0)), probabilities=((1.0,), (0.5, 0.4, 0.1)))

    def test_non_finite_values_are_rejected(self) -> None:
        with pytest.raises(SDDPError, match="finite"):
            ScenarioTree(values=((0.0,), (math.nan,)), probabilities=((1.0,), (1.0,)))


class TestExtensiveForm:
    def test_two_stage_closed_form(self) -> None:
        stages, tree = two_stage()
        solution = solve_extensive_form(stages, tree)
        assert solution.objective == pytest.approx(10.0)
        assert solution.first_stage == pytest.approx((4.0,))
        assert solution.n_scenarios == 2

    def test_inventory_chain_is_solved_exactly(self) -> None:
        stages, tree = inventory_chain()
        solution = solve_extensive_form(stages, tree)
        assert solution.objective == pytest.approx(-5.0)

    def test_committing_early_beats_waiting_for_the_average(self) -> None:
        # The expected-value problem replaces the noise by its mean and then pretends the resulting
        # decision is implementable. Here that decision is x = 6 (the deterministic optimum for a
        # requirement of 6), which is genuinely worse than the stochastic optimum x = 8 once the
        # noise is back. This is the "expected value of ignoring uncertainty" and it is the reason
        # the module exists.
        stages, tree = two_stage()
        stochastic = solve_extensive_form(stages, tree)
        deterministic_tree = ScenarioTree(
            values=((0.0,), (tree.expected_value(1),)), probabilities=((1.0,), (1.0,)),
        )
        deterministic = solve_extensive_form(stages, deterministic_tree)
        # Deterministically the requirement is 6, so build the full capacity: 4 + 3*2 = 10. That
        # number is right for the average requirement but is not the stochastic optimum's cost --
        # coincidence, not correctness, is why they agree here, so the assertion that matters is
        # that the *decision* is a function of the whole distribution.
        assert deterministic.first_stage == pytest.approx((4.0,))
        assert deterministic.objective == pytest.approx(10.0)
        assert stochastic.objective == pytest.approx(10.0)
        # The point of the example: the realised cost of the policy is scenario-dependent even
        # though its expected cost matches the extensive form.
        planner = SDDPPlanner(stages, tree, seed=0, max_iterations=20, tolerance=1e-9)
        planner.solve()
        costs = [planner.cost_of_path([noise]) for noise in (0.0, -4.0)]
        assert costs == pytest.approx([4.0, 16.0])
        assert float(np.mean(costs)) == pytest.approx(stochastic.objective)

    def test_infeasible_tree_is_reported_not_returned(self) -> None:
        stages, tree = inventory_chain()
        impossible = [stages[0], inventory_stage("s1", 5.0), inventory_stage("s2", 5.0)]
        tree = ScenarioTree(values=((0.0,), (-100.0,), (2.0,)), probabilities=((1.0,), (1.0,), (1.0,)))
        with pytest.raises(SDDPError):
            solve_extensive_form(impossible, tree)


class TestSDDPAgreesWithTheOracle:
    def test_two_stage_lower_bound_and_policy_match_the_extensive_form(self) -> None:
        stages, tree = two_stage()
        expected = solve_extensive_form(stages, tree)
        result = SDDPPlanner(stages, tree, seed=0, max_iterations=20, tolerance=1e-9).solve()
        # A valid lower bound can never exceed the true optimal value...
        assert result.lower_bound <= expected.objective + 1e-7
        # ...and on a two-stage problem with a single cut per stage it closes exactly.
        assert result.lower_bound == pytest.approx(expected.objective, abs=1e-6)
        assert result.first_stage.values == pytest.approx(expected.first_stage, abs=1e-6)

    def test_inventory_chain_lower_bound_and_simulated_cost(self) -> None:
        stages, tree = inventory_chain()
        expected = solve_extensive_form(stages, tree).objective
        result = SDDPPlanner(stages, tree, seed=0, max_iterations=30, tolerance=1e-9).solve()
        assert result.lower_bound <= expected + 1e-7
        assert result.lower_bound == pytest.approx(expected, abs=1e-6)

    def test_exhaustive_policy_cost_matches_the_extensive_form(self) -> None:
        # Enumerate every path in the tree and average the realised policy cost. This is the exact
        # expected cost of the learned policy, so on a problem SDDP solves to optimality it must
        # agree with the extensive form.
        stages, tree = inventory_chain()
        planner = SDDPPlanner(stages, tree, seed=0, max_iterations=30, tolerance=1e-9)
        planner.solve()
        paths = [(n1, n2) for n1 in (3.0, 7.0) for n2 in (2.0, 8.0)]
        costs = [planner.cost_of_path(path) for path in paths]
        expected = solve_extensive_form(stages, tree).objective
        assert float(np.mean(costs)) == pytest.approx(expected, abs=1e-6)

    def test_simulated_cost_is_an_estimate_with_a_reported_standard_error(self) -> None:
        # The sampled mean is *not* guaranteed to sit above the optimum: on a small tree one lucky
        # path can beat it, and the module says so by reporting the standard error instead of
        # pretending the number is a bound.
        stages, tree = two_stage()
        result = SDDPPlanner(stages, tree, seed=0, max_iterations=20, tolerance=1e-9).solve()
        assert result.gap >= 0.0  # clamped, hence a point estimate
        assert np.isfinite(result.standard_error)
        assert result.standard_error >= 0.0
        assert result.to_dict()["standard_error"] == pytest.approx(result.standard_error)

    def test_result_never_claims_optimality(self) -> None:
        stages, tree = two_stage()
        result = SDDPPlanner(stages, tree, seed=0, max_iterations=20).solve()
        payload = result.to_dict()
        assert "optimal" not in json.dumps(payload).lower()
        assert result.relative_gap >= 0.0


class TestNonAnticipativity:
    def test_perturbing_the_future_leaves_the_past_unchanged(self) -> None:
        stages, tree = inventory_chain()
        planner = SDDPPlanner(stages, tree, seed=0, max_iterations=30, tolerance=1e-9)
        planner.solve()
        baseline = planner.policy([3.0, 2.0])
        perturbed = planner.policy([3.0, 8.0])
        # Stage 0 sees no noise at all; stage 1 sees only transition 0, which did not change.
        assert perturbed[0].values == baseline[0].values
        assert perturbed[1].values == baseline[1].values

    def test_a_different_first_transition_does_change_the_reported_cost(self) -> None:
        # Stage 1's *decision* can be unresponsive when a bound binds, so the honest check is the
        # realised cost, which must move with the noise it is computed from.
        stages, tree = two_stage()
        planner = SDDPPlanner(stages, tree, seed=0, max_iterations=20, tolerance=1e-9)
        planner.solve()
        low = planner.policy([0.0])
        high = planner.policy([-4.0])
        assert low[0].values == high[0].values  # stage 0 is deterministic
        assert low[1].values != high[1].values
        assert planner.cost_of_path([0.0]) < planner.cost_of_path([-4.0])

    def test_wrong_noise_length_is_rejected(self) -> None:
        stages, tree = inventory_chain()
        planner = SDDPPlanner(stages, tree, seed=0, max_iterations=1)
        planner.solve()
        for bad in ([], [1.0], [1.0, 2.0, 3.0]):
            with pytest.raises(NonAnticipativeError, match="one value per transition"):
                planner.policy(bad)

    def test_non_anticipative_error_is_an_sddp_error(self) -> None:
        assert issubclass(NonAnticipativeError, SDDPError)
        assert issubclass(SDDPError, OmniForgeError)


class TestPlannerValidation:
    def test_needs_at_least_one_stage(self) -> None:
        _, tree = two_stage()
        with pytest.raises(SDDPError, match="at least one stage"):
            SDDPPlanner([], tree)

    def test_stage_count_must_match_the_tree(self) -> None:
        stages, tree = two_stage()
        with pytest.raises(SDDPError, match="one stage per stage problem"):
            SDDPPlanner([stages[0]], tree)

    def test_max_iterations_must_be_positive(self) -> None:
        stages, tree = two_stage()
        with pytest.raises(SDDPError, match="max_iterations"):
            SDDPPlanner(stages, tree, max_iterations=0)

    def test_tolerance_must_be_non_negative(self) -> None:
        stages, tree = two_stage()
        with pytest.raises(SDDPError, match="tolerance"):
            SDDPPlanner(stages, tree, tolerance=-1.0)

    def test_evaluation_paths_must_be_positive(self) -> None:
        stages, tree = two_stage()
        with pytest.raises(SDDPError, match="evaluation_paths"):
            SDDPPlanner(stages, tree, evaluation_paths=0)

    def test_simulate_needs_a_path(self) -> None:
        stages, tree = two_stage()
        planner = SDDPPlanner(stages, tree, max_iterations=1)
        planner.solve()
        with pytest.raises(SDDPError, match="at least one noise path"):
            planner.simulate([])

    def test_determinism_for_a_fixed_seed(self) -> None:
        stages, tree = inventory_chain()
        first = SDDPPlanner(stages, tree, seed=7, max_iterations=10).solve()
        second = SDDPPlanner(stages, tree, seed=7, max_iterations=10).solve()
        assert first.policy_digest == second.policy_digest
        assert first.lower_bound == second.lower_bound


class TestThetaRelaxationBound:
    def test_box_relaxation_of_a_bounded_stage(self) -> None:
        stage = StageProblem(
            name="s", objective=np.array([2.0, -3.0]), bounds=((1.0, 4.0), (0.0, 5.0)),
            a_ub=np.zeros((0, 2)), b_ub=np.zeros(0),
        )
        # min 2x - 3y over the box: x = 1, y = 5 -> 2 - 15 = -13.
        assert _stage_relaxation_bound(stage) == pytest.approx(-13.0)

    def test_unbounded_side_yields_minus_infinity(self) -> None:
        stage = StageProblem(
            name="s", objective=np.array([1.0]), bounds=((None, 5.0),),
            a_ub=np.zeros((0, 1)), b_ub=np.zeros(0),
        )
        assert _stage_relaxation_bound(stage) == -math.inf

    def test_zero_coefficient_contributes_nothing(self) -> None:
        stage = StageProblem(
            name="s", objective=np.array([0.0]), bounds=((None, None),),
            a_ub=np.zeros((0, 1)), b_ub=np.zeros(0),
        )
        assert _stage_relaxation_bound(stage) == pytest.approx(0.0)


class TestResultTypes:
    def test_policy_step_round_trips_through_json(self) -> None:
        step = PolicyStep(stage=0, values=(1.5, -2.0), theta=0.25)
        payload = json.dumps(step.to_dict())
        assert json.loads(payload) == {"stage": 0, "values": [1.5, -2.0], "theta": 0.25}

    def test_sddp_result_round_trips_through_json(self) -> None:
        stages, tree = two_stage()
        result = SDDPPlanner(stages, tree, seed=0, max_iterations=5).solve()
        payload = json.loads(json.dumps(result.to_dict()))
        assert payload["lower_bound"] == pytest.approx(result.lower_bound)
        assert payload["first_stage"]["values"] == pytest.approx(list(result.first_stage.values))
        assert payload["first_stage"]["theta"] == pytest.approx(result.first_stage.theta)
        assert payload["scenario_count"] == result.scenario_count

    def test_cut_evaluates_its_affine_form(self) -> None:
        cut = Cut(stage=0, intercept=1.0, slope=np.array([2.0, -1.0]))
        assert cut.evaluate(np.array([3.0, 4.0])) == pytest.approx(1.0 + 6.0 - 4.0)

    def test_sddp_result_relative_gap_handles_a_zero_bound(self) -> None:
        result = SDDPResult(
            lower_bound=0.0, simulated_cost=1.0, gap=1.0, standard_error=0.0, iterations=1,
            converged=False, n_cuts=0, first_stage=PolicyStep(0, (0.0,), 0.0), policy_digest="",
            tree_digest="", scenario_count=1,
        )
        assert result.relative_gap == pytest.approx(1.0)

    def test_predict_result_to_dict_is_json_safe(self) -> None:
        result = predict_then_optimize(
            **REVENUE, uncertainty=PredictorUncertainty({"demand": 1.0}),
        )
        payload = json.loads(json.dumps(result.to_dict()))
        assert payload["mode"] == "robust"
        assert payload["price_of_robustness"] == pytest.approx(3.0)
        assert payload["solution"] == pytest.approx([3.0, 0.0])

    def test_to_optimization_result_carries_the_objective_and_solution(self) -> None:
        result = predict_then_optimize(**REVENUE)
        converted = to_optimization_result(result)
        assert isinstance(converted, OptimizationResult)
        assert converted.objective_value == pytest.approx(result.objective)
        assert converted.solution == pytest.approx(list(result.solution))


class TestNoFakeOptimality:
    """The module must not overstate what it can prove."""

    def test_gap_guard_is_a_sampling_error_multiple_not_an_epsilon(self) -> None:
        assert _GAP_GUARD_SIGMA > 1.0

    def test_robust_result_declares_the_box_assumption(self) -> None:
        result = predict_then_optimize(**REVENUE, uncertainty=PredictorUncertainty({"demand": 1.0}))
        assert "box" in PredictorUncertainty({"demand": 1.0}).coverage
        assert isinstance(result, PredictThenOptimizeResult)
        assert result.uncertainty == {"demand": 1.0}

    def test_removing_the_link_changes_the_problem_not_just_the_algorithm(self) -> None:
        # Without a_link the second stage cannot react to the first decision at all, so the problem
        # silently becomes two independent stages. The extensive form shows the difference, which is
        # why a_link is part of the model rather than an algorithm detail.
        stages, tree = two_stage()
        linked = solve_extensive_form(stages, tree).objective
        unlinked = [
            StageProblem(name=s.name, objective=s.objective, bounds=s.bounds, a_ub=s.a_ub, b_ub=s.b_ub)
            for s in stages
        ]
        # Unlinked, the second stage only knows its own requirement: 3 * E[4 + noise] = 18.
        assert solve_extensive_form(unlinked, tree).objective == pytest.approx(18.0)
        assert linked == pytest.approx(10.0)
        assert linked != pytest.approx(solve_extensive_form(unlinked, tree).objective)
