"""Contextual bandits and off-policy evaluation.

The OPE tests are validated against **simulated ground truth**, not against the estimators
themselves: on a simulator the true value of a policy is computable exactly, so an estimator that
is biased shows up as a systematic gap rather than as a mysterious regression. Where an estimator
is *supposed* to be biased (DM with a wrong model, SNIPS in small samples) that bias is asserted,
so a future "fix" that makes it look unbiased fails the test.
"""

from __future__ import annotations

import numpy as np
import pytest

from omniforge.mlops.bandits import (
    ASSUMPTIONS,
    BanditError,
    DecisionLog,
    Estimator,
    LinearPolicy,
    OverlapInsufficientError,
    PolicyKind,
    PropensityError,
    UnknownActionError,
    compare_estimators,
    effective_sample_size,
    evaluate_policy,
    simulate_bandit,
    simulate_decision_log,
)

ACTIONS = ("a0", "a1", "a2")


def _contexts(n: int = 400, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Three features with an intercept so arms can differ in their baseline.
    return np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])


ARM_WEIGHTS = np.array(
    [
        [0.0, 1.0, 0.0],   # a0: rewards the first feature
        [0.5, 0.0, 0.5],   # a1
        [1.0, 0.0, -0.5],  # a2
    ]
)


def _uniform_policy(epsilon: float = 1.0, name: str = "logging") -> LinearPolicy:
    """A logging policy that explores uniformly (epsilon=1 gives 1/3 to each arm)."""
    return LinearPolicy(
        action_names=ACTIONS,
        kind=PolicyKind.EPSILON_GREEDY,
        weights=np.zeros((3, 3)),
        epsilon=epsilon,
        name=name,
    )


def _greedy_policy_for_arm(arm: int) -> LinearPolicy:
    """A deterministic policy that always picks ``arm`` by giving it the only positive weight."""
    weights = np.zeros((3, 3))
    weights[0, arm] = 1.0  # intercept-only score: constant across contexts
    return LinearPolicy(
        action_names=ACTIONS, kind=PolicyKind.EPSILON_GREEDY, weights=weights, epsilon=0.0, name=f"only-a{arm}",
    )


def _true_value(contexts: np.ndarray, arm: int) -> float:
    """Exact expected reward of a deterministic single-arm policy."""
    return float(np.mean(contexts @ ARM_WEIGHTS[arm]))


class _LinearRewardModel:
    """A reward model backed by the true weights, i.e. correctly specified."""

    def __init__(self, weights: np.ndarray = ARM_WEIGHTS) -> None:
        self.weights = weights

    def predict(self, contexts: np.ndarray) -> np.ndarray:
        return np.asarray(contexts @ self.weights.T, dtype=float)


class _ConstantRewardModel:
    """A deliberately misspecified model that ignores the context."""

    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def predict(self, contexts: np.ndarray) -> np.ndarray:
        return np.full((contexts.shape[0], len(ACTIONS)), self.value)


# --------------------------------------------------------------------------------------------
# Decision log validation
# --------------------------------------------------------------------------------------------


def _log(n: int = 200, seed: int = 3, epsilon: float = 1.0) -> DecisionLog:
    return simulate_decision_log(
        contexts=_contexts(n),
        arm_weights=ARM_WEIGHTS,
        logging_policy=_uniform_policy(epsilon),
        noise_std=0.5,
        seed=seed,
    )


def test_simulated_log_records_true_propensities() -> None:
    log = _log()
    assert log.n_rows == 200
    assert log.n_features == 3
    # A uniform logging policy gives exactly 1/3 to the taken arm on every row.
    assert np.allclose(log.propensities, 1 / 3)


def test_zero_propensity_is_rejected_not_dropped() -> None:
    """A row with propensity 0 cannot be reweighted; dropping it would bias the estimate."""
    log = _log()
    propensities = log.propensities.copy()
    propensities[0] = 0.0
    with pytest.raises(PropensityError) as excinfo:
        DecisionLog(
            contexts=log.contexts, actions=log.actions, propensities=propensities, rewards=log.rewards,
            action_names=ACTIONS,
        )
    assert excinfo.value.context["invalid_rows"] == 1


def test_propensity_above_one_is_rejected() -> None:
    log = _log()
    propensities = log.propensities.copy()
    propensities[0] = 1.5
    with pytest.raises(PropensityError):
        DecisionLog(
            contexts=log.contexts, actions=log.actions, propensities=propensities, rewards=log.rewards,
            action_names=ACTIONS,
        )


def test_unknown_logged_action_is_rejected() -> None:
    log = _log()
    actions = log.actions.copy()
    actions[0] = "a99"
    with pytest.raises(UnknownActionError) as excinfo:
        DecisionLog(
            contexts=log.contexts, actions=actions, propensities=log.propensities, rewards=log.rewards,
            action_names=ACTIONS,
        )
    # The action column is stored as a fixed-width unicode array, so a 3-character name is
    # truncated on assignment. Assert the rejection, not the surviving spelling.
    assert excinfo.value.context["unknown_actions"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda log: {"contexts": log.contexts[:, 0]},                       # 1-D contexts
        lambda log: {"actions": log.actions[:-1]},                          # length mismatch
        lambda log: {"rewards": np.where(np.arange(log.n_rows) == 0, np.nan, log.rewards)},
        lambda log: {"action_names": ()},
        lambda log: {"action_names": ("a0", "a0", "a1")},
    ],
)
def test_malformed_logs_are_rejected(mutate) -> None:
    log = _log()
    kwargs = dict(
        contexts=log.contexts, actions=log.actions, propensities=log.propensities, rewards=log.rewards,
        action_names=ACTIONS,
    )
    kwargs.update(mutate(log))
    with pytest.raises(BanditError):
        DecisionLog(**kwargs)


def test_log_digest_is_content_addressed_and_stable() -> None:
    first, second = _log(), _log()
    assert first.digest() == second.digest()
    other = _log(seed=99)
    assert other.digest() != first.digest()


# --------------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------------


def test_linear_policy_probabilities_are_normalised() -> None:
    contexts = _contexts(50)
    policy = _uniform_policy(epsilon=0.4)
    probabilities = policy.action_probabilities(contexts)
    assert probabilities.shape == (50, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    # Deterministic argmax mixed with uniform exploration.
    assert np.allclose(probabilities.max(axis=1), 1.0 - 0.4 + 0.4 / 3)


def test_deterministic_policy_puts_all_mass_on_one_arm() -> None:
    contexts = _contexts(20)
    policy = _greedy_policy_for_arm(2)
    probabilities = policy.action_probabilities(contexts)
    assert np.allclose(probabilities[:, 2], 1.0)
    assert np.allclose(probabilities[:, :2], 0.0)
    assert set(policy.chosen_actions(contexts)) == {"a2"}


def test_policy_validates_its_own_configuration() -> None:
    with pytest.raises(BanditError):
        LinearPolicy(action_names=("a",), kind=PolicyKind.UCB, weights=np.zeros((2, 2)), epsilon=0.0)
    with pytest.raises(BanditError):
        LinearPolicy(action_names=ACTIONS, kind=PolicyKind.UCB, weights=np.zeros((3, 3)), epsilon=1.5)
    with pytest.raises(BanditError):
        LinearPolicy(action_names=("a", "a"), kind=PolicyKind.UCB, weights=np.zeros((3, 2)), epsilon=0.0)


def test_policy_rejects_wrong_context_width() -> None:
    policy = _greedy_policy_for_arm(0)
    with pytest.raises(BanditError, match="Context width"):
        policy.action_probabilities(np.ones((5, 7)))


def test_policy_rejects_unnormalised_distribution() -> None:
    class _Broken(LinearPolicy):
        def _distribution(self, contexts):  # type: ignore[override]
            return np.full((contexts.shape[0], 3), 0.5)  # sums to 1.5

    broken = _Broken(action_names=ACTIONS, kind=PolicyKind.UCB, weights=np.zeros((3, 3)), epsilon=0.0)
    with pytest.raises(BanditError, match="do not sum to 1"):
        broken.action_probabilities(np.ones((4, 3)))


# --------------------------------------------------------------------------------------------
# Off-policy evaluation against simulated ground truth
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("estimator", [Estimator.IPS, Estimator.SNIPS, Estimator.DM, Estimator.DR])
def test_estimators_recover_the_true_value_on_a_simulator(estimator: Estimator) -> None:
    """On a large uniform log, all four estimators agree with the exactly computable truth."""
    contexts = _contexts(4000, seed=21)
    log = simulate_decision_log(
        contexts=contexts, arm_weights=ARM_WEIGHTS, logging_policy=_uniform_policy(),
        noise_std=0.3, seed=7,
    )
    policy = _greedy_policy_for_arm(1)
    truth = _true_value(contexts, 1)
    estimate = evaluate_policy(
        log, policy, estimator=estimator, reward_model=_LinearRewardModel(),
    )
    # Tolerance far tighter than the between-arm spread, so a wrong estimator cannot slip through.
    assert estimate.value == pytest.approx(truth, abs=0.06), (estimator, estimate.value, truth)
    assert estimate.assumptions == ASSUMPTIONS
    assert estimate.log_digest == log.digest()


def test_ips_is_unbiased_but_dm_with_a_wrong_model_is_not() -> None:
    """Asserting the documented bias, so a change that hides it fails."""
    contexts = _contexts(3000, seed=5)
    log = simulate_decision_log(
        contexts=contexts, arm_weights=ARM_WEIGHTS, logging_policy=_uniform_policy(), noise_std=0.4, seed=2,
    )
    policy = _greedy_policy_for_arm(2)
    truth = _true_value(contexts, 2)
    ips = evaluate_policy(log, policy, estimator=Estimator.IPS)
    dm_wrong = evaluate_policy(log, policy, estimator=Estimator.DM, reward_model=_ConstantRewardModel(0.0))
    assert ips.value == pytest.approx(truth, abs=0.08)
    # A constant model predicting 0 cannot recover a non-zero mean: the bias is real and large.
    assert abs(dm_wrong.value - truth) > 0.2


def test_doubly_robust_is_consistent_when_only_the_model_is_right() -> None:
    """With an exact reward model, DR must recover the truth even where IPS variance is large."""
    contexts = _contexts(2000, seed=13)
    # A skewed logging policy: arm 0 is pulled 90% of the time, so IPS on another arm is noisy.
    skewed = LinearPolicy(
        action_names=ACTIONS, kind=PolicyKind.EPSILON_GREEDY,
        weights=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), epsilon=0.3,
    )
    log = simulate_decision_log(
        contexts=contexts, arm_weights=ARM_WEIGHTS, logging_policy=skewed, noise_std=0.3, seed=4,
    )
    policy = _greedy_policy_for_arm(2)
    truth = _true_value(contexts, 2)
    dr = evaluate_policy(log, policy, estimator=Estimator.DR, reward_model=_LinearRewardModel())
    assert dr.value == pytest.approx(truth, abs=0.05)


def test_effective_sample_size_detects_missing_overlap() -> None:
    """A near-deterministic logging policy gives IPS an enormous weight and a tiny ESS."""
    contexts = _contexts(500, seed=17)
    near_deterministic = LinearPolicy(
        action_names=ACTIONS, kind=PolicyKind.EPSILON_GREEDY,
        weights=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), epsilon=0.001,
    )
    log = simulate_decision_log(
        contexts=contexts, arm_weights=ARM_WEIGHTS, logging_policy=near_deterministic, noise_std=0.3, seed=8,
    )
    policy = _greedy_policy_for_arm(2)
    with pytest.raises(OverlapInsufficientError) as excinfo:
        evaluate_policy(log, policy, estimator=Estimator.IPS, min_effective_sample_size=30)
    assert excinfo.value.context["effective_sample_size"] < 30

    # Without the gate, the number is produced but its warning carries the diagnosis.
    ungated = evaluate_policy(log, policy, estimator=Estimator.IPS)
    assert ungated.effective_sample_size < 30
    assert any("effective sample size" in warning for warning in ungated.warnings)


def test_snips_is_flagged_as_small_sample_biased() -> None:
    estimate = evaluate_policy(_log(60), _greedy_policy_for_arm(0), estimator=Estimator.SNIPS)
    assert any("biased in small samples" in warning for warning in estimate.warnings)


def test_dr_and_dm_publish_their_assumption_caveats() -> None:
    log = _log(200)
    model = _LinearRewardModel()
    dr = evaluate_policy(log, _greedy_policy_for_arm(0), estimator=Estimator.DR, reward_model=model)
    dm = evaluate_policy(log, _greedy_policy_for_arm(0), estimator=Estimator.DM, reward_model=model)
    assert any("cannot detect" in warning for warning in dr.warnings)
    assert any("misspecified" in warning for warning in dm.warnings)


def test_large_weights_are_flagged() -> None:
    """A rare targeted arm produces weights near 1/epsilon, which must be surfaced."""
    contexts = _contexts(3000, seed=23)
    # With 3 arms and epsilon=0.03 the greedy arm takes 0.98 and each other arm takes
    # epsilon/n = 0.01, so a policy targeting arm 2 has weight 1/0.01 = 100.
    # (epsilon/n, not epsilon/(n-1): the exploration mass is shared across *all* arms.)
    near_deterministic = LinearPolicy(
        action_names=ACTIONS, kind=PolicyKind.EPSILON_GREEDY,
        weights=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), epsilon=0.03,
    )
    log = simulate_decision_log(
        contexts=contexts, arm_weights=ARM_WEIGHTS, logging_policy=near_deterministic, noise_std=0.2, seed=1,
    )
    estimate = evaluate_policy(log, _greedy_policy_for_arm(2), estimator=Estimator.IPS)
    assert estimate.max_weight == pytest.approx(100.0, rel=0.2)
    assert estimate.max_weight > 50
    assert any("maximum importance weight" in warning for warning in estimate.warnings)


def test_effective_sample_size_matches_its_definition() -> None:
    weights = np.array([1.0, 1.0, 1.0, 1.0])
    assert effective_sample_size(weights) == pytest.approx(4.0)
    # One dominating weight collapses the ESS toward 1.
    assert effective_sample_size(np.array([1000.0, 1.0, 1.0])) == pytest.approx(
        (1002.0**2) / (1000.0**2 + 1 + 1), rel=1e-12
    )
    assert effective_sample_size(np.array([])) == 0.0


def test_action_set_mismatch_is_rejected() -> None:
    log = _log(100)
    wrong = LinearPolicy(
        action_names=("a0", "a1"), kind=PolicyKind.UCB, weights=np.zeros((3, 2)), epsilon=0.0,
    )
    with pytest.raises(UnknownActionError, match="action set differs"):
        evaluate_policy(log, wrong, estimator=Estimator.IPS)


def test_dm_and_dr_require_a_reward_model() -> None:
    log = _log(100)
    for estimator in (Estimator.DM, Estimator.DR):
        with pytest.raises(BanditError, match="needs a reward model"):
            evaluate_policy(log, _greedy_policy_for_arm(0), estimator=estimator)


def test_malformed_reward_model_is_rejected() -> None:
    log = _log(100)

    class _WrongShape:
        def predict(self, contexts):
            return np.zeros((contexts.shape[0], 2))

    class _NotFinite:
        def predict(self, contexts):
            return np.full((contexts.shape[0], 3), np.nan)

    with pytest.raises(BanditError, match="one value per"):
        evaluate_policy(log, _greedy_policy_for_arm(0), estimator=Estimator.DM, reward_model=_WrongShape())
    with pytest.raises(BanditError, match="non-finite"):
        evaluate_policy(log, _greedy_policy_for_arm(0), estimator=Estimator.DM, reward_model=_NotFinite())


def test_estimate_payload_is_json_safe() -> None:
    import json

    estimate = evaluate_policy(_log(150), _greedy_policy_for_arm(1), estimator=Estimator.IPS)
    payload = estimate.to_dict()
    json.dumps(payload, allow_nan=False)
    low, high = estimate.confidence_interval()
    assert low <= estimate.value <= high
    assert payload["assumptions"] == list(ASSUMPTIONS)


def test_compare_estimators_reports_every_supported_estimator() -> None:
    log = _log(400)
    without_model = compare_estimators(log, _greedy_policy_for_arm(0))
    assert set(without_model) == {Estimator.IPS, Estimator.SNIPS}
    with_model = compare_estimators(log, _greedy_policy_for_arm(0), reward_model=_LinearRewardModel())
    assert set(with_model) == set(Estimator)
    # On a uniform log with a correct model all four must land close to each other.
    values = [estimate.value for estimate in with_model.values()]
    assert max(values) - min(values) < 0.08


# --------------------------------------------------------------------------------------------
# Policy fitting on a known simulator
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [PolicyKind.EPSILON_GREEDY, PolicyKind.UCB, PolicyKind.THOMPSON])
def test_bandit_beats_random_and_approaches_the_oracle(kind: PolicyKind) -> None:
    """Oracle comparison: the optimal achievable mean reward is known exactly."""
    contexts = _contexts(1200, seed=31)
    expected = contexts @ ARM_WEIGHTS.T
    oracle_mean = float(np.mean(np.max(expected, axis=1)))
    fit = simulate_bandit(
        contexts=contexts, arm_weights=ARM_WEIGHTS, kind=kind, n_initial=15, epsilon=0.05,
        exploration=1.0, seed=5, noise_std=0.5,
    )
    assert fit.mean_reward > 0.5 * oracle_mean, (kind, fit.mean_reward, oracle_mean)
    assert fit.mean_reward <= oracle_mean + 1.0  # cannot systematically beat the simulator
    assert sum(fit.selection_counts.values()) == 1200
    assert fit.n_rounds == 1200


def test_bandit_learns_the_truly_better_arm() -> None:
    """Two arms with one clearly dominant: the fitted policy must prefer the good one."""
    contexts = _contexts(800, seed=37)
    weights = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])  # arm 1 is strictly better
    fit = simulate_bandit(
        contexts=contexts, arm_weights=weights, kind=PolicyKind.UCB, n_initial=10, seed=3, noise_std=0.2,
        exploration=2.0,
    )
    assert fit.selection_counts["a1"] > fit.selection_counts["a0"] * 2


def test_bandit_is_reproducible_for_a_seed() -> None:
    contexts = _contexts(300, seed=41)
    first = simulate_bandit(contexts=contexts, arm_weights=ARM_WEIGHTS, kind=PolicyKind.THOMPSON, seed=9)
    second = simulate_bandit(contexts=contexts, arm_weights=ARM_WEIGHTS, kind=PolicyKind.THOMPSON, seed=9)
    assert first.total_reward == second.total_reward
    assert dict(first.selection_counts) == dict(second.selection_counts)
    other = simulate_bandit(contexts=contexts, arm_weights=ARM_WEIGHTS, kind=PolicyKind.THOMPSON, seed=10)
    assert other.total_reward != first.total_reward


def test_bandit_rejects_bad_configuration() -> None:
    contexts = _contexts(100)
    with pytest.raises(BanditError, match="more rounds than arms"):
        simulate_bandit(contexts=contexts[:2], arm_weights=ARM_WEIGHTS)
    with pytest.raises(BanditError, match="shape"):
        simulate_bandit(contexts=contexts, arm_weights=np.zeros((3, 9)))
    with pytest.raises(BanditError, match="noise_std"):
        simulate_bandit(contexts=contexts, arm_weights=ARM_WEIGHTS, noise_std=-1.0)
    with pytest.raises(BanditError, match="action_names"):
        simulate_bandit(contexts=contexts, arm_weights=ARM_WEIGHTS, action_names=("x", "y"))


def test_fit_payload_is_json_safe_and_carries_the_seed() -> None:
    import json

    fit = simulate_bandit(contexts=_contexts(200, seed=43), arm_weights=ARM_WEIGHTS, seed=13)
    payload = fit.to_dict()
    json.dumps(payload, allow_nan=False)
    assert payload["seed"] == 13
    assert sum(payload["selection_counts"].values()) == 200


def test_simulated_log_and_bandit_share_a_consistent_world() -> None:
    """A logged uniform exploration and a fitted bandit describe the same reward structure.

    The bandit explores, so its realized reward is bounded by the context-dependent oracle rather
    than by the best *fixed* arm: this asserts that relationship instead of an arbitrary number.
    """
    contexts = _contexts(600, seed=47)
    log = simulate_decision_log(
        contexts=contexts, arm_weights=ARM_WEIGHTS, logging_policy=_uniform_policy(), noise_std=0.3, seed=11,
    )
    fit = simulate_bandit(
        contexts=contexts, arm_weights=ARM_WEIGHTS, kind=PolicyKind.UCB, n_initial=10, seed=11, noise_std=0.3,
    )
    assert log.n_rows == contexts.shape[0] == fit.n_rounds

    # Exact value of uniform exploration, from the simulator.
    expected_reward = contexts @ ARM_WEIGHTS.T
    uniform_value = float(np.mean(expected_reward.mean(axis=1)))
    context_oracle = float(np.mean(np.max(expected_reward, axis=1)))
    best_fixed = max(_true_value(contexts, arm) for arm in range(3))

    # The context-aware oracle dominates uniform exploration and the best fixed arm.
    assert context_oracle > uniform_value
    assert context_oracle >= best_fixed
    # The fitted bandit lands between uniform exploration and the oracle.
    assert uniform_value - 0.3 < fit.mean_reward < context_oracle + 0.3
