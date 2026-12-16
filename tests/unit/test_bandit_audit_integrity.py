from __future__ import annotations

import numpy as np
import pytest

from omniforge.mlops.bandits import BanditError, DecisionLog, Estimator, LinearPolicy, PolicyKind, evaluate_policy


def policy(names=("a", "b"), weights=None):
    return LinearPolicy(names, PolicyKind.EPSILON_GREEDY,
                        weights=np.array([[1., 0.]]) if weights is None else weights)


def test_equal_weight_snips_matches_mean_standard_error():
    rewards = np.arange(1000, dtype=float)
    log = DecisionLog(np.ones((1000, 1)), np.repeat("a", 1000), np.ones(1000), rewards, ("a", "b"))
    result = evaluate_policy(log, policy(), estimator=Estimator.SNIPS)
    assert result.standard_error == pytest.approx(rewards.std(ddof=1) / np.sqrt(1000))


def test_constant_reward_has_zero_snips_influence():
    log = DecisionLog(np.ones((4, 1)), np.repeat("a", 4), np.array([.1, .5, .2, .8]), np.repeat(10., 4), ("a", "b"))
    assert evaluate_policy(log, policy(), estimator=Estimator.SNIPS).standard_error == pytest.approx(0)


@pytest.mark.parametrize("estimator", list(Estimator))
def test_policy_action_permutation_preserves_value(estimator):
    class RewardModel:
        def predict(self, contexts):
            return np.tile([10., 0.], (len(contexts), 1))
    log = DecisionLog(np.ones((4, 1)), np.array(["a", "b", "a", "b"]), np.repeat(.5, 4),
                      np.array([10., 0., 10., 0.]), ("a", "b"))
    reversed_policy = policy(("b", "a"))
    result = evaluate_policy(log, reversed_policy, estimator=estimator, reward_model=RewardModel())
    assert result.value == pytest.approx(0)


@pytest.mark.parametrize("propensity", [np.nan, np.inf, -np.inf])
def test_nonfinite_propensity_rejected(propensity):
    with pytest.raises(BanditError):
        DecisionLog(np.ones((1, 1)), np.array(["a"]), np.array([propensity]), np.array([1.]), ("a",))


def test_feature_names_must_match_context_width():
    with pytest.raises(BanditError):
        DecisionLog(np.ones((1, 2)), np.array(["a"]), np.ones(1), np.ones(1), ("a",), ("one",))
