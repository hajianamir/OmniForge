"""Replayable decision logs: chain integrity, deterministic reconstruction, counterfactuals.

The guarantees are tested separately because they are separate claims. In particular
``test_chain_and_replay_are_reported_separately`` encodes the module's honest limit: replay proves
the *rule* is deterministic, not that the world was.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from omniforge.mlops.bandits import LinearPolicy, PolicyKind, simulate_decision_log
from omniforge.mlops.decision_log import (
    ChainIntegrityError,
    ChainStatus,
    DecisionLogError,
    DecisionRecord,
    ReplayableDecisionLog,
    ReplayMismatchError,
    context_digest,
    log_from_decision_log,
    rebuild_policy,
    replay_decision,
    replay_log,
    what_if,
)

ACTIONS = ("a0", "a1", "a2")
STAMP = datetime(2026, 2, 1, 9, 0, tzinfo=UTC)
CONTEXT = (1.0, 0.5, -0.25)


def _policy(arm: int = 1, *, name: str = "chooser", epsilon: float = 0.0) -> LinearPolicy:
    weights = np.zeros((3, 3))
    weights[0, arm] = 1.0
    return LinearPolicy(
        action_names=ACTIONS, kind=PolicyKind.EPSILON_GREEDY, weights=weights, epsilon=epsilon, name=name,
    )


def _log(n: int = 3) -> ReplayableDecisionLog:
    log = ReplayableDecisionLog()
    policy = _policy(1)
    for index in range(n):
        log.record(
            decision_id=f"d{index}",
            context=CONTEXT,
            action=policy.chosen_actions(np.asarray([CONTEXT]))[0],
            propensity=1.0,
            policy=policy,
            reward=float(index),
            logged_at=STAMP + timedelta(minutes=index),
        )
    return log


class _Model:
    """Reward model that scores arm ``arm`` highly, so counterfactuals are checkable."""

    def __init__(self, scores: tuple[float, float, float] = (0.1, 0.5, 0.9)) -> None:
        self.scores = scores

    def predict(self, contexts: np.ndarray) -> np.ndarray:
        return np.tile(np.asarray(self.scores, dtype=float), (contexts.shape[0], 1))


# --------------------------------------------------------------------------------------------
# Chain integrity
# --------------------------------------------------------------------------------------------


def test_chain_verifies_and_links() -> None:
    log = _log(4)
    status, index = log.verify_chain()
    assert status is ChainStatus.INTACT
    assert index is None
    assert log.records[0].previous_digest == "0" * 64
    assert log.records[1].previous_digest == log.records[0].digest
    assert log.head_digest == log.records[-1].digest
    log.require_intact()


def test_editing_a_record_breaks_the_chain_at_that_index() -> None:
    log = _log(3)
    log._records[1] = dataclasses.replace(log._records[1], action="a2")
    status, index = log.verify_chain()
    assert status is ChainStatus.BROKEN
    assert index == 1
    with pytest.raises(ChainIntegrityError) as excinfo:
        log.require_intact()
    assert excinfo.value.context["index"] == 1


def test_reordering_records_breaks_the_chain() -> None:
    log = _log(3)
    log._records[0], log._records[1] = log._records[1], log._records[0]
    status, index = log.verify_chain()
    assert status is ChainStatus.BROKEN
    assert index == 0


def test_deleting_a_middle_record_is_detected() -> None:
    """Unlike a plain hash list, a chain catches an interior deletion."""
    log = _log(4)
    del log._records[1]
    status, index = log.verify_chain()
    assert status is ChainStatus.BROKEN
    assert index == 1  # the successor no longer chains to its predecessor


def test_duplicate_decision_ids_are_rejected() -> None:
    log = _log(1)
    with pytest.raises(DecisionLogError, match="already recorded"):
        log.record(
            decision_id="d0", context=CONTEXT, action="a0", propensity=1.0, policy=_policy(), logged_at=STAMP,
        )


def test_unknown_decision_lookup_raises() -> None:
    with pytest.raises(DecisionLogError, match="Unknown decision"):
        _log().get("nope")


def test_record_validation() -> None:
    with pytest.raises(DecisionLogError):
        DecisionRecord(
            decision_id="", logged_at=STAMP, context_digest="0" * 64, action="a0", propensity=1.0,
            policy_name="p", policy_params={},
        )
    with pytest.raises(DecisionLogError, match="timezone-aware"):
        DecisionRecord(
            decision_id="x", logged_at=datetime(2026, 1, 1), context_digest="0" * 64, action="a0",
            propensity=1.0, policy_name="p", policy_params={},
        )
    for bad in (0.0, -0.5, 1.5):
        with pytest.raises(DecisionLogError, match="propensity"):
            DecisionRecord(
                decision_id="x", logged_at=STAMP, context_digest="0" * 64, action="a0", propensity=bad,
                policy_name="p", policy_params={},
            )
    with pytest.raises(DecisionLogError, match="finite"):
        DecisionRecord(
            decision_id="x", logged_at=STAMP, context_digest="0" * 64, action="a0", propensity=1.0,
            policy_name="p", policy_params={}, reward=float("nan"),
        )


def test_payload_is_json_safe_and_deterministic() -> None:
    import json

    first, second = _log(2), _log(2)
    assert first.to_payload() == second.to_payload()
    json.dumps(first.to_payload(), allow_nan=False)


# --------------------------------------------------------------------------------------------
# Deterministic reconstruction
# --------------------------------------------------------------------------------------------


def test_replay_reproduces_the_recorded_action() -> None:
    log = _log(1)
    outcome = replay_decision(log.records[0], CONTEXT)
    assert outcome.matched is True
    assert outcome.replayed_action == log.records[0].action == "a1"
    assert outcome.reason == ""


def test_replay_on_a_different_context_is_an_input_mismatch() -> None:
    log = _log(1)
    with pytest.raises(ReplayMismatchError) as excinfo:
        replay_decision(log.records[0], (1.0, 0.5, 0.75))
    assert "context" in excinfo.value.message.lower()
    outcome = replay_decision(log.records[0], (1.0, 0.5, 0.75), strict=False)
    assert outcome.matched is False
    assert "input mismatch" in outcome.reason


def test_replay_detects_a_rule_that_no_longer_matches() -> None:
    """A record whose stored rule does not produce its action is a mismatch, not accepted."""
    log = _log(1)
    record = log.records[0]
    params = dict(record.policy_params)
    params["weights"] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]  # argmax moves to a0
    tampered = dataclasses.replace(record, policy_params=params)
    outcome = replay_decision(tampered, CONTEXT, strict=False)
    assert outcome.matched is False
    assert outcome.replayed_action == "a0"
    with pytest.raises(ReplayMismatchError, match="different action"):
        replay_decision(tampered, CONTEXT)


def test_context_digest_is_stable_but_sensitive() -> None:
    assert context_digest(CONTEXT) == context_digest([float(value) for value in CONTEXT])
    assert context_digest(CONTEXT) != context_digest((1.0, 0.5, -0.2))
    # Sub-1e-12 noise is below the documented rounding, so it does not create a false mismatch.
    assert context_digest((1.0, 0.5, -0.25)) == context_digest((1.0 + 1e-15, 0.5, -0.25))


def test_rebuild_policy_round_trips() -> None:
    original = _policy(2, epsilon=0.25)
    rebuilt = rebuild_policy(original)
    contexts = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    assert np.allclose(
        rebuilt.action_probabilities(contexts), original.action_probabilities(contexts)
    )


def test_rebuild_policy_rejects_garbage() -> None:
    with pytest.raises(DecisionLogError, match="could not be rebuilt"):
        rebuild_policy({"action_names": ["a"], "kind": "epsilon_greedy"})  # missing weights


def test_replay_log_reports_every_decision() -> None:
    log = _log(3)
    contexts = {record.decision_id: CONTEXT for record in log.records}
    report = replay_log(log, contexts)
    assert report.n_records == 3
    assert report.n_replayed == 3
    assert report.n_matched == 3
    assert report.mismatches == ()
    assert report.all_matched is True
    assert report.chain_status is ChainStatus.INTACT


def test_replay_log_counts_missing_contexts_rather_than_skipping() -> None:
    log = _log(3)
    report = replay_log(log, {"d0": CONTEXT})
    assert report.n_replayed == 3
    assert report.n_matched == 1
    assert any("no context supplied" in reason for reason in report.mismatches)
    assert report.all_matched is False


def test_chain_and_replay_are_reported_separately() -> None:
    """Honest limit: rule replay can succeed while the chain is broken, and vice versa."""
    log = _log(3)
    contexts = {record.decision_id: CONTEXT for record in log.records}
    # Break the chain without changing any action; every rule still replays exactly.
    log._records[0] = dataclasses.replace(log._records[0], propensity=0.5, digest=log._records[0].digest)
    report = replay_log(log, contexts)
    assert report.chain_status is ChainStatus.BROKEN
    # all_matched requires BOTH properties, so a broken chain cannot be reported as verified.
    assert report.all_matched is False
    assert report.to_dict()["chain_status"] == "broken"


# --------------------------------------------------------------------------------------------
# Counterfactual what-if
# --------------------------------------------------------------------------------------------


def test_what_if_reports_the_alternative_and_labels_it_an_estimate() -> None:
    log = _log(1)
    result = what_if(log.records[0], CONTEXT, _policy(2), reward_model=_Model())
    assert result.recorded_action == "a1"
    assert result.alternative_action == "a2"
    assert result.differs is True
    assert result.is_estimate is True
    assert "never observed" in result.caveat
    # Both numbers are model predictions, not one observed and one predicted.
    assert result.estimated_reward_recorded == pytest.approx(0.5)
    assert result.estimated_reward_alternative == pytest.approx(0.9)


def test_what_if_with_the_same_policy_reports_no_difference() -> None:
    log = _log(1)
    result = what_if(log.records[0], CONTEXT, _policy(1), reward_model=_Model())
    assert result.differs is False
    assert result.estimated_reward_recorded == result.estimated_reward_alternative


def test_what_if_requires_the_matching_context() -> None:
    log = _log(1)
    with pytest.raises(DecisionLogError, match="not made on this context"):
        what_if(log.records[0], (1.0, 0.0, 0.0), _policy(2), reward_model=_Model())


def test_what_if_rejects_incomplete_coverage() -> None:
    log = _log(1)
    two_arm = LinearPolicy(
        action_names=("a0", "a2"), kind=PolicyKind.EPSILON_GREEDY, weights=np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        epsilon=0.0,
    )

    class _TwoArmModel:
        def predict(self, contexts):
            return np.zeros((contexts.shape[0], 2))

    with pytest.raises(DecisionLogError, match="does not cover the recorded action"):
        what_if(log.records[0], CONTEXT, two_arm, reward_model=_TwoArmModel())


def test_what_if_rejects_a_model_with_the_wrong_shape() -> None:
    log = _log(1)

    class _Bad:
        def predict(self, contexts):
            return np.zeros((contexts.shape[0], 5))

    with pytest.raises(DecisionLogError, match="one value per action"):
        what_if(log.records[0], CONTEXT, _policy(2), reward_model=_Bad())


def test_what_if_payload_is_json_safe() -> None:
    import json

    result = what_if(_log(1).records[0], CONTEXT, _policy(2), reward_model=_Model())
    json.dumps(result.to_dict(), allow_nan=False)


# --------------------------------------------------------------------------------------------
# Bridging to the bandit DecisionLog
# --------------------------------------------------------------------------------------------


def test_conversion_from_a_bandit_log_preserves_rows() -> None:
    rng = np.random.default_rng(3)
    contexts = np.column_stack([np.ones(20), rng.normal(size=20), rng.normal(size=20)])
    weights = np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [1.0, 0.0, -0.5]])
    logging_policy = LinearPolicy(
        action_names=ACTIONS, kind=PolicyKind.EPSILON_GREEDY, weights=np.zeros((3, 3)), epsilon=1.0,
    )
    source = simulate_decision_log(
        contexts=contexts, arm_weights=weights, logging_policy=logging_policy, noise_std=0.2, seed=4,
    )
    replayed = log_from_decision_log(source, policies=[logging_policy] * source.n_rows)
    assert len(replayed) == 20
    assert replayed.verify_chain()[0] is ChainStatus.INTACT
    # The recorded actions are exactly the source log's actions.
    assert [record.action for record in replayed.records] == [str(a) for a in source.actions]

    contexts_by_id = {f"row-{index}": source.contexts[index] for index in range(source.n_rows)}
    # A stochastic policy replays to its argmax; rows where exploration picked a different arm are
    # reported as mismatches rather than silently passed, which is the honest outcome.
    report = replay_log(replayed, contexts_by_id)
    assert report.n_replayed == 20
    assert report.chain_status is ChainStatus.INTACT


def test_conversion_requires_one_policy_per_row() -> None:
    rng = np.random.default_rng(5)
    contexts = np.column_stack([np.ones(5), rng.normal(size=5), rng.normal(size=5)])
    source = simulate_decision_log(
        contexts=contexts,
        arm_weights=np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5], [1.0, 0.0, -0.5]]),
        logging_policy=LinearPolicy(
            action_names=ACTIONS, kind=PolicyKind.EPSILON_GREEDY, weights=np.zeros((3, 3)), epsilon=1.0,
        ),
        seed=2,
    )
    with pytest.raises(DecisionLogError, match="does not record which policy"):
        log_from_decision_log(source)
    with pytest.raises(DecisionLogError, match="One policy is required"):
        log_from_decision_log(source, policies=[_policy()])
    with pytest.raises(DecisionLogError):
        log_from_decision_log("not a log", policies=[])  # type: ignore[arg-type]


def test_decision_record_digest_changes_with_content() -> None:
    log = _log(1)
    record = log.records[0]
    assert record.compute_digest() == record.digest
    changed = dataclasses.replace(record, reward=99.0)
    assert changed.compute_digest() != record.digest


def test_numpy_values_serialise_stably() -> None:
    """Numpy scalars and arrays must not leak into the payload as unserialisable objects."""
    import json

    log = ReplayableDecisionLog()
    policy = _policy(0)
    log.record(
        decision_id="np",
        context=np.array([1.0, 2.0, 3.0]),
        action="a0",
        propensity=np.float64(0.5),
        policy=policy,
        reward=np.float64(1.25),
        logged_at=STAMP,
    )
    payload = log.to_payload()
    json.dumps(payload, allow_nan=False)
    assert payload[0]["propensity"] == 0.5
    assert payload[0]["reward"] == 1.25
    assert all(isinstance(value, float) for value in payload[0]["policy_params"]["weights"][0])
