"""Replayable decision logs: deterministic reconstruction and counterfactual what-if.

A *replayable* decision is one you can re-derive later and get the same answer, for a stated
reason. That is a stronger property than storing what happened, and it needs three separate
guarantees, each implemented and each testable on its own:

**Structural integrity.** Decisions are a linked, hash-chained sequence. Each record commits to
its predecessor's digest, so an inserted, deleted-in-the-middle, reordered, or edited record is
detected and reported at a specific index. This is the same discipline as the model-risk ledger,
applied to individual decisions.

**Deterministic reconstruction.** A record stores the *decision rule* (the policy digest and
parameters) plus the exact input digest. :func:`replay_decision` re-runs the rule on the recorded
input and compares. A decision that cannot be re-derived is reported as a mismatch with the
reason, not quietly accepted.

**Counterfactual what-if.** Given the same input and a different policy, the log yields the
alternative action and its *estimated* value. The estimate is explicitly an estimate: it comes
from the reward model supplied by the caller, and it is labelled as such, because the
counterfactual outcome was never observed. Presenting it as fact would be the central failure
mode of this kind of feature.

The explicit limit: replay proves the *rule* is deterministic, not that the *world* was. A reward
recorded from a live system can drift (prices changed, a bug was fixed), so a replayed decision
can match while its recorded reward has become stale. :func:`ReplayReport` therefore reports rule
replay and input binding separately, and never folds them into a single "verified" flag.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

import numpy as np

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.logging import get_logger
from omniforge.mlops.bandits import DecisionLog, Policy

logger = get_logger(__name__)


class DecisionLogError(OmniForgeError):
    """Base class for decision-log failures."""

    default_error_code = "OmniForge-DECISION-001"


class ChainIntegrityError(DecisionLogError):
    """Raised when the decision chain does not verify."""

    default_error_code = "OmniForge-DECISION-002"


class ReplayMismatchError(DecisionLogError):
    """Raised when a replayed decision does not reproduce the recorded action."""

    default_error_code = "OmniForge-DECISION-003"


class ChainStatus(StrEnum):
    """Outcome of verifying the chain."""

    INTACT = "intact"
    BROKEN = "broken"


def _canonical(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def context_digest(context: Sequence[float]) -> str:
    """Digest of a single context vector, at full float precision.

    Rounded to 12 decimal places so that platform-level last-bit noise does not create a spurious
    mismatch while genuine input changes do. The rounding is part of the contract, so a replay
    against a materially different input still fails.
    """
    values = [round(float(value), 12) for value in context]
    return _sha256({"context": values})


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    """One logged decision, with everything needed to re-derive it.

    ``policy_params`` holds the *serialisable* description of the decision rule. Replay rebuilds
    a :class:`~omniforge.mlops.bandits.Policy` from it and re-applies it, so the recorded action is
    derived rather than trusted.
    """

    decision_id: str
    logged_at: datetime
    context_digest: str
    action: str
    propensity: float
    policy_name: str
    policy_params: Mapping[str, Any]
    reward: float | None = None
    previous_digest: str = ""
    digest: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not self.decision_id or not self.decision_id.strip():
            raise DecisionLogError("A decision record needs a non-empty decision_id.")
        if self.logged_at.tzinfo is None:
            raise DecisionLogError("DecisionRecord.logged_at must be timezone-aware.")
        if not self.action or not self.action.strip():
            raise DecisionLogError("A decision record needs a non-empty action.")
        if not 0.0 < float(self.propensity) <= 1.0:
            raise DecisionLogError(
                "A decision record's propensity must be in (0, 1].",
                context={"decision_id": self.decision_id, "propensity": self.propensity},
            )
        if self.reward is not None and not np.isfinite(self.reward):
            raise DecisionLogError("A recorded reward must be finite when present.")

    def payload(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "logged_at": self.logged_at.astimezone(UTC).isoformat(),
            "context_digest": self.context_digest,
            "action": self.action,
            "propensity": round(float(self.propensity), 12),
            "policy_name": self.policy_name,
            "policy_params": _jsonable(self.policy_params),
            "reward": None if self.reward is None else round(float(self.reward), 12),
            "previous_digest": self.previous_digest,
        }

    def compute_digest(self) -> str:
        return _sha256(self.payload())

    def as_dict(self) -> dict[str, Any]:
        return {**self.payload(), "digest": self.digest}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [round(float(item), 12) for item in value.reshape(-1)]
    if isinstance(value, (np.floating, float)):
        return round(float(value), 12)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    return value


class ReplayableDecisionLog:
    """An append-only, hash-chained log of decisions that can each be re-derived.

    There is deliberately no ``update`` or ``delete``: a decision log that can be edited is not
    evidence. Corrections are new records.
    """

    def __init__(self) -> None:
        self._records: list[DecisionRecord] = []
        self._by_id: dict[str, DecisionRecord] = {}

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> tuple[DecisionRecord, ...]:
        return tuple(self._records)

    @property
    def head_digest(self) -> str:
        return self._records[-1].digest if self._records else "0" * 64

    def record(
        self,
        *,
        decision_id: str,
        context: Sequence[float],
        action: str,
        propensity: float,
        policy: Policy,
        reward: float | None = None,
        logged_at: datetime | None = None,
        policy_params: Mapping[str, Any] | None = None,
    ) -> DecisionRecord:
        """Append a decision. The policy's serialisable form is stored, not the object."""
        if decision_id in self._by_id:
            raise DecisionLogError(
                f"Decision {decision_id!r} is already recorded.",
                suggestions=["Decision ids must be unique; corrections are new records, not overwrites."],
            )
        params = dict(policy_params or _policy_params(policy))
        draft = DecisionRecord(
            decision_id=decision_id,
            logged_at=logged_at or datetime.now(UTC),
            context_digest=context_digest(context),
            action=action,
            propensity=float(propensity),
            policy_name=policy.name,
            policy_params=params,
            reward=reward,
            previous_digest=self.head_digest,
        )
        final = DecisionRecord(
            decision_id=draft.decision_id,
            logged_at=draft.logged_at,
            context_digest=draft.context_digest,
            action=draft.action,
            propensity=draft.propensity,
            policy_name=draft.policy_name,
            policy_params=draft.policy_params,
            reward=draft.reward,
            previous_digest=draft.previous_digest,
            digest=draft.compute_digest(),
        )
        self._records.append(final)
        self._by_id[final.decision_id] = final
        return final

    def get(self, decision_id: str) -> DecisionRecord:
        try:
            return self._by_id[decision_id]
        except KeyError as exc:
            raise DecisionLogError(f"Unknown decision {decision_id!r}.") from exc

    def verify_chain(self) -> tuple[ChainStatus, int | None]:
        """Verify the chain. Returns ``(status, first_broken_index)``.

        Returns the index rather than raising so a caller can report *where* integrity broke while
        still showing the rest of the log.
        """
        previous = "0" * 64
        for index, record in enumerate(self._records):
            if record.previous_digest != previous:
                return (ChainStatus.BROKEN, index)
            if record.compute_digest() != record.digest:
                return (ChainStatus.BROKEN, index)
            previous = record.digest
        return (ChainStatus.INTACT, None)

    def require_intact(self) -> None:
        status, index = self.verify_chain()
        if status is ChainStatus.BROKEN:
            raise ChainIntegrityError(
                f"The decision chain is broken at index {index}.",
                suggestions=["Treat the log as untrusted from that point and re-derive from source."],
                context={"index": index},
            )

    def to_payload(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self._records]


def _policy_params(policy: Policy) -> dict[str, Any]:
    """Serialisable description of a linear policy, sufficient to rebuild it exactly."""
    weights = getattr(policy, "weights", None)
    if weights is None:
        raise DecisionLogError(
            "Only policies exposing a 'weights' matrix can be stored for replay.",
            suggestions=["Use LinearPolicy, or pass policy_params explicitly."],
            context={"policy": policy.name},
        )
    return {
        "action_names": list(policy.action_names),
        "kind": policy.kind.value,
        "epsilon": float(getattr(policy, "epsilon", 0.0)),
        "weights": np.asarray(weights, dtype=float).tolist(),
    }


def rebuild_policy(params: Mapping[str, Any] | Policy) -> Policy:
    """Rebuild a policy from its stored parameters, rejecting anything malformed.

    Accepts either the serialised parameter mapping or a live :class:`Policy`, so a caller can
    round-trip a policy through the log without knowing which form it has on hand.
    """
    from omniforge.mlops.bandits import LinearPolicy, PolicyKind

    if isinstance(params, Policy):
        params = _policy_params(params)
    try:
        return LinearPolicy(
            action_names=tuple(params["action_names"]),
            kind=PolicyKind(params["kind"]),
            weights=np.asarray(params["weights"], dtype=float),
            epsilon=float(params.get("epsilon", 0.0)),
            name="replayed",
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise DecisionLogError(
            "Stored policy parameters could not be rebuilt.",
            context={"error": str(exc), "params": _jsonable(params)},
        ) from exc


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    """Result of replaying one decision."""

    decision_id: str
    recorded_action: str
    replayed_action: str
    matched: bool
    policy_name: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "recorded_action": self.recorded_action,
            "replayed_action": self.replayed_action,
            "matched": self.matched,
            "policy_name": self.policy_name,
            "reason": self.reason,
        }


def replay_decision(
    record: DecisionRecord,
    context: Sequence[float],
    *,
    strict: bool = True,
) -> ReplayOutcome:
    """Re-derive a decision from its stored rule and the supplied context.

    Args:
        record: The decision to replay.
        context: The same context vector the decision was made on. It is digested and compared
            before the rule runs, so a replay on different inputs is reported as an input
            mismatch rather than as a rule mismatch.
        strict: When true a mismatch raises :class:`ReplayMismatchError` after the outcome is
            built.

    Raises:
        ReplayMismatchError: the inputs differ, or the rule does not reproduce the action.
    """
    if not isinstance(record, DecisionRecord):
        raise DecisionLogError("replay_decision expects a DecisionRecord.")
    supplied = context_digest(context)
    if supplied != record.context_digest:
        outcome = ReplayOutcome(
            decision_id=record.decision_id,
            recorded_action=record.action,
            replayed_action="",
            matched=False,
            policy_name=record.policy_name,
            reason="input mismatch: the supplied context differs from the recorded one",
        )
        if strict:
            raise ReplayMismatchError(
                f"Decision {record.decision_id!r} was not made on this context.",
                suggestions=["Replay against the recorded context, or treat the record as a different decision."],
                context={"decision_id": record.decision_id, "expected": record.context_digest, "got": supplied},
            )
        return outcome

    policy = rebuild_policy(record.policy_params)
    replayed = str(policy.chosen_actions(np.asarray([context], dtype=float))[0])
    matched = replayed == record.action
    outcome = ReplayOutcome(
        decision_id=record.decision_id,
        recorded_action=record.action,
        replayed_action=replayed,
        matched=matched,
        policy_name=record.policy_name,
        reason="" if matched else "the stored rule produced a different action",
    )
    if strict and not matched:
        raise ReplayMismatchError(
            f"Replaying decision {record.decision_id!r} produced a different action.",
            suggestions=[
                "The stored rule is not the rule that ran; treat the log as suspect for policy changes.",
            ],
            context={"decision_id": record.decision_id, "recorded": record.action, "replayed": replayed},
        )
    return outcome


@dataclass(frozen=True, slots=True)
class WhatIfResult:
    """A counterfactual evaluation of one decision under an alternative policy."""

    decision_id: str
    recorded_action: str
    alternative_action: str
    differs: bool
    estimated_reward_recorded: float | None
    estimated_reward_alternative: float | None
    is_estimate: bool = True
    caveat: str = "counterfactual values come from the supplied reward model; the alternative was never observed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "recorded_action": self.recorded_action,
            "alternative_action": self.alternative_action,
            "differs": self.differs,
            "estimated_reward_recorded": self.estimated_reward_recorded,
            "estimated_reward_alternative": self.estimated_reward_alternative,
            "is_estimate": self.is_estimate,
            "caveat": self.caveat,
        }


def what_if(
    record: DecisionRecord,
    context: Sequence[float],
    alternative: Policy,
    *,
    reward_model: Any,
) -> WhatIfResult:
    """Compare the recorded action with what ``alternative`` would have chosen.

    The alternative's reward is the reward model's prediction, and the recorded reward is the
    model's prediction for the recorded arm — **not** the observed reward. Comparing an observed
    reward with a predicted one is a common and invalid shortcut, so it is not offered here.
    """
    if not isinstance(record, DecisionRecord):
        raise DecisionLogError("what_if expects a DecisionRecord.")
    if context_digest(context) != record.context_digest:
        raise DecisionLogError(
            f"Decision {record.decision_id!r} was not made on this context.",
            context={"decision_id": record.decision_id},
        )
    predicted = np.asarray(reward_model.predict(np.asarray([context], dtype=float)), dtype=float)
    action_names = tuple(alternative.action_names)
    if predicted.shape != (1, len(action_names)):
        raise DecisionLogError(
            "The reward model must predict one value per action.",
            context={"expected": [1, len(action_names)], "got": list(predicted.shape)},
        )
    if record.action not in action_names:
        raise DecisionLogError(
            "The alternative policy does not cover the recorded action, so the two cannot be compared.",
            context={"recorded_action": record.action, "alternative_actions": list(action_names)},
        )
    alternative_action = str(alternative.chosen_actions(np.asarray([context], dtype=float))[0])
    index = {name: position for position, name in enumerate(action_names)}
    return WhatIfResult(
        decision_id=record.decision_id,
        recorded_action=record.action,
        alternative_action=alternative_action,
        differs=alternative_action != record.action,
        estimated_reward_recorded=float(predicted[0, index[record.action]]),
        estimated_reward_alternative=float(predicted[0, index[alternative_action]]),
    )


@dataclass(frozen=True, slots=True)
class ReplayReport:
    """Aggregate replay result for a whole log.

    ``chain_status`` and ``replayed`` are reported separately on purpose: a log whose rule replay
    succeeds can still have a broken chain, and the two say different things about trust.
    """

    n_records: int
    chain_status: ChainStatus
    chain_broken_at: int | None
    n_replayed: int
    n_matched: int
    mismatches: tuple[str, ...]
    head_digest: str

    @property
    def all_matched(self) -> bool:
        return self.chain_status is ChainStatus.INTACT and self.n_matched == self.n_replayed

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_records": self.n_records,
            "chain_status": self.chain_status.value,
            "chain_broken_at": self.chain_broken_at,
            "n_replayed": self.n_replayed,
            "n_matched": self.n_matched,
            "mismatches": list(self.mismatches),
            "head_digest": self.head_digest,
            "all_matched": self.all_matched,
        }


def replay_log(
    log: ReplayableDecisionLog,
    contexts: Mapping[str, Sequence[float]],
) -> ReplayReport:
    """Replay every decision in ``log`` against ``contexts`` keyed by decision id.

    A decision with no supplied context is counted as replayed-and-mismatched with reason
    "no context supplied", because silently skipping it would overstate coverage.
    """
    if not isinstance(log, ReplayableDecisionLog):
        raise DecisionLogError("replay_log expects a ReplayableDecisionLog.")
    status, broken_at = log.verify_chain()
    replayed = 0
    matched = 0
    mismatches: list[str] = []
    for record in log.records:
        replayed += 1
        context = contexts.get(record.decision_id)
        if context is None:
            mismatches.append(f"{record.decision_id}: no context supplied")
            continue
        outcome = replay_decision(record, context, strict=False)
        if outcome.matched:
            matched += 1
        else:
            mismatches.append(f"{record.decision_id}: {outcome.reason}")
    return ReplayReport(
        n_records=len(log),
        chain_status=status,
        chain_broken_at=broken_at,
        n_replayed=replayed,
        n_matched=matched,
        mismatches=tuple(mismatches),
        head_digest=log.head_digest,
    )


def log_from_decision_log(source: DecisionLog, *, policies: Sequence[Policy] | None = None) -> ReplayableDecisionLog:
    """Seed a replayable log from a bandit :class:`~omniforge.mlops.bandits.DecisionLog`.

    The source log does not carry per-row policies, so ``policies`` must supply exactly one policy
    per row when more than one is given. This conversion exists so the off-policy machinery and the
    replay machinery can share one dataset; it cannot invent the rule that produced each row.
    """
    if not isinstance(source, DecisionLog):
        raise DecisionLogError("log_from_decision_log expects a DecisionLog.")
    if policies is None:
        raise DecisionLogError(
            "A DecisionLog does not record which policy produced each row.",
            suggestions=["Pass one policy per row so each decision stores a re-derivable rule."],
        )
    if len(policies) != source.n_rows:
        raise DecisionLogError(
            "One policy is required per logged row.",
            context={"n_rows": source.n_rows, "n_policies": len(policies)},
        )
    log = ReplayableDecisionLog()
    for index in range(source.n_rows):
        log.record(
            decision_id=f"row-{index}",
            context=[float(value) for value in source.contexts[index]],
            action=str(source.actions[index]),
            propensity=float(source.propensities[index]),
            policy=policies[index],
            reward=float(source.rewards[index]),
        )
    return log
