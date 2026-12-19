"""Contextual bandits and off-policy evaluation for logged decisions.

Off-policy evaluation (OPE) answers a question that is easy to ask and easy to answer wrongly:
*given a log of decisions made by some logging policy, what would a new policy have earned?*
Every estimator in this module is only unbiased under an assumption, and the assumptions are
enforced rather than noted in a docstring.

The assumptions, and what happens when they fail
------------------------------------------------
**Known propensities (positivity).** A logged decision is only usable if the probability the
logging policy assigned to the taken action is known and non-zero. ``require_known_propensities``
rejects a log with any missing or non-positive propensity, because such a row cannot be
reweighted — silently dropping it would bias the estimate toward whichever actions the logging
policy happened to explore.

**Overlap.** IPS-family estimators have finite variance only when the evaluation policy does not
put substantial mass where the logging policy put almost none. A weight of 500 is not evidence
of a good policy; it is evidence of no overlap. ``effective_sample_size`` is reported alongside
every estimate, and an ESS below ``min_effective_sample_size`` raises
:class:`OverlapInsufficientError` rather than returning a confident number built on a handful of
effectively independent samples.

**No unmeasured confounders / correct logging propensities.** Nothing here can test this. It is
an assumption the caller makes, and :class:`PolicyEvaluation` records it in ``assumptions`` so a
downstream reader sees what the number depends on.

Estimators, and their honest trade-offs
---------------------------------------
* ``IPS`` — unbiased when propensities are exact; can have enormous variance.
* ``SNIPS`` — self-normalised IPS; lower variance, **biased** in small samples.
* ``DM`` — direct method from a reward model; low variance, biased when the model is wrong.
* ``DR`` — doubly robust: consistent if *either* the propensities or the reward model is right.
  ``DR`` is the recommendation, but only when the reward model has been validated on data the
  logging policy did not select.

What is not provided
--------------------
No confidence intervals are claimed beyond the reported standard errors, which are the naive
i.i.d. estimates and *understate* uncertainty under adaptive logging. No sequential-decision
(horizon > 1) estimators. No policy optimisation against the OPE objective; :func:`train_bandit`
fits a policy, and evaluating it is a separate, gated step.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.logging import get_logger

logger = get_logger(__name__)


class BanditError(OmniForgeError):
    """Base class for bandit and off-policy evaluation failures."""

    default_error_code = "OmniForge-BANDIT-001"


class PropensityError(BanditError):
    """Raised when a log cannot be reweighted because propensities are missing or invalid."""

    default_error_code = "OmniForge-BANDIT-002"


class OverlapInsufficientError(BanditError):
    """Raised when overlap is too poor for the estimator's variance to be meaningful."""

    default_error_code = "OmniForge-BANDIT-003"


class UnknownActionError(BanditError):
    """Raised when a log or policy references an action outside the declared action set."""

    default_error_code = "OmniForge-BANDIT-004"


class Estimator(StrEnum):
    """Off-policy estimators supported by this module."""

    IPS = "ips"
    SNIPS = "snips"
    DM = "dm"
    DR = "dr"


class PolicyKind(StrEnum):
    """Bandit policy families fitted by :func:`train_bandit`."""

    EPSILON_GREEDY = "epsilon_greedy"
    UCB = "ucb"
    THOMPSON = "thompson"


#: Documented assumptions. Recorded verbatim in every evaluation so a reader knows what the
#: point estimate depends on, and so a change to these assumptions is visible in a diff.
ASSUMPTIONS: tuple[str, ...] = (
    "propensities are the exact probabilities the logging policy assigned",
    "the logging policy had non-zero probability for every action the evaluation policy may take",
    "no unmeasured confounders: reward depends on context and action only",
    "logged rewards are observed for the taken action only",
)


def _digest(payload: Any) -> str:
    return hashlib.sha256(
        b"omniforge-bandit-log-v1|" + json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class DecisionLog:
    """A logged decision dataset for off-policy evaluation.

    Each row is one decision: the context features, the action taken, the propensity the logging
    policy assigned to that action, and the observed reward. Rewards are observed **only** for
    the taken action; a matrix of counterfactual rewards is a simulator, not a log.
    """

    contexts: np.ndarray
    actions: np.ndarray
    propensities: np.ndarray
    rewards: np.ndarray
    action_names: tuple[str, ...]
    feature_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        contexts = np.asarray(self.contexts, dtype=float)
        actions = np.asarray(self.actions)
        propensities = np.asarray(self.propensities, dtype=float)
        rewards = np.asarray(self.rewards, dtype=float)
        if contexts.ndim != 2:
            raise BanditError("contexts must be a 2-D array of shape (n_rows, n_features).")
        rows = contexts.shape[0]
        if rows == 0:
            raise BanditError("A decision log needs at least one row.")
        for name, array in (("actions", actions), ("propensities", propensities), ("rewards", rewards)):
            if array.ndim != 1 or array.shape[0] != rows:
                raise BanditError(
                    f"{name} must be a 1-D array with one entry per row.",
                    context={"expected_rows": rows, "shape": list(array.shape)},
                )
        if not np.all(np.isfinite(contexts)):
            raise BanditError("contexts must be finite; impute or drop rows before logging.")
        if not np.all(np.isfinite(rewards)):
            raise BanditError("rewards must be finite.")
        if not self.action_names:
            raise BanditError("action_names must declare the action set.")
        if len(set(self.action_names)) != len(self.action_names):
            raise BanditError("action_names must be unique.")
        unknown = sorted({str(action) for action in actions} - set(self.action_names))
        if unknown:
            raise UnknownActionError(
                "The log references actions outside the declared action set.",
                suggestions=["Declare every logged action in action_names; do not silently coerce."],
                context={"unknown_actions": unknown, "action_names": list(self.action_names)},
            )
        if not np.isfinite(propensities).all() or np.any(propensities <= 0.0) or np.any(propensities > 1.0):
            raise PropensityError(
                "Every logged propensity must be in (0, 1].",
                suggestions=[
                    "A propensity of 0 means the action could not have been logged and the row cannot be reweighted; "
                    "a propensity above 1 is not a probability.",
                ],
                context={
                    "invalid_rows": int(np.sum(~np.isfinite(propensities) | (propensities <= 0.0) | (propensities > 1.0))),
                    "min": float(propensities.min()),
                    "max": float(propensities.max()),
                },
            )
        object.__setattr__(self, "contexts", contexts)
        object.__setattr__(self, "actions", actions.astype(str))
        object.__setattr__(self, "propensities", propensities)
        object.__setattr__(self, "rewards", rewards)
        if self.feature_names and len(self.feature_names) != contexts.shape[1]:
            raise BanditError("feature_names must match the context width.")
        if not self.feature_names:
            object.__setattr__(self, "feature_names", tuple(f"x{index}" for index in range(contexts.shape[1])))

    @property
    def n_rows(self) -> int:
        return int(self.contexts.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.contexts.shape[1])

    def action_index(self) -> np.ndarray:
        """Integer index of each logged action, for vectorised indexing."""
        lookup = {name: index for index, name in enumerate(self.action_names)}
        return np.array([lookup[str(action)] for action in self.actions], dtype=int)

    def digest(self) -> str:
        """Content digest of the log, so an evaluation can be tied to its exact inputs."""
        return _digest(
            {
                "feature_names": list(self.feature_names),
                "action_names": list(self.action_names),
                "contexts": [[round(float(value), 12) for value in row] for row in self.contexts.tolist()],
                "actions": [str(action) for action in self.actions.tolist()],
                "propensities": [round(float(value), 12) for value in self.propensities.tolist()],
                "rewards": [round(float(value), 12) for value in self.rewards.tolist()],
            }
        )


@dataclass(frozen=True, slots=True)
class Policy:
    """A deterministic-or-stochastic action policy over a known context space.

    ``action_probabilities`` returns a ``(n_rows, n_actions)`` matrix of probabilities for the
    given contexts. Subclasses implement :meth:`_distribution`; validation and normalisation
    happen once here so no estimator has to defend against an unnormalised policy.
    """

    action_names: tuple[str, ...]
    kind: PolicyKind
    params: Mapping[str, Any] = field(default_factory=dict)
    name: str = "policy"

    def __post_init__(self) -> None:
        if not self.action_names:
            raise BanditError("A policy needs a declared action set.")
        if len(set(self.action_names)) != len(self.action_names):
            raise BanditError("A policy's action names must be unique.")
        if not isinstance(self.kind, PolicyKind):
            raise BanditError("Policy.kind must be a PolicyKind.")

    def action_probabilities(self, contexts: np.ndarray) -> np.ndarray:
        """Normalised ``(n_rows, n_actions)`` action probabilities, validated row by row."""
        contexts = np.asarray(contexts, dtype=float)
        if contexts.ndim != 2:
            raise BanditError("contexts must be 2-D.")
        probabilities = np.asarray(self._distribution(contexts), dtype=float)
        expected = (contexts.shape[0], len(self.action_names))
        if probabilities.shape != expected:
            raise BanditError(
                "A policy returned probabilities with the wrong shape.",
                context={"expected": list(expected), "got": list(probabilities.shape), "policy": self.name},
            )
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
            raise BanditError(f"Policy {self.name!r} produced negative or non-finite probabilities.")
        row_sums = probabilities.sum(axis=1)
        if not np.allclose(row_sums, 1.0, atol=1e-9):
            raise BanditError(
                f"Policy {self.name!r} produced rows that do not sum to 1.",
                context={"max_deviation": float(np.max(np.abs(row_sums - 1.0)))},
            )
        return probabilities

    def _distribution(self, contexts: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def chosen_actions(self, contexts: np.ndarray) -> np.ndarray:
        """Greedy action name per row, with ties broken by declared action order."""
        probabilities = self.action_probabilities(contexts)
        return np.array([self.action_names[index] for index in np.argmax(probabilities, axis=1)])


@dataclass(frozen=True, slots=True)
class LinearPolicy(Policy):
    """Linear score policy over context features, with optional exploration.

    Scores are ``contexts @ weights`` (shape ``n_features x n_actions``). ``epsilon`` mixes in
    uniform exploration; ``epsilon=0`` is deterministic and is exactly the case where IPS variance
    explodes against a logging policy with poor overlap.
    """

    weights: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    epsilon: float = 0.0

    def __post_init__(self) -> None:
        # ``super()`` cannot be used here: ``@dataclass(slots=True)`` builds a *new* class object,
        # so the implicit ``__class__`` cell captured at class-body evaluation time would refer to
        # the discarded class and raise "obj must be an instance or subtype of type". Calling the
        # base implementation explicitly is the correct form for a slots dataclass subclass.
        object.__setattr__(self, "kind", PolicyKind.EPSILON_GREEDY)
        Policy.__post_init__(self)
        weights = np.asarray(self.weights, dtype=float)
        if weights.ndim != 2 or weights.shape[1] != len(self.action_names):
            raise BanditError(
                "weights must have shape (n_features, n_actions).",
                context={"shape": list(weights.shape), "n_actions": len(self.action_names)},
            )
        if not 0.0 <= float(self.epsilon) <= 1.0:
            raise BanditError("epsilon must be in [0, 1].")
        object.__setattr__(self, "weights", weights)

    def _distribution(self, contexts: np.ndarray) -> np.ndarray:
        if contexts.shape[1] != self.weights.shape[0]:
            raise BanditError(
                "Context width does not match the policy's weight matrix.",
                context={"context_features": int(contexts.shape[1]), "policy_features": int(self.weights.shape[0])},
            )
        scores = contexts @ self.weights
        probabilities = np.zeros_like(scores, dtype=float)
        # Greedy over the argmax; ties resolve to the first declared action for determinism.
        probabilities[np.arange(scores.shape[0]), np.argmax(scores, axis=1)] = 1.0
        if self.epsilon > 0.0:
            uniform = self.epsilon / probabilities.shape[1]
            probabilities = (1.0 - self.epsilon) * probabilities + uniform
        return probabilities


# ----------------------------------------------------------------------------------------------
# Off-policy estimators
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OffPolicyEstimate:
    """One off-policy estimate with the evidence needed to judge it."""

    estimator: Estimator
    value: float
    standard_error: float
    effective_sample_size: float
    n_rows: int
    max_weight: float
    policy: str
    log_digest: str
    assumptions: tuple[str, ...] = ASSUMPTIONS
    warnings: tuple[str, ...] = ()

    def confidence_interval(self, z: float = 1.96) -> tuple[float, float]:
        """Normal-approximation interval. Understates uncertainty under adaptive logging."""
        half_width = z * self.standard_error
        return (self.value - half_width, self.value + half_width)

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator.value,
            "value": self.value,
            "standard_error": self.standard_error,
            "effective_sample_size": self.effective_sample_size,
            "n_rows": self.n_rows,
            "max_weight": self.max_weight,
            "policy": self.policy,
            "log_digest": self.log_digest,
            "assumptions": list(self.assumptions),
            "warnings": list(self.warnings),
        }


def _importance_weights(log: DecisionLog, policy: Policy) -> np.ndarray:
    """Per-row ``pi_e(a|x) / pi_b(a|x)``, the quantity every IPS-family estimator turns on."""
    probabilities = policy.action_probabilities(log.contexts)[:, [policy.action_names.index(name) for name in log.action_names]]
    action_index = log.action_index()
    target = probabilities[np.arange(log.n_rows), action_index]
    return np.asarray(target / log.propensities, dtype=float)


def effective_sample_size(weights: np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum(w^2)``.

    This is the number of equally-weighted rows with the same estimator variance, so it is the
    honest measure of how much information survived the reweighting.
    """
    weights = np.asarray(weights, dtype=float)
    if weights.size == 0:
        return 0.0
    denominator = float(np.sum(weights**2))
    if denominator <= 0.0:  # pragma: no cover - impossible with positive propensities
        return 0.0
    return float(np.sum(weights) ** 2 / denominator)


def _direct_method_values(log: DecisionLog, policy: Policy, reward_model: Any) -> tuple[np.ndarray, np.ndarray]:
    """Predicted reward per arm from ``reward_model`` and the expectation under ``policy``.

    Returns ``(predicted, expected_under_policy)`` where ``predicted`` is ``(n_rows, n_actions)``.
    A reward model is any object with ``predict(contexts) -> (n_rows, n_actions)``; requiring an
    explicit protocol here keeps the estimator independent of any particular learner.
    """
    predictions = np.asarray(reward_model.predict(log.contexts), dtype=float)
    if predictions.shape != (log.n_rows, len(log.action_names)):
        raise BanditError(
            "A reward model must predict one value per (row, action).",
            context={"expected": [log.n_rows, len(log.action_names)], "got": list(predictions.shape)},
        )
    if not np.all(np.isfinite(predictions)):
        raise BanditError("A reward model produced non-finite predictions.")
    probabilities = policy.action_probabilities(log.contexts)[:, [policy.action_names.index(name) for name in log.action_names]]
    return predictions, np.sum(probabilities * predictions, axis=1)


def evaluate_policy(
    log: DecisionLog,
    policy: Policy,
    *,
    estimator: Estimator = Estimator.DR,
    reward_model: Any = None,
    min_effective_sample_size: float | None = None,
) -> OffPolicyEstimate:
    """Estimate the policy's value from a logged dataset under the documented assumptions.

    Args:
        log: A validated :class:`DecisionLog` with known propensities.
        policy: The evaluation policy.
        estimator: Which estimator to use. ``DM`` and ``DR`` require ``reward_model``.
        reward_model: Object with ``predict(contexts) -> (n_rows, n_actions)``.
        min_effective_sample_size: When given, raise :class:`OverlapInsufficientError` if the
            computed ESS is below it. Defaults to no threshold, but every estimate still reports
            the ESS so a caller can judge overlap themselves.

    Raises:
        OverlapInsufficientError: overlap is too poor for the requested estimator.
        BanditError: a required reward model is missing or malformed.
    """
    if not isinstance(log, DecisionLog):
        raise BanditError("evaluate_policy expects a DecisionLog.")
    if not isinstance(policy, Policy):
        raise BanditError("evaluate_policy expects a Policy.")
    if set(policy.action_names) != set(log.action_names):
        # A policy over a different action set cannot be scored against this log without silently
        # reinterpreting what the actions mean.
        raise UnknownActionError(
            "The evaluation policy's action set differs from the log's.",
            context={
                "policy_actions": list(policy.action_names),
                "log_actions": list(log.action_names),
            },
        )
    if estimator in (Estimator.DM, Estimator.DR) and reward_model is None:
        raise BanditError(
            f"The {estimator.value} estimator needs a reward model.",
            suggestions=["Pass an object with predict(contexts) -> (n_rows, n_actions)."],
        )

    weights = _importance_weights(log, policy)
    ess = effective_sample_size(weights)
    max_weight = float(np.max(weights))
    warnings: list[str] = []
    if ess < 10:
        warnings.append(
            f"effective sample size is {ess:.2f} of {log.n_rows} rows; the estimate rests on very few "
            "effectively independent observations."
        )
    if min_effective_sample_size is not None and ess < min_effective_sample_size:
        raise OverlapInsufficientError(
            "Overlap between the logging and evaluation policies is too poor to estimate a value.",
            suggestions=[
                "Log with more exploration, or evaluate a policy closer to the logging policy.",
                "Report effective sample size alongside any off-policy number.",
            ],
            context={
                "effective_sample_size": ess,
                "min_effective_sample_size": min_effective_sample_size,
                "n_rows": log.n_rows,
                "policy": policy.name,
            },
        )

    if estimator is Estimator.IPS:
        terms = weights * log.rewards
        value = float(np.mean(terms))
        standard_error = float(np.std(terms, ddof=1) / math.sqrt(log.n_rows)) if log.n_rows > 1 else 0.0
    elif estimator is Estimator.SNIPS:
        total = float(np.sum(weights))
        if total <= 0.0:  # pragma: no cover - positive propensities make this impossible
            raise BanditError("Self-normalised weights summed to zero.")
        normalised = weights / total
        terms = normalised * log.rewards
        value = float(np.sum(terms))
        # Delta-method influence, with the sample-variance correction n/(n-1).
        standard_error = (
            float(np.linalg.norm(normalised * (log.rewards - value)) * math.sqrt(log.n_rows / (log.n_rows - 1)))
            if log.n_rows > 1 else 0.0
        )
        warnings.append("SNIPS is biased in small samples; it trades bias for lower variance than IPS.")
    elif estimator is Estimator.DM:
        _predicted, expected = _direct_method_values(log, policy, reward_model)
        value = float(np.mean(expected))
        standard_error = float(np.std(expected, ddof=1) / math.sqrt(log.n_rows)) if log.n_rows > 1 else 0.0
        warnings.append("DM is biased whenever the reward model is misspecified; it does not use propensities.")
    elif estimator is Estimator.DR:
        predicted, expected = _direct_method_values(log, policy, reward_model)
        action_index = log.action_index()
        observed_prediction = predicted[np.arange(log.n_rows), action_index]
        # Doubly-robust correction: only the residual the model got wrong is reweighted.
        correction = weights * (log.rewards - observed_prediction)
        terms = expected + correction
        value = float(np.mean(terms))
        standard_error = float(np.std(terms, ddof=1) / math.sqrt(log.n_rows)) if log.n_rows > 1 else 0.0
        warnings.append(
            "DR is consistent only if the propensities or the reward model is correct; it cannot detect "
            "which assumption holds."
        )
    else:  # pragma: no cover - enum exhaustiveness
        raise BanditError(f"Unsupported estimator {estimator!r}.")

    if max_weight > 50.0:
        warnings.append(
            f"maximum importance weight is {max_weight:.1f}; a single row dominates the estimate and "
            "overlap is weak."
        )
    logger.info(
        "off_policy_evaluated",
        estimator=estimator.value,
        policy=policy.name,
        value=value,
        effective_sample_size=ess,
    )
    return OffPolicyEstimate(
        estimator=estimator,
        value=value,
        standard_error=standard_error,
        effective_sample_size=ess,
        n_rows=log.n_rows,
        max_weight=max_weight,
        policy=policy.name,
        log_digest=log.digest(),
        warnings=tuple(warnings),
    )


def compare_estimators(
    log: DecisionLog,
    policy: Policy,
    *,
    reward_model: Any = None,
    min_effective_sample_size: float | None = None,
) -> dict[Estimator, OffPolicyEstimate]:
    """Run every estimator the inputs support.

    Reporting one estimator invites cherry-picking. When the four agree, the number is credible;
    when IPS and DM disagree by far more than their standard errors, the reward model and the
    propensities disagree and neither number should be trusted alone.
    """
    if not isinstance(log, DecisionLog):
        raise BanditError("compare_estimators expects a DecisionLog.")
    available = [Estimator.IPS, Estimator.SNIPS]
    if reward_model is not None:
        available.extend([Estimator.DM, Estimator.DR])
    return {
        estimator: evaluate_policy(
            log,
            policy,
            estimator=estimator,
            reward_model=reward_model,
            min_effective_sample_size=min_effective_sample_size,
        )
        for estimator in available
    }


# ----------------------------------------------------------------------------------------------
# Policy fitting
# ----------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BanditFit:
    """A fitted policy plus the history that produced it."""

    policy: Policy
    kind: PolicyKind
    n_rounds: int
    total_reward: float
    mean_reward: float
    selection_counts: Mapping[str, int]
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "policy": self.policy.name,
            "n_rounds": self.n_rounds,
            "total_reward": self.total_reward,
            "mean_reward": self.mean_reward,
            "selection_counts": dict(sorted(self.selection_counts.items())),
            "seed": self.seed,
        }


def _context_arms(arms: np.ndarray, contexts: np.ndarray) -> np.ndarray:
    """``(n_rows, n_actions)`` expected reward matrix from a simulator."""
    expected = np.asarray(arms, dtype=float)
    if expected.ndim != 3 or expected.shape[0] != contexts.shape[0]:
        raise BanditError(
            "The simulator must return shape (n_rows, n_actions, n_features) or a callable of (contexts, arm).",
            context={"got": list(expected.shape), "context_rows": int(contexts.shape[0])},
        )
    return np.asarray(np.einsum("naf,nf->na", expected, contexts), dtype=float)


def simulate_bandit(
    *,
    contexts: np.ndarray,
    arm_weights: np.ndarray,
    kind: PolicyKind = PolicyKind.THOMPSON,
    n_initial: int = 10,
    epsilon: float = 0.1,
    exploration: float = 1.0,
    seed: int = 0,
    noise_std: float = 1.0,
    action_names: Sequence[str] | None = None,
) -> BanditFit:
    """Run a bandit against a known linear simulator and return the fitted policy.

    The simulator is ``reward = contexts @ arm_weights[arm] + noise``, so the truly optimal arm
    for every context is computable and the fitted policy can be checked against it by an
    independent oracle rather than against its own history.

    Args:
        contexts: One row of context features per round.
        arm_weights: ``(n_actions, n_features)`` true reward weights per arm.
        kind: Which exploration strategy to run.
        n_initial: Rounds spent pulling every arm once (needed by all three strategies).
        epsilon: Exploration rate for epsilon-greedy.
        exploration: UCB exploration coefficient, or Thompson prior scale.
        seed: RNG seed; the whole run is a deterministic function of it.
        noise_std: Standard deviation of the simulated reward noise.
        action_names: Optional names; defaults to ``a0..a{n-1}``.
    """
    contexts = np.asarray(contexts, dtype=float)
    weights = np.asarray(arm_weights, dtype=float)
    if contexts.ndim != 2:
        raise BanditError("contexts must be 2-D.")
    if weights.ndim != 2 or weights.shape[1] != contexts.shape[1]:
        raise BanditError(
            "arm_weights must have shape (n_actions, n_features) matching the context width.",
            context={"arm_weights": list(weights.shape), "context_width": int(contexts.shape[1])},
        )
    rounds, n_actions = contexts.shape[0], weights.shape[0]
    if rounds <= n_actions:
        raise BanditError("The simulator needs more rounds than arms so every arm can be initialized.")
    if noise_std < 0.0:
        raise BanditError("noise_std must be non-negative.")
    names = tuple(action_names) if action_names is not None else tuple(f"a{index}" for index in range(n_actions))
    if len(names) != n_actions:
        raise BanditError("action_names must match the number of arms.")

    rng = np.random.default_rng(seed)
    expected_reward = contexts @ weights.T
    # Ridge-regularised least squares per arm, accumulated in closed form. The prior keeps the
    # design matrix invertible before an arm has been pulled in many contexts.
    ridge = 1.0
    gram = ridge * np.eye(contexts.shape[1])
    per_arm_inverse = [np.linalg.inv(gram).copy() for _ in range(n_actions)]
    per_arm_theta = [np.zeros(contexts.shape[1]) for _ in range(n_actions)]
    counts = np.zeros(n_actions, dtype=int)
    total_reward = 0.0
    posterior_sd = np.sqrt(1.0 / exploration) if exploration > 0 else 1.0

    for round_index in range(rounds):
        context = contexts[round_index]
        if round_index < n_actions:
            action = round_index  # one forced pull per arm before any exploitation
        elif kind is PolicyKind.EPSILON_GREEDY:
            if rng.random() < epsilon:
                action = int(rng.integers(n_actions))
            else:
                scores = [float(context @ theta) for theta in per_arm_theta]
                action = int(np.argmax(scores))
        elif kind is PolicyKind.UCB:
            scores = []
            for arm in range(n_actions):
                if counts[arm] == 0:
                    scores.append(math.inf)
                    continue
                inverse = per_arm_inverse[arm]
                variance = float(context @ inverse @ context)
                bonus = exploration * math.sqrt(max(variance, 0.0) * math.log(round_index + 1))
                scores.append(float(context @ per_arm_theta[arm]) + bonus)
            action = int(np.argmax(scores))
        elif kind is PolicyKind.THOMPSON:
            samples = []
            for arm in range(n_actions):
                inverse = per_arm_inverse[arm]
                covariance = posterior_sd * noise_std * inverse
                # Symmetrise for numerical safety before the Cholesky factorisation.
                covariance = (covariance + covariance.T) / 2.0
                sample = rng.multivariate_normal(per_arm_theta[arm], covariance)
                samples.append(float(context @ sample))
            action = int(np.argmax(samples))
        else:  # pragma: no cover - enum exhaustiveness
            raise BanditError(f"Unsupported policy kind {kind!r}.")

        observed = float(expected_reward[round_index, action] + rng.normal(0.0, noise_std))
        total_reward += observed
        counts[action] += 1
        # Sherman-Morrison/Bartlett update of the inverse design matrix and the ridge estimator.
        inverse = per_arm_inverse[action]
        denominator = 1.0 + float(context @ inverse @ context)
        inverse = inverse - np.outer(inverse @ context, context @ inverse) / denominator
        per_arm_inverse[action] = inverse
        # theta = (X'X)^-1 X'y maintained incrementally.
        per_arm_theta[action] = per_arm_theta[action] + inverse @ context * (
            observed - float(context @ per_arm_theta[action])
        )

    policy = LinearPolicy(
        action_names=names,
        kind=PolicyKind.EPSILON_GREEDY,
        weights=np.column_stack(per_arm_theta),
        epsilon=0.0,
        name=f"{kind.value}-fitted",
    )
    return BanditFit(
        policy=policy,
        kind=kind,
        n_rounds=rounds,
        total_reward=total_reward,
        mean_reward=total_reward / rounds,
        selection_counts={names[index]: int(counts[index]) for index in range(n_actions)},
        seed=seed,
    )


def simulate_decision_log(
    *,
    contexts: np.ndarray,
    arm_weights: np.ndarray,
    logging_policy: Policy,
    noise_std: float = 1.0,
    seed: int = 0,
) -> DecisionLog:
    """Generate a realistic decision log from a known logging policy and linear simulator.

    The returned log carries the *true* propensities the logging policy assigned, which is the
    only situation in which off-policy estimates can be checked against ground truth. It exists
    so the estimators can be validated against a Monte-Carlo oracle rather than against
    themselves; it is not a substitute for a real log, where propensities are only recorded, never
    known.
    """
    contexts = np.asarray(contexts, dtype=float)
    weights = np.asarray(arm_weights, dtype=float)
    if contexts.ndim != 2 or weights.ndim != 2 or weights.shape[1] != contexts.shape[1]:
        raise BanditError("contexts and arm_weights have inconsistent shapes.")
    if set(logging_policy.action_names) != {f"a{index}" for index in range(weights.shape[0])}:
        raise BanditError("The logging policy's action names must match a0..a{n-1} for this simulator.")
    probabilities = logging_policy.action_probabilities(contexts)
    rng = np.random.default_rng(seed)
    expected_reward = contexts @ weights.T
    actions: list[str] = []
    propensities: list[float] = []
    rewards: list[float] = []
    for row in range(contexts.shape[0]):
        action_index = int(rng.choice(weights.shape[0], p=probabilities[row]))
        actions.append(f"a{action_index}")
        propensities.append(float(probabilities[row, action_index]))
        rewards.append(float(expected_reward[row, action_index] + rng.normal(0.0, noise_std)))
    return DecisionLog(
        contexts=contexts,
        actions=np.array(actions),
        propensities=np.array(propensities),
        rewards=np.array(rewards),
        action_names=tuple(f"a{index}" for index in range(weights.shape[0])),
    )
