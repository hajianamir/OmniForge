"""Resource-comparable ASHA, Hyperband, and BOHB ask/tell schedulers."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp, ndtr, ndtri

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import rng_for_seed

type Scalar = str | bool | int | float
Strategy = Literal["asha", "hyperband", "bohb"]
RunStatus = Literal["completed", "failed", "early_stopped", "timed_out"]
Proposal = Literal["random", "density"]


def _index(x: int, lower: int, upper: int, name: str) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or not lower <= x <= upper:
        raise DataValidationError(f"{name} must be an integer between {lower} and {upper}.")
    return int(x)


def _real(x: float, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real):
        raise DataValidationError(f"{name} must be finite and numeric.")
    try:
        v = float(x)
    except (ValueError, OverflowError) as exc:
        raise DataValidationError(f"{name} exceeds the numeric range.") from exc
    if not math.isfinite(v):
        raise DataValidationError(f"{name} must be finite and numeric.")
    return v


@dataclass(frozen=True, slots=True)
class FloatRange:
    low: float
    high: float
    log: bool = False

    def __post_init__(self) -> None:
        lo, hi = _real(self.low, "Range minimum"), _real(self.high, "Range maximum")
        if (
            not isinstance(self.log, bool)
            or lo >= hi
            or not math.isfinite(hi - lo)
            or (self.log and (lo <= 0 or math.log(lo) == math.log(hi)))
        ):
            raise DataValidationError("Float ranges require ordered finite bounds and positive bounds for log scaling.")
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)

    def _decode(self, z: float) -> float:
        if self.log:
            return min(self.high, max(self.low, math.exp((1 - z) * math.log(self.low) + z * math.log(self.high))))
        return (1 - z) * self.low + z * self.high


@dataclass(frozen=True, slots=True)
class Choice:
    values: tuple[Scalar, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.values, tuple)
            or not 2 <= len(self.values) <= 256
            or any(
                type(v) not in (str, bool, int, float) or (type(v) is float and not math.isfinite(v))
                for v in self.values
            )
            or len(set(self.values)) != len(self.values)
        ):
            raise DataValidationError("Choice requires 2 to 256 distinct finite scalar values.")


@dataclass(frozen=True, slots=True)
class Fidelity:
    """One resource unit and one unchanged model-selection split for this study."""

    unit: Literal["epochs", "optimizer_steps", "samples", "trees"]
    minimum: int
    maximum: int
    split_digest: str
    reduction: int = 3

    def __post_init__(self) -> None:
        if self.unit not in ("epochs", "optimizer_steps", "samples", "trees"):
            raise DataValidationError("Fidelity must use a comparable training resource, not elapsed wall time.")
        lo = _index(self.minimum, 1, 1_000_000_000, "Minimum resource")
        hi = _index(self.maximum, lo, 1_000_000_000, "Maximum resource")
        eta = _index(self.reduction, 2, 10, "Reduction factor")
        levels = 1
        while lo < hi:
            lo *= eta
            levels += 1
        if lo != hi or levels > 9:
            raise DataValidationError("Maximum resource must equal minimum × reduction**s, at no more than nine rungs.")
        if (
            not isinstance(self.split_digest, str)
            or len(self.split_digest) != 64
            or any(c not in "0123456789abcdef" for c in self.split_digest)
        ):
            raise DataValidationError("Freeze the selection split and supply its lowercase SHA-256 digest.")
        # Convert NumPy scalar configuration to native Python arithmetic.
        object.__setattr__(self, "minimum", int(self.minimum))
        object.__setattr__(self, "maximum", hi)
        object.__setattr__(self, "reduction", eta)

    @property
    def resources(self) -> tuple[int, ...]:
        r = self.minimum
        result = [r]
        while r < self.maximum:
            r *= self.reduction
            result.append(r)
        return tuple(result)


@dataclass(frozen=True, slots=True)
class FidelityBracket:
    index: int
    resources: tuple[int, ...]
    initial_trials: int


def hyperband_brackets(fidelity: Fidelity) -> tuple[FidelityBracket, ...]:
    """Integer form of Hyperband Algorithm 1, most exploratory bracket first."""
    levels = fidelity.resources
    depth = len(levels) - 1
    eta = fidelity.reduction
    return tuple(
        FidelityBracket(i, levels[i:], ((depth + 1) * eta**s + s) // (s + 1))
        for i, s in enumerate(range(depth, -1, -1))
    )


@dataclass(frozen=True, slots=True)
class FidelityJob:
    job_id: int
    trial_id: int
    bracket: int
    parameters: tuple[tuple[str, Scalar], ...]
    proposal: Proposal
    resource_unit: str
    previous_resource: int
    resource: int
    split_digest: str
    deadline: float | None


@dataclass(frozen=True, slots=True)
class FidelityRecord:
    job: FidelityJob
    status: RunStatus
    loss: float | None


@dataclass(slots=True)
class _Rung:
    resource: int
    queued: list[int] = field(default_factory=list)
    active: set[int] = field(default_factory=set)
    completed: dict[int, float] = field(default_factory=dict)
    promoted: set[int] = field(default_factory=set)
    sealed: bool = False


@dataclass(slots=True)
class _BracketState:
    plan: FidelityBracket
    rungs: list[_Rung]
    started: int = 0


class _DensityProposer:
    """BOHB's budget-conditioned good/bad factorized KDE acquisition."""

    def __init__(self, space: Mapping[str, FloatRange | Choice], seed: int) -> None:
        if not isinstance(space, Mapping) or not 1 <= len(space) <= 32:
            raise DataValidationError("Search space must declare 1 to 32 named parameters.")
        if any(
            not isinstance(k, str) or not k.strip() or not isinstance(d, (FloatRange, Choice)) for k, d in space.items()
        ):
            raise DataValidationError("Search requires named FloatRange or Choice parameters.")
        self.spec = tuple(sorted(space.items()))
        self.rng = rng_for_seed(seed)
        self.min_points = len(self.spec) + 1

    def _prior(self) -> NDArray[np.float64]:
        return np.array(
            [
                self.rng.random() if isinstance(d, FloatRange) else self.rng.integers(len(d.values))
                for _, d in self.spec
            ],
            dtype=float,
        )

    def _bandwidth(self, matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(
            np.maximum(1e-3, 1.06 * matrix.std(axis=0, ddof=1) * len(matrix) ** (-1 / (4 + len(self.spec)))),
            dtype=float,
        )

    def _density(
        self, candidates: NDArray[np.float64], support: NDArray[np.float64], bandwidth: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        terms = np.zeros((len(candidates), len(support)))
        for j, (_, dim) in enumerate(self.spec):
            z = candidates[:, j, None]
            center = support[None, :, j]
            h = bandwidth[j]
            if isinstance(dim, FloatRange):
                norm = ndtr((1 - center) / h) - ndtr(-center / h)
                terms += -0.5 * ((z - center) / h) ** 2 - np.log(h * math.sqrt(2 * math.pi) * norm)
            else:
                mix = min(0.9, h)
                terms += np.log((1 - mix) * (z == center) + mix / len(dim.values))
        return np.asarray(logsumexp(terms, axis=1) - math.log(len(support)), dtype=float)

    def propose(
        self, history: dict[int, dict[int, float]], vectors: dict[int, NDArray[np.float64]], *, model_based: bool
    ) -> tuple[NDArray[np.float64], Proposal]:
        eligible = [budget for budget, obs in history.items() if len(obs) >= 2 * self.min_points]
        if not model_based or not eligible or self.rng.random() < 1 / 3:
            return self._prior(), "random"
        observations = history[max(eligible)]
        order = sorted(observations, key=lambda i: (observations[i], i))
        top = max(self.min_points, math.ceil(0.15 * len(order)))
        good = np.stack([vectors[i] for i in order[:top]])
        bad = np.stack([vectors[i] for i in order[top:]])
        hg, hb = self._bandwidth(good), self._bandwidth(bad)
        draws = good[self.rng.integers(len(good), size=64)].copy()
        for j, (_, dim) in enumerate(self.spec):
            if isinstance(dim, FloatRange):
                h = hg[j] * 3.0
                center = draws[:, j].copy()
                lo, hi = ndtr(-center / h), ndtr((1 - center) / h)
                u = lo + (hi - lo) * self.rng.random(len(draws))
                draws[:, j] = np.clip(center + h * ndtri(u), 0, 1)
            else:
                change = self.rng.random(len(draws)) < min(0.9, 3 * hg[j])
                draws[change, j] = self.rng.integers(len(dim.values), size=int(change.sum()))
        acquisition = self._density(draws, good, hg) - self._density(draws, bad, hb)
        return draws[int(np.argmax(acquisition))], "density"

    def decode(self, vector: NDArray[np.float64]) -> tuple[tuple[str, Scalar], ...]:
        return tuple(
            (key, dim._decode(float(z)) if isinstance(dim, FloatRange) else dim.values[int(z)])
            for (key, dim), z in zip(self.spec, vector, strict=True)
        )


class MultiFidelityScheduler:
    """In-memory ask/tell coordinator; worker owns data, fitting and checkpoints.

    Report minimization losses at the exact cumulative resource and same frozen
    validation split. Promote using the same trial/configuration; resume at
    previous_resource (or retrain to the target and account for repeated work
    externally). The protocol validates reported provenance, not worker honesty.
    ASHA uses asynchronous promotion; Hyperband and BOHB use bracket barriers.
    Deadlines retire the lease; workers must stop their own training processes.
    Calls from one coordinator must be serialized.
    """

    def __init__(
        self,
        space: Mapping[str, FloatRange | Choice],
        *,
        fidelity: Fidelity,
        strategy: Strategy,
        initial_trials: int | None = None,
        timeout: float | None = None,
        random_seed: int = 42,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(fidelity, Fidelity) or strategy not in ("asha", "hyperband", "bohb"):
            raise DataValidationError("Provide a fidelity specification and an ASHA, Hyperband or BOHB strategy.")
        self.strategy = strategy
        self.fidelity = fidelity
        self._timeout = None if timeout is None else _real(timeout, "Lease timeout")
        if self._timeout is not None and self._timeout <= 0:
            raise DataValidationError("Lease timeout must be strictly positive.")
        plans: tuple[FidelityBracket, ...]
        if strategy == "asha":
            n = 27 if initial_trials is None else _index(initial_trials, 1, 10_000, "Initial trials")
            plans = (FidelityBracket(0, fidelity.resources, n),)
        elif initial_trials is not None:
            raise DataValidationError("Hyperband fixes each initial cohort size by bracket.")
        else:
            plans = hyperband_brackets(fidelity)
            if sum(p.initial_trials for p in plans) > 10_000:
                raise DataValidationError("Hyperband plan exceeds the 10,000 trial limit.")
        self.brackets = plans
        self._brackets = [_BracketState(p, [_Rung(r) for r in p.resources]) for p in plans]
        self._clock = clock
        self._tick = -math.inf
        self._proposer = _DensityProposer(space, random_seed)
        self._vectors: dict[int, NDArray[np.float64]] = {}
        self._proposals: dict[int, Proposal] = {}
        self._history: dict[int, dict[int, float]] = {}
        self._active: dict[int, tuple[FidelityJob, int]] = {}
        self._records: list[FidelityRecord] = []
        self._issued = 0

    @property
    def records(self) -> tuple[FidelityRecord, ...]:
        return tuple(self._records)

    @property
    def best(self) -> FidelityRecord | None:
        """Best completed record at the maximum resource; no low-fidelity winner."""
        return min(
            (r for r in self._records if r.job.resource == self.fidelity.maximum and r.loss is not None),
            key=lambda r: (float(r.loss) if r.loss is not None else math.inf, r.job.trial_id),
            default=None,
        )

    @property
    def done(self) -> bool:
        return not self._active and all(b.rungs[-1].sealed for b in self._brackets)

    def _eligible(self, rung: _Rung) -> list[int]:
        quota = len(rung.completed) // self.fidelity.reduction
        capacity = quota - len(rung.promoted)
        if capacity <= 0:
            return []
        ranked = sorted(rung.completed, key=lambda t: (rung.completed[t], t))[:quota]
        return [t for t in ranked if t not in rung.promoted][:capacity]

    def _progress(self, bracket: _BracketState) -> None:
        for i, rung in enumerate(bracket.rungs):
            predecessor_done = bracket.rungs[i - 1].sealed if i else bracket.started == bracket.plan.initial_trials
            completed_rung = predecessor_done and not rung.active and not rung.queued
            if completed_rung:
                if i < len(bracket.rungs) - 1:
                    selected = self._eligible(rung)
                    rung.promoted.update(selected)
                    bracket.rungs[i + 1].queued.extend(selected)
                rung.sealed = True

    def _finish(self, job_id: int, status: RunStatus, loss: float | None) -> FidelityRecord:
        job, level = self._active.pop(job_id)
        bracket = self._brackets[job.bracket]
        rung = bracket.rungs[level]
        rung.active.remove(job_id)
        if loss is not None:
            rung.completed[job.trial_id] = loss
            self._history.setdefault(job.resource, {})[job.trial_id] = loss
        record = FidelityRecord(job, status, loss)
        self._records.append(record)
        self._progress(bracket)
        return record

    def _time(self) -> float:
        now = _real(self._clock(), "Coordinator clock")
        if now < self._tick:
            raise DataValidationError("Coordinator clock must be monotonic.")
        self._tick = now
        return now

    def _expire(self, now: float) -> tuple[FidelityRecord, ...]:
        expired = [j for j, (job, _) in self._active.items() if job.deadline is not None and now >= job.deadline]
        return tuple(self._finish(j, "timed_out", None) for j in expired)

    def expire(self) -> tuple[FidelityRecord, ...]:
        """Retire all elapsed leases and release available scheduling capacity."""
        return self._expire(self._time())

    def ask(self) -> FidelityJob | None:
        """Lease one job, preferring promotions; None may mean waiting, not done."""
        now = self._time()
        self._expire(now)
        deadline = None if self._timeout is None else now + self._timeout
        if deadline is not None and (not math.isfinite(deadline) or deadline <= now):
            raise DataValidationError("Lease deadline exceeds the usable clock precision.")
        for bracket in self._brackets:
            for level in range(len(bracket.rungs) - 1, 0, -1):
                rung = bracket.rungs[level]
                if rung.queued:
                    return self._lease(bracket, level, rung.queued.pop(0), deadline)
                if self.strategy == "asha" and not bracket.rungs[level - 1].sealed:
                    predecessor = bracket.rungs[level - 1]
                    candidates = self._eligible(predecessor)
                    if candidates:
                        trial = candidates[0]
                        predecessor.promoted.add(trial)
                        return self._lease(bracket, level, trial, deadline)
        for bracket in self._brackets:
            if bracket.started < bracket.plan.initial_trials:
                trial = len(self._vectors) + 1
                vector, proposal = self._proposer.propose(
                    self._history, self._vectors, model_based=self.strategy == "bohb"
                )
                self._vectors[trial], self._proposals[trial] = vector, proposal
                bracket.started += 1
                return self._lease(bracket, 0, trial, deadline)
        return None

    def _lease(self, bracket: _BracketState, level: int, trial: int, deadline: float | None) -> FidelityJob:
        self._issued += 1
        rung = bracket.rungs[level]
        job = FidelityJob(
            self._issued,
            trial,
            bracket.plan.index,
            self._proposer.decode(self._vectors[trial]),
            self._proposals[trial],
            self.fidelity.unit,
            bracket.rungs[level - 1].resource if level else 0,
            rung.resource,
            self.fidelity.split_digest,
            deadline,
        )
        rung.active.add(job.job_id)
        self._active[job.job_id] = (job, level)
        return job

    def tell(self, job: FidelityJob, loss: float, *, consumed_resource: int, split_digest: str) -> FidelityRecord:
        """Accept a single completed evaluation at its leased fidelity and split."""
        self.expire()
        self._require_lease(job)
        if (
            _index(consumed_resource, 1, self.fidelity.maximum, "Consumed resource") != job.resource
            or split_digest != job.split_digest
        ):
            raise DataValidationError("Evaluation must use the leased target resource and unchanged validation split.")
        return self._finish(job.job_id, "completed", _real(loss, "Validation loss"))

    def stop(self, job: FidelityJob, *, reason: Literal["failed", "early_stopped"]) -> FidelityRecord:
        """Record a failed or stopped worker without admitting a partial loss."""
        self.expire()
        self._require_lease(job)
        if reason not in ("failed", "early_stopped"):
            raise DataValidationError("Stop reason must be failed or early_stopped.")
        return self._finish(job.job_id, reason, None)

    def _require_lease(self, job: FidelityJob) -> None:
        if not isinstance(job, FidelityJob) or job.job_id not in self._active or self._active[job.job_id][0] != job:
            raise DataValidationError("The job lease is stale, expired or unknown.")
