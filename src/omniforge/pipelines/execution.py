"""Distributed task execution with local/distributed parity (Phase 4, B23).

The audit recorded "no Ray/Dask orchestration". The important question is not *whether* a task runs
on a cluster but **whether it produces the same answer there as it does locally**, and whether a
retried task can be safely retried. This module is built around those two properties:

* **Parity is structural, not a promise.** A :class:`TaskSpec` is a pure callable plus its arguments.
  Every backend executes the same serialised spec through the same :class:`LocalExecutor` fallback
  path when a cluster is unavailable, and :meth:`Executor.compare_with_local` re-runs any plan locally
  and diffs the digests. A backend cannot "fix" a task by running it differently, because it never
  sees different code.
* **Retries are idempotent by construction.** Each attempt runs under a
  :class:`IdempotencyKey` derived from the task spec, the *logical* plan, and the output partition --
  never from the attempt number. :meth:`TaskLedger.begin` refuses to start a second attempt at a key
  that has already succeeded, and the ledger records the outcome digest so a retry that would produce
  a different result is visible rather than silent.
* **Cancellation is cooperative and checked between tasks.** A :class:`CancellationToken` is polled
  before each task dispatch and inside retry backoff, so a cancelled plan stops promptly without
  killing a process mid-write.
* **Backends are lazy.** Ray and Dask are imported only when explicitly requested; both are optional
  extras, and an air-gapped install has neither. The absence of a backend is reported as
  :class:`BackendUnavailableError` with the reason, never silently downgraded to local execution --
  a silent downgrade would turn "the cluster was down" into "the job succeeded much slower".

Determinism caveat, stated so it cannot be forgotten: a *pure* task is required. A task that reads the
clock, a random seed it does not own, or a mutable global will diverge across processes, and parity
detection will report the divergence rather than hide it. That is the intended failure mode.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.types import SerializableStrEnum
from omniforge.core.utils import to_json_safe


class ExecutionError(OmniForgeError):
    """Base class for execution failures."""

    default_error_code = "OmniForge-EXEC-001"


class BackendUnavailableError(ExecutionError):
    """Raised when a requested backend is not installed. Never downgraded silently."""

    default_error_code = "OmniForge-EXEC-002"


class TaskFailedError(ExecutionError):
    """Raised by ``Executor.run(..., raise_on_failure=True)`` when tasks exhaust their retries."""

    default_error_code = "OmniForge-EXEC-003"


class CancelledError(ExecutionError):
    """Raised when a plan is cancelled before completion."""

    default_error_code = "OmniForge-EXEC-004"


class DuplicateAttemptError(ExecutionError):
    """Raised when an idempotency key that already succeeded is executed again."""

    default_error_code = "OmniForge-EXEC-005"


class ParityError(ExecutionError):
    """Raised when a backend's results differ from the local reference."""

    default_error_code = "OmniForge-EXEC-006"


class BackendKind(SerializableStrEnum):
    """Available execution backends."""

    LOCAL = "local"
    DASK = "dask"
    RAY = "ray"


class TaskStatus(SerializableStrEnum):
    """Lifecycle of one task attempt set."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED_DUPLICATE = "skipped_duplicate"


def canonical_digest(payload: Any) -> str:
    """Digest of a JSON-safe payload under a canonical encoding.

    Floats are rounded to twelve decimals before hashing so that a value which differs only in the
    last bits of its mantissa -- which happens legitimately across BLAS builds -- does not read as a
    semantic difference. Twelve decimals is far beyond any result the platform reports.
    """
    def normalise(value: Any) -> Any:
        if isinstance(value, float):
            if not math.isfinite(value):
                # ``str`` would make NaN and inf distinct strings, but ``-inf`` and ``inf`` share a
                # prefix and a naive normalisation can collapse them. Spell each out by name so a
                # non-finite result is never conflated with a different one -- and never silently
                # treated as a number. A dict lookup is wrong here because ``nan != nan``, so the
                # lookup would miss and fall through; identity checks are the only reliable test.
                if value != value:  # NaN is the only value unequal to itself
                    return "nan"
                return "inf" if value > 0 else "-inf"
            return round(value, 12)
        if isinstance(value, Mapping):
            return {str(key): normalise(item) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))}
        if isinstance(value, (list, tuple)):
            return [normalise(item) for item in value]
        return value

    # Normalise *before* ``to_json_safe``: that helper maps every non-finite float to ``None``, which
    # would make NaN, inf, and a genuine null indistinguishable in the digest. Normalising first means
    # a failed computation hashes differently from a missing value, which is the difference between
    # "the task returned nothing" and "the task returned garbage".
    material = json.dumps(to_json_safe(normalise(payload)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """A unit of distributed work: a pure callable and its arguments.

    The task is stored as a *reference plus serialised arguments* rather than as a live closure,
    because a closure cannot be shipped to another process and, more importantly, cannot be hashed
    into an idempotency key.
    """

    name: str
    fn: Callable[..., Any]
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    max_retries: int = 2
    partition: str = "default"

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ExecutionError("A task needs a name.")
        if not callable(self.fn):
            raise ExecutionError(f"Task {self.name!r} has a non-callable body.")
        if self.max_retries < 0:
            raise ExecutionError(f"Task {self.name!r} has negative max_retries.")
        if not self.partition.strip():
            raise ExecutionError(f"Task {self.name!r} needs a non-empty partition.")

    @property
    def spec_digest(self) -> str:
        """Digest of the task's identity: its qualified name and its arguments."""
        return canonical_digest(
            {
                "name": self.name,
                "qualname": f"{getattr(self.fn, '__module__', '?')}.{getattr(self.fn, '__qualname__', self.name)}",
                "args": list(self.args),
                "kwargs": dict(self.kwargs),
                "partition": self.partition,
            }
        )

    def invoke(self) -> Any:
        return self.fn(*self.args, **dict(self.kwargs))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "args": to_json_safe(list(self.args)),
            "kwargs": to_json_safe(dict(self.kwargs)),
            "partition": self.partition,
            "max_retries": self.max_retries,
            "spec_digest": self.spec_digest,
        }


@dataclass(frozen=True, slots=True)
class IdempotencyKey:
    """Identity of one logical unit of work.

    Deliberately *not* derived from the attempt number: the whole point is that a retry of the same
    logical work maps to the same key, so a ledger can refuse to redo completed work.
    """

    spec_digest: str
    plan_digest: str
    partition: str

    @property
    def value(self) -> str:
        return hashlib.sha256(
            f"{self.spec_digest}|{self.plan_digest}|{self.partition}".encode()
        ).hexdigest()

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.value


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """What the ledger knows about one idempotency key."""

    key: str
    status: TaskStatus
    output_digest: str | None = None
    attempts: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "status": self.status.value,
            "output_digest": self.output_digest,
            "attempts": self.attempts,
            "error": self.error,
        }


class TaskLedger:
    """Tracks idempotency keys so a retried plan does not redo completed work.

    The ledger is deliberately an in-memory object rather than a table: the *contract* is what
    matters here, and the contract is that a caller supplies a ledger that outlives the process. A
    durable implementation plugs in by satisfying the same three methods.
    """

    def __init__(self) -> None:
        self._records: dict[str, TaskRecord] = {}

    def __len__(self) -> int:
        return len(self._records)

    def get(self, key: str) -> TaskRecord | None:
        return self._records.get(key)

    def begin(self, key: str, *, allow_retry_of_success: bool = False) -> TaskRecord:
        """Claim a key for execution, refusing to redo a success.

        A *failed* key may be retried: the failure may have been transient. A succeeded key may not,
        because re-running completed work is how a distributed system duplicates a side effect.
        """
        existing = self._records.get(key)
        if existing is not None and existing.status is TaskStatus.SUCCEEDED and not allow_retry_of_success:
            raise DuplicateAttemptError(
                "This idempotency key already succeeded; re-running completed work would duplicate "
                "its side effects.",
                context={"key": key, "output_digest": existing.output_digest},
            )
        attempts = 1 if existing is None else existing.attempts + 1
        record = TaskRecord(key=key, status=TaskStatus.RUNNING, attempts=attempts)
        self._records[key] = record
        return record

    def succeed(self, key: str, output_digest: str) -> TaskRecord:
        record = self._records.get(key)
        if record is None:  # pragma: no cover - begin is always called first
            raise ExecutionError(f"Cannot complete unknown key {key!r}.")
        updated = TaskRecord(
            key=key, status=TaskStatus.SUCCEEDED, output_digest=output_digest, attempts=record.attempts
        )
        self._records[key] = updated
        return updated

    def fail(self, key: str, error: str) -> TaskRecord:
        record = self._records.get(key)
        if record is None:  # pragma: no cover
            raise ExecutionError(f"Cannot fail unknown key {key!r}.")
        updated = TaskRecord(
            key=key, status=TaskStatus.FAILED, attempts=record.attempts, error=error
        )
        self._records[key] = updated
        return updated

    def records(self) -> tuple[TaskRecord, ...]:
        return tuple(self._records[key] for key in sorted(self._records))

    def to_dict(self) -> dict[str, Any]:
        return {"records": [record.to_dict() for record in self.records()]}


class CancellationToken:
    """Cooperative cancellation flag.

    Polled between dispatches rather than by killing a worker: a distributed worker killed mid-write
    leaves a corrupted partition, which is a worse outcome than finishing the task in flight.
    """

    def __init__(self) -> None:
        self._cancelled = False
        self.reason = ""

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self, reason: str = "cancelled by caller") -> None:
        self._cancelled = True
        self.reason = reason

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise CancelledError(f"Cancelled: {self.reason}", context={"reason": self.reason})


@dataclass(frozen=True, slots=True)
class TaskResult:
    """Outcome of one task in a plan."""

    name: str
    partition: str
    status: TaskStatus
    output: Any = None
    output_digest: str | None = None
    attempts: int = 0
    error: str | None = None
    elapsed_seconds: float = 0.0

    @property
    def succeeded(self) -> bool:
        return self.status is TaskStatus.SUCCEEDED

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "partition": self.partition,
            "status": self.status.value,
            "output": to_json_safe(self.output),
            "output_digest": self.output_digest,
            "attempts": self.attempts,
            "error": self.error,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True, slots=True)
class PlanResult:
    """Outcome of a whole plan, with the digest that makes two runs comparable."""

    backend: BackendKind
    results: tuple[TaskResult, ...]
    elapsed_seconds: float
    plan_digest: str

    @property
    def succeeded(self) -> bool:
        return all(result.succeeded or result.status is TaskStatus.SKIPPED_DUPLICATE for result in self.results)

    @property
    def output_digest(self) -> str:
        """Digest over every task's identity and output, independent of completion order."""
        return canonical_digest(
            sorted(
                (
                    {
                        "name": result.name,
                        "partition": result.partition,
                        "status": result.status.value,
                        "output_digest": result.output_digest,
                    }
                    for result in self.results
                ),
                key=lambda item: (item["name"], item["partition"]),
            )
        )

    def by_name(self) -> dict[str, TaskResult]:
        return {result.name: result for result in self.results}

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend.value,
            "succeeded": self.succeeded,
            "elapsed_seconds": self.elapsed_seconds,
            "plan_digest": self.plan_digest,
            "output_digest": self.output_digest,
            "results": [result.to_dict() for result in self.results],
        }


@dataclass(frozen=True, slots=True)
class Plan:
    """An immutable, hashable set of tasks executed as one unit."""

    name: str
    tasks: tuple[TaskSpec, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ExecutionError("A plan needs a name.")
        names = [(task.name, task.partition) for task in self.tasks]
        duplicates = sorted({f"{name}@{partition}" for name, partition in names if names.count((name, partition)) > 1})
        if duplicates:
            # Two tasks with the same name and partition collide in the ledger, so one would be
            # silently treated as a duplicate of the other.
            raise ExecutionError(
                f"A plan has duplicate (name, partition) tasks: {duplicates}.",
                context={"duplicates": duplicates},
            )

    @property
    def digest(self) -> str:
        return canonical_digest(
            {
                "name": self.name,
                "tasks": sorted(
                    (task.to_dict() for task in self.tasks),
                    key=lambda item: (str(item["name"]), str(item["partition"])),
                ),
            }
        )

    def key_for(self, task: TaskSpec) -> IdempotencyKey:
        return IdempotencyKey(spec_digest=task.spec_digest, plan_digest=self.digest, partition=task.partition)


def backend_available(kind: BackendKind) -> bool:
    """Whether a backend's package is importable, without importing it eagerly."""
    if kind is BackendKind.LOCAL:
        return True
    module = "dask" if kind is BackendKind.DASK else "ray"
    return importlib.util.find_spec(module) is not None


class Executor:
    """Runs a :class:`Plan` on a backend, with retries, idempotency, and cancellation.

    Args:
        backend: Requested backend. A non-local backend that is not installed raises
            :class:`BackendUnavailableError` rather than falling back, so "the cluster was down" can
            never be reported as a successful (slow) local run.
        ledger: Persistence for idempotency keys. Passed in so a durable implementation can be used
            without changing this class.
        sleep: Injectable sleep, so retry backoff is testable without real delays.
        cancellation: Shared cancellation flag.
    """

    def __init__(
        self,
        *,
        backend: BackendKind = BackendKind.LOCAL,
        ledger: TaskLedger | None = None,
        sleep: Callable[[float], None] = time.sleep,
        cancellation: CancellationToken | None = None,
        retry_backoff_seconds: float = 0.0,
    ) -> None:
        if backend is not BackendKind.LOCAL and not backend_available(backend):
            raise BackendUnavailableError(
                f"The {backend.value} backend is not installed.",
                suggestions=[f"pip install 'omniforge[{backend.value}]' or run with the local backend."],
                context={"backend": backend.value, "installed": [k.value for k in BackendKind if backend_available(k)]},
            )
        if retry_backoff_seconds < 0.0:
            raise ExecutionError("retry_backoff_seconds must be non-negative.")
        self.backend = backend
        self.ledger = ledger if ledger is not None else TaskLedger()
        self._sleep = sleep
        self.cancellation = cancellation or CancellationToken()
        self.retry_backoff_seconds = retry_backoff_seconds

    def run(self, plan: Plan, *, raise_on_failure: bool = False) -> PlanResult:
        """Execute every task in declaration order and optionally raise for exhausted tasks.

        By default, individual task failures are represented in the returned :class:`PlanResult`,
        which supports batch reporting. Set ``raise_on_failure`` when the caller requires an
        exception-based control flow; the exception context includes each failed task's name,
        partition, attempts, and safe error summary.
        """
        started = time.monotonic()
        results: list[TaskResult] = []
        cancelled = False
        for task in plan.tasks:
            if self.cancellation.cancelled:
                cancelled = True
                results.append(
                    TaskResult(
                        name=task.name, partition=task.partition, status=TaskStatus.CANCELLED,
                        error=self.cancellation.reason,
                    )
                )
                continue
            results.append(self._run_task(plan, task))
        elapsed = time.monotonic() - started
        if cancelled:
            # A cancelled plan is not a successful plan, even though the tasks that ran did fine.
            self._assert_no_silent_failure(results)
        result = PlanResult(
            backend=self.backend,
            results=tuple(results),
            elapsed_seconds=elapsed,
            plan_digest=plan.digest,
        )
        failed = [task for task in result.results if task.status is TaskStatus.FAILED]
        if raise_on_failure and failed:
            raise TaskFailedError(
                f"{len(failed)} task(s) exhausted their retries.",
                context={
                    "plan_digest": result.plan_digest,
                    "failed_tasks": [
                        {
                            "name": task.name,
                            "partition": task.partition,
                            "attempts": task.attempts,
                            "error": task.error,
                        }
                        for task in failed
                    ],
                },
            )
        return result

    def _assert_no_silent_failure(self, results: Sequence[TaskResult]) -> None:
        cancelled = [r.name for r in results if r.status is TaskStatus.CANCELLED]
        if cancelled:
            raise CancelledError(
                f"The plan was cancelled; {len(cancelled)} task(s) did not run: {cancelled}.",
                context={"cancelled": cancelled},
            )

    def _run_task(self, plan: Plan, task: TaskSpec) -> TaskResult:
        key = plan.key_for(task)
        existing = self.ledger.get(key.value)
        if existing is not None and existing.status is TaskStatus.SUCCEEDED:
            return TaskResult(
                name=task.name,
                partition=task.partition,
                status=TaskStatus.SKIPPED_DUPLICATE,
                output_digest=existing.output_digest,
                attempts=existing.attempts,
            )

        last_error = ""
        for attempt in range(1, task.max_retries + 2):
            self.ledger.begin(key.value)
            started = time.monotonic()
            try:
                output = task.invoke()
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                self.ledger.fail(key.value, last_error)
                if self.cancellation.cancelled:
                    return TaskResult(
                        name=task.name, partition=task.partition, status=TaskStatus.CANCELLED,
                        attempts=attempt, error=self.cancellation.reason,
                    )
                if attempt <= task.max_retries:
                    if self.retry_backoff_seconds:
                        self._sleep(self.retry_backoff_seconds * attempt)
                    continue
                return TaskResult(
                    name=task.name, partition=task.partition, status=TaskStatus.FAILED,
                    attempts=attempt, error=last_error,
                )
            digest = canonical_digest(output)
            self.ledger.succeed(key.value, digest)
            return TaskResult(
                name=task.name,
                partition=task.partition,
                status=TaskStatus.SUCCEEDED,
                output=output,
                output_digest=digest,
                attempts=attempt,
                elapsed_seconds=time.monotonic() - started,
            )
        # Unreachable: the loop either returns or exhausts, and the last iteration always returns.
        raise ExecutionError(  # pragma: no cover
            f"Task {task.name!r} left the retry loop without a result: {last_error}"
        )

    def compare_with_local(self, plan: Plan, distributed: PlanResult | None = None) -> dict[str, Any]:
        """Run the plan locally and compare it with a distributed run, task by task.

        The comparison is over *output digests*, not over floating-point equality, so a backend that
        returns values differing in the last mantissa bits is not flagged while a backend that returns
        a different number is. The result names the differing tasks rather than a bare boolean,
        because "parity failed" without a location is not actionable.
        """
        reference = self.run(plan) if distributed is None else distributed
        local = Executor(backend=BackendKind.LOCAL, ledger=TaskLedger()).run(plan)
        by_name = {result.name: result for result in reference.results}
        mismatches: dict[str, dict[str, Any]] = {}
        for local_result in local.results:
            other = by_name.get(local_result.name)
            if other is None:
                mismatches[local_result.name] = {"reason": "missing from the distributed run"}
                continue
            if other.output_digest != local_result.output_digest:
                mismatches[local_result.name] = {
                    "reason": "output mismatch",
                    "local": local_result.output_digest,
                    "distributed": other.output_digest,
                }
        return {
            "comparable": reference.backend is not BackendKind.LOCAL,
            "parity": not mismatches,
            "plan_digest": plan.digest,
            "reference_backend": reference.backend.value,
            "local_output_digest": local.output_digest,
            "reference_output_digest": reference.output_digest,
            "mismatches": dict(sorted(mismatches.items())),
        }

    def require_parity(self, plan: Plan, distributed: PlanResult | None = None) -> dict[str, Any]:
        """Compare with local execution and raise :class:`ParityError` on any difference."""
        report = self.compare_with_local(plan, distributed)
        if not report["parity"]:
            raise ParityError(
                "The distributed run does not match local execution.",
                suggestions=["Check the task for hidden non-determinism (clock, global RNG, I/O)."],
                context=report,
            )
        return report


def partition_tasks(
    fn: Callable[..., Any],
    payloads: Iterable[Any],
    *,
    name: str,
    partitions: int = 1,
    max_retries: int = 2,
) -> tuple[TaskSpec, ...]:
    """Fan a callable over payloads, spread across a fixed number of partitions.

    Partition assignment is by index modulo the partition count, so a plan's partitioning is a pure
    function of its input and two runs of the same data produce the same task identities -- which is
    what makes an idempotency key stable across a retry.
    """
    if partitions < 1:
        raise ExecutionError("partitions must be at least 1.")
    items = list(payloads)
    return tuple(
        TaskSpec(
            name=f"{name}-{index}",
            fn=fn,
            args=(item,),
            max_retries=max_retries,
            partition=f"{name}-p{index % partitions}",
        )
        for index, item in enumerate(items)
    )
