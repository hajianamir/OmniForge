"""Tests for distributed task execution (Phase 4, B23).

Neither Ray nor Dask is installed in the CI lane, so the tests verify the properties that matter
independently of a cluster: that a missing backend fails loudly instead of downgrading, that an
idempotency key is stable across retries (so completed work is never redone), that a retried failure
is retried but a succeeded key is not, that cancellation stops the plan, and that parity comparison
reports *which* task diverged rather than a bare boolean.
"""

from __future__ import annotations

import json
import math

import pytest

from omniforge.core.exceptions import OmniForgeError
from omniforge.pipelines.execution import (
    BackendKind,
    BackendUnavailableError,
    CancellationToken,
    CancelledError,
    DuplicateAttemptError,
    ExecutionError,
    Executor,
    IdempotencyKey,
    ParityError,
    Plan,
    PlanResult,
    TaskFailedError,
    TaskLedger,
    TaskSpec,
    TaskStatus,
    backend_available,
    canonical_digest,
    partition_tasks,
)


def doubler(x: int) -> int:
    return x * 2


class CountingTask:
    """A callable that fails a fixed number of times before succeeding, and counts calls."""

    def __init__(self, fail_times: int, result: object = "ok") -> None:
        self.fail_times = fail_times
        self.result = result
        self.calls = 0

    def __call__(self) -> object:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(f"transient failure {self.calls}")
        return self.result


class TestCanonicalDigest:
    def test_identical_payloads_hash_identically(self) -> None:
        assert canonical_digest({"a": 1, "b": [2, 3]}) == canonical_digest({"b": [2, 3], "a": 1})

    def test_different_values_differ(self) -> None:
        assert canonical_digest({"a": 1}) != canonical_digest({"a": 2})

    def test_floats_are_rounded_to_twelve_decimals(self) -> None:
        # A last-mantissa-bit difference from a different BLAS build is not a semantic difference.
        assert canonical_digest({"v": 0.1 + 0.2}) == canonical_digest({"v": 0.3})

    def test_rounding_does_not_swallow_real_differences(self) -> None:
        assert canonical_digest({"v": 0.3000001}) != canonical_digest({"v": 0.3})

    def test_nan_and_infinity_are_distinguished(self) -> None:
        assert canonical_digest({"v": math.nan}) != canonical_digest({"v": math.inf})
        # NaN cannot equal itself in JSON either, so it is spelled as a string rather than dropped.
        assert canonical_digest({"v": math.nan}) == canonical_digest({"v": math.nan})

    def test_a_failed_computation_does_not_hash_like_a_missing_value(self) -> None:
        # ``to_json_safe`` maps every non-finite float to None; normalising first keeps "the task
        # returned NaN" distinguishable from "the task returned nothing".
        digests = {
            canonical_digest({"v": math.nan}),
            canonical_digest({"v": math.inf}),
            canonical_digest({"v": -math.inf}),
            canonical_digest({"v": None}),
        }
        assert len(digests) == 4

    def test_order_of_a_list_matters(self) -> None:
        assert canonical_digest([1, 2]) != canonical_digest([2, 1])

    def test_digest_is_a_sha256_hex(self) -> None:
        assert len(canonical_digest({})) == 64


class TestTaskSpec:
    def test_spec_digest_is_stable_for_the_same_task(self) -> None:
        first = TaskSpec(name="d", fn=doubler, args=(2,))
        second = TaskSpec(name="d", fn=doubler, args=(2,))
        assert first.spec_digest == second.spec_digest

    def test_spec_digest_changes_with_arguments(self) -> None:
        assert TaskSpec(name="d", fn=doubler, args=(2,)).spec_digest != TaskSpec(
            name="d", fn=doubler, args=(3,)
        ).spec_digest

    def test_spec_digest_changes_with_the_callable(self) -> None:
        def other(x: int) -> int:
            return x * 2

        assert TaskSpec(name="d", fn=doubler, args=(2,)).spec_digest != TaskSpec(
            name="d", fn=other, args=(2,)
        ).spec_digest

    def test_name_is_required(self) -> None:
        with pytest.raises(ExecutionError, match="needs a name"):
            TaskSpec(name=" ", fn=doubler)

    def test_non_callable_body_is_rejected(self) -> None:
        with pytest.raises(ExecutionError, match="non-callable"):
            TaskSpec(name="d", fn="not a function")  # type: ignore[arg-type]

    def test_negative_retries_are_rejected(self) -> None:
        with pytest.raises(ExecutionError, match="max_retries"):
            TaskSpec(name="d", fn=doubler, max_retries=-1)

    def test_empty_partition_is_rejected(self) -> None:
        with pytest.raises(ExecutionError, match="partition"):
            TaskSpec(name="d", fn=doubler, partition="  ")

    def test_invoke_passes_arguments(self) -> None:
        assert TaskSpec(name="d", fn=doubler, args=(21,)).invoke() == 42

    def test_invoke_passes_keyword_arguments(self) -> None:
        def add(a: int, b: int = 0) -> int:
            return a + b

        assert TaskSpec(name="add", fn=add, args=(1,), kwargs={"b": 2}).invoke() == 3


class TestIdempotencyKey:
    def test_key_is_stable_for_the_same_logical_work(self) -> None:
        task = TaskSpec(name="d", fn=doubler, args=(2,))
        plan = Plan(name="p", tasks=(task,))
        assert plan.key_for(task).value == Plan(name="p", tasks=(task,)).key_for(task).value

    def test_key_does_not_depend_on_the_attempt_number(self) -> None:
        # This is the property that makes a retry a retry rather than new work.
        task = TaskSpec(name="d", fn=doubler, args=(2,), max_retries=5)
        plan = Plan(name="p", tasks=(task,))
        keys = {plan.key_for(task).value for _ in range(3)}
        assert len(keys) == 1

    def test_key_changes_with_the_partition(self) -> None:
        first = IdempotencyKey("spec", "plan", "p0")
        second = IdempotencyKey("spec", "plan", "p1")
        assert first.value != second.value

    def test_key_changes_with_the_plan(self) -> None:
        assert IdempotencyKey("spec", "plan-a", "p").value != IdempotencyKey("spec", "plan-b", "p").value


class TestPlan:
    def test_plan_digest_is_order_independent(self) -> None:
        a = TaskSpec(name="a", fn=doubler, args=(1,))
        b = TaskSpec(name="b", fn=doubler, args=(2,))
        assert Plan(name="p", tasks=(a, b)).digest == Plan(name="p", tasks=(b, a)).digest

    def test_duplicate_name_and_partition_is_rejected(self) -> None:
        # Two such tasks collide in the ledger, so one would be silently treated as a duplicate of
        # the other and never run.
        task = TaskSpec(name="d", fn=doubler, args=(1,), partition="p")
        with pytest.raises(ExecutionError, match="duplicate"):
            Plan(name="p", tasks=(task, task))

    def test_same_name_in_different_partitions_is_allowed(self) -> None:
        first = TaskSpec(name="d", fn=doubler, args=(1,), partition="p0")
        second = TaskSpec(name="d", fn=doubler, args=(2,), partition="p1")
        assert len(Plan(name="p", tasks=(first, second)).tasks) == 2

    def test_plan_name_is_required(self) -> None:
        with pytest.raises(ExecutionError, match="needs a name"):
            Plan(name="", tasks=())


class TestBackendSelection:
    def test_local_backend_is_always_available(self) -> None:
        assert backend_available(BackendKind.LOCAL)

    def test_unavailable_backend_fails_loudly_instead_of_downgrading(self) -> None:
        # If this silently ran locally, "the cluster was down" would be reported as success.
        unavailable = [k for k in (BackendKind.DASK, BackendKind.RAY) if not backend_available(k)]
        if not unavailable:  # pragma: no cover - the CI lane has neither installed
            pytest.skip("both distributed backends are installed")
        with pytest.raises(BackendUnavailableError) as exc_info:
            Executor(backend=unavailable[0])
        assert exc_info.value.context["backend"] == unavailable[0].value

    def test_negative_backoff_is_rejected(self) -> None:
        with pytest.raises(ExecutionError, match="retry_backoff_seconds"):
            Executor(retry_backoff_seconds=-1.0)


class TestExecution:
    def test_runs_every_task_in_declaration_order(self) -> None:
        plan = Plan(
            name="p",
            tasks=(
                TaskSpec(name="a", fn=doubler, args=(1,)),
                TaskSpec(name="b", fn=doubler, args=(2,)),
                TaskSpec(name="c", fn=doubler, args=(3,)),
            ),
        )
        result = Executor().run(plan)
        assert [r.name for r in result.results] == ["a", "b", "c"]
        assert [r.output for r in result.results] == [2, 4, 6]
        assert result.succeeded
        assert result.backend is BackendKind.LOCAL

    def test_output_digest_is_independent_of_task_order(self) -> None:
        a = TaskSpec(name="a", fn=doubler, args=(1,))
        b = TaskSpec(name="b", fn=doubler, args=(2,))
        forward = Executor().run(Plan(name="p", tasks=(a, b)))
        backward = Executor().run(Plan(name="p", tasks=(b, a)))
        assert forward.output_digest == backward.output_digest

    def test_failing_task_is_retried_then_succeeds(self) -> None:
        body = CountingTask(fail_times=2)
        plan = Plan(name="p", tasks=(TaskSpec(name="flaky", fn=body, max_retries=3),))
        result = Executor().run(plan)
        assert result.succeeded
        task_result = result.by_name()["flaky"]
        assert task_result.attempts == 3
        assert body.calls == 3

    def test_exhausted_retries_mark_the_task_failed(self) -> None:
        body = CountingTask(fail_times=10)
        plan = Plan(name="p", tasks=(TaskSpec(name="broken", fn=body, max_retries=2),))
        result = Executor().run(plan)
        assert not result.succeeded
        task_result = result.by_name()["broken"]
        assert task_result.status is TaskStatus.FAILED
        assert task_result.attempts == 3  # one initial attempt plus two retries
        assert "transient failure" in (task_result.error or "")

    def test_run_can_raise_task_failed_error_with_retry_evidence(self) -> None:
        body = CountingTask(fail_times=10)
        plan = Plan(name="p", tasks=(TaskSpec(name="broken", fn=body, max_retries=1),))
        with pytest.raises(TaskFailedError, match="exhausted their retries") as exc_info:
            Executor().run(plan, raise_on_failure=True)
        failed = exc_info.value.context["failed_tasks"]
        assert failed[0]["name"] == "broken"
        assert failed[0]["attempts"] == 2
        assert "transient failure" in failed[0]["error"]

    def test_zero_retries_fails_after_one_attempt(self) -> None:
        body = CountingTask(fail_times=1)
        plan = Plan(name="p", tasks=(TaskSpec(name="t", fn=body, max_retries=0),))
        assert Executor().run(plan).by_name()["t"].attempts == 1

    def test_backoff_is_invoked_between_retries(self) -> None:
        delays: list[float] = []
        body = CountingTask(fail_times=2)
        plan = Plan(name="p", tasks=(TaskSpec(name="s", fn=body, max_retries=3),))
        Executor(sleep=delays.append, retry_backoff_seconds=0.5).run(plan)
        assert delays == [0.5, 1.0]  # linear backoff by attempt

    def test_result_serialises_to_json(self) -> None:
        plan = Plan(name="p", tasks=(TaskSpec(name="a", fn=doubler, args=(2,)),))
        payload = json.loads(json.dumps(Executor().run(plan).to_dict()))
        assert payload["succeeded"] is True
        assert payload["results"][0]["output"] == 4

    def test_empty_plan_succeeds(self) -> None:
        result = Executor().run(Plan(name="empty", tasks=()))
        assert result.succeeded
        assert result.results == ()


class TestIdempotency:
    def test_completed_work_is_not_redone(self) -> None:
        body = CountingTask(fail_times=0)
        plan = Plan(name="p", tasks=(TaskSpec(name="t", fn=body),))
        executor = Executor()
        first = executor.run(plan)
        second = executor.run(plan)
        assert body.calls == 1  # the second run did not call the body again
        assert first.results[0].status is TaskStatus.SUCCEEDED
        assert second.results[0].status is TaskStatus.SKIPPED_DUPLICATE
        assert second.results[0].output_digest == first.results[0].output_digest
        assert second.succeeded  # a skip is not a failure

    def test_ledger_refuses_to_redo_a_succeeded_key_directly(self) -> None:
        ledger = TaskLedger()
        ledger.begin("k")
        ledger.succeed("k", "digest")
        with pytest.raises(DuplicateAttemptError) as exc_info:
            ledger.begin("k")
        assert exc_info.value.context["key"] == "k"

    def test_explicit_retry_of_success_is_possible_but_opt_in(self) -> None:
        ledger = TaskLedger()
        ledger.begin("k")
        ledger.succeed("k", "digest")
        record = ledger.begin("k", allow_retry_of_success=True)
        assert record.attempts == 2

    def test_failed_key_may_be_retried(self) -> None:
        ledger = TaskLedger()
        ledger.begin("k")
        ledger.fail("k", "transient")
        record = ledger.begin("k")
        assert record.attempts == 2

    def test_attempt_count_accumulates_across_retries(self) -> None:
        body = CountingTask(fail_times=2)
        plan = Plan(name="p", tasks=(TaskSpec(name="t", fn=body, max_retries=3),))
        executor = Executor()
        executor.run(plan)
        assert executor.ledger.records()[0].attempts == 3

    def test_a_different_plan_does_not_share_keys(self) -> None:
        body = CountingTask(fail_times=0)
        executor = Executor()
        executor.run(Plan(name="p1", tasks=(TaskSpec(name="t", fn=body),)))
        executor.run(Plan(name="p2", tasks=(TaskSpec(name="t", fn=body),)))
        assert body.calls == 2

    def test_a_changed_argument_is_new_work(self) -> None:
        executor = Executor()
        executor.run(Plan(name="p", tasks=(TaskSpec(name="t", fn=doubler, args=(1,)),)))
        result = executor.run(Plan(name="p", tasks=(TaskSpec(name="t", fn=doubler, args=(2,)),)))
        assert result.results[0].status is TaskStatus.SUCCEEDED
        assert result.results[0].output == 4

    def test_ledger_serialises_to_json(self) -> None:
        ledger = TaskLedger()
        ledger.begin("k")
        ledger.succeed("k", "d")
        payload = json.loads(json.dumps(ledger.to_dict()))
        assert payload["records"][0]["status"] == "succeeded"


class TestCancellation:
    def test_cancelled_token_stops_the_plan_and_raises(self) -> None:
        token = CancellationToken()
        token.cancel("operator stopped it")
        plan = Plan(name="p", tasks=(TaskSpec(name="a", fn=doubler, args=(1,)),))
        with pytest.raises(CancelledError) as exc_info:
            Executor(cancellation=token).run(plan)
        assert exc_info.value.context["cancelled"] == ["a"]

    def test_cancellation_mid_plan_skips_the_remaining_tasks(self) -> None:
        token = CancellationToken()

        def cancel_then_compute() -> str:
            token.cancel("mid-plan")
            return "done"

        plan = Plan(
            name="p",
            tasks=(
                TaskSpec(name="first", fn=cancel_then_compute),
                TaskSpec(name="second", fn=doubler, args=(1,)),
            ),
        )
        with pytest.raises(CancelledError):
            Executor(cancellation=token).run(plan)

    def test_uncancelled_token_runs_normally(self) -> None:
        plan = Plan(name="p", tasks=(TaskSpec(name="a", fn=doubler, args=(1,)),))
        assert Executor(cancellation=CancellationToken()).run(plan).succeeded

    def test_token_state_is_observable(self) -> None:
        token = CancellationToken()
        assert not token.cancelled
        token.cancel("because")
        assert token.cancelled
        assert token.reason == "because"

    def test_raise_if_cancelled_is_a_no_op_when_live(self) -> None:
        CancellationToken().raise_if_cancelled()


class TestParity:
    def test_local_run_matches_itself(self) -> None:
        plan = Plan(name="p", tasks=(TaskSpec(name="a", fn=doubler, args=(2,)),))
        report = Executor().compare_with_local(plan)
        assert report["parity"]
        # A local reference is not a distributed comparison, and the report says so.
        assert report["comparable"] is False

    def test_mismatch_names_the_diverging_task(self) -> None:
        plan = Plan(name="p", tasks=(TaskSpec(name="a", fn=doubler, args=(2,)),))
        local_reference = Executor().run(plan)
        tampered = PlanResult(
            backend=BackendKind.DASK,
            results=(
                type(local_reference.results[0])(
                    name="a", partition="default", status=TaskStatus.SUCCEEDED,
                    output=999, output_digest=canonical_digest(999), attempts=1,
                ),
            ),
            elapsed_seconds=0.1,
            plan_digest=plan.digest,
        )
        report = Executor().compare_with_local(plan, tampered)
        assert not report["parity"]
        assert report["comparable"] is True
        assert report["mismatches"]["a"]["reason"] == "output mismatch"

    def test_missing_task_is_reported(self) -> None:
        plan = Plan(name="p", tasks=(TaskSpec(name="a", fn=doubler, args=(2,)),))
        empty = PlanResult(
            backend=BackendKind.RAY, results=(), elapsed_seconds=0.0, plan_digest=plan.digest,
        )
        report = Executor().compare_with_local(plan, empty)
        assert not report["parity"]
        assert report["mismatches"]["a"]["reason"] == "missing from the distributed run"

    def test_require_parity_raises_on_mismatch(self) -> None:
        plan = Plan(name="p", tasks=(TaskSpec(name="a", fn=doubler, args=(2,)),))
        local = Executor().run(plan)
        tampered = PlanResult(
            backend=BackendKind.DASK,
            results=(
                type(local.results[0])(
                    name="a", partition="default", status=TaskStatus.SUCCEEDED,
                    output=1, output_digest=canonical_digest(1), attempts=1,
                ),
            ),
            elapsed_seconds=0.0,
            plan_digest=plan.digest,
        )
        with pytest.raises(ParityError):
            Executor().require_parity(plan, tampered)

    def test_require_parity_passes_on_agreement(self) -> None:
        plan = Plan(name="p", tasks=(TaskSpec(name="a", fn=doubler, args=(2,)),))
        assert Executor().require_parity(plan)["parity"]

    def test_parity_uses_digests_not_identity(self) -> None:
        # Two runs producing equal values but different objects still agree.
        plan = Plan(
            name="p",
            tasks=(TaskSpec(name="a", fn=lambda: [1, 2, 3]), TaskSpec(name="b", fn=lambda: {"k": 1})),
        )
        assert Executor().require_parity(plan)["parity"]


class TestPartitioning:
    def test_partitions_are_assigned_by_index(self) -> None:
        tasks = partition_tasks(doubler, [1, 2, 3, 4], name="job", partitions=2)
        assert [task.partition for task in tasks] == ["job-p0", "job-p1", "job-p0", "job-p1"]

    def test_partitioning_is_deterministic(self) -> None:
        first = partition_tasks(doubler, [1, 2, 3], name="job", partitions=2)
        second = partition_tasks(doubler, [1, 2, 3], name="job", partitions=2)
        assert [task.spec_digest for task in first] == [task.spec_digest for task in second]

    def test_partitioned_plan_runs_and_matches_local(self) -> None:
        plan = Plan(name="fan", tasks=partition_tasks(doubler, range(6), name="job", partitions=3))
        result = Executor().run(plan)
        assert result.succeeded
        assert sorted(r.output for r in result.results) == [0, 2, 4, 6, 8, 10]

    def test_invalid_partition_count_is_rejected(self) -> None:
        with pytest.raises(ExecutionError, match="partitions"):
            partition_tasks(doubler, [1], name="job", partitions=0)


class TestErrorHierarchy:
    def test_errors_inherit_from_omni_forge_error(self) -> None:
        for cls in (
            ExecutionError, BackendUnavailableError, TaskFailedError,
            CancelledError, DuplicateAttemptError, ParityError,
        ):
            assert issubclass(cls, OmniForgeError)

    def test_error_codes_are_distinct(self) -> None:
        codes = {
            cls.default_error_code
            for cls in (
                ExecutionError, BackendUnavailableError, TaskFailedError,
                CancelledError, DuplicateAttemptError, ParityError,
            )
        }
        assert len(codes) == 6

    def test_cancelled_error_is_not_a_task_failure(self) -> None:
        # Cancellation is an operator action, not a broken task; conflating them makes an incident
        # review blame the code.
        assert not issubclass(CancelledError, TaskFailedError)


class TestNoOverclaiming:
    def test_parity_on_a_local_reference_is_labelled_not_comparable(self) -> None:
        # The module must not imply it compared against a cluster it never contacted.
        plan = Plan(name="p", tasks=(TaskSpec(name="a", fn=doubler, args=(2,)),))
        assert Executor().compare_with_local(plan)["comparable"] is False

    def test_a_non_deterministic_task_is_detected_not_hidden(self) -> None:
        counter = {"n": 0}

        def non_deterministic() -> int:
            counter["n"] += 1
            return counter["n"]

        plan = Plan(name="p", tasks=(TaskSpec(name="n", fn=non_deterministic),))
        executor = Executor()
        first = executor.run(plan)
        second = executor.run(plan)
        # A shared ledger makes the second run a duplicate rather than a re-execution, which is the
        # whole point: the side effect happened once.
        assert first.results[0].output == 1
        assert second.results[0].status is TaskStatus.SKIPPED_DUPLICATE
        assert counter["n"] == 1

    def test_a_fresh_ledger_does_reexecute(self) -> None:
        counter = {"n": 0}

        def non_deterministic() -> int:
            counter["n"] += 1
            return counter["n"]

        plan = Plan(name="p", tasks=(TaskSpec(name="n", fn=non_deterministic),))
        Executor().run(plan)   # separate ledger
        Executor().run(plan)   # separate ledger again
        # Idempotency is a property of the ledger, not of the plan: without shared state there is
        # nothing to detect a duplicate against, and the module does not pretend otherwise.
        assert counter["n"] == 2
