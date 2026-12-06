"""Reproducibility/replay: envelope gating, canonical result digests, mismatch detection.

The point of these tests is to check the *guards*, not just the happy path:

* replay must refuse to run outside the recorded envelope (and must not call the computation),
* the digest must not be fooled by ``NaN != NaN``, dictionary order, or ``-0.0`` vs ``0.0``,
* a genuine divergence inside a matching envelope must be reported, not hidden.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from omniforge.core.exceptions import DataValidationError
from omniforge.semantics.replay import (
    EnvelopeMismatchError,
    ExecutionEnvelope,
    RecordedRun,
    ReplayStatus,
    ResultMismatchError,
    canonical_form,
    record,
    replay,
    result_digest,
    thread_environment,
)


@pytest.fixture
def envelope() -> ExecutionEnvelope:
    return ExecutionEnvelope.capture(seed=1234, packages=("numpy", "pandas", "definitely-not-installed"))


# --------------------------------------------------------------------------------------------
# Envelope
# --------------------------------------------------------------------------------------------


def test_envelope_records_only_installed_packages(envelope: ExecutionEnvelope) -> None:
    assert "numpy" in envelope.packages
    assert "definitely-not-installed" not in envelope.packages
    assert envelope.seed == 1234


def test_envelope_digest_is_stable_and_sensitive(envelope: ExecutionEnvelope) -> None:
    rebuilt = ExecutionEnvelope.capture(seed=1234, packages=("numpy", "pandas", "definitely-not-installed"))
    assert rebuilt.digest == envelope.digest
    assert len(envelope.digest) == 64

    different_seed = ExecutionEnvelope.capture(seed=1235, packages=("numpy", "pandas"))
    assert different_seed.digest != envelope.digest

    relabelled = ExecutionEnvelope(
        python_version=envelope.python_version,
        implementation=envelope.implementation,
        platform_tag=envelope.platform_tag,
        seed=envelope.seed,
        packages=envelope.packages,
        labels={"host": "runner-a"},
    )
    assert relabelled.digest != envelope.digest


def test_differences_names_each_component(envelope: ExecutionEnvelope) -> None:
    changed = ExecutionEnvelope(
        python_version=envelope.python_version,
        implementation=envelope.implementation,
        platform_tag=envelope.platform_tag,
        seed=999,
        packages={**envelope.packages, "numpy": "0.0.0"},
        labels={"host": "runner-b"},
    )
    diffs = changed.differences(envelope)
    assert diffs["seed"] == (999, 1234)
    assert diffs["package:numpy"] == ("0.0.0", envelope.packages["numpy"])
    assert diffs["label:host"] == ("runner-b", None)
    # A matching envelope reports no differences.
    assert envelope.differences(envelope) == {}


def test_platform_can_be_excluded_deliberately(envelope: ExecutionEnvelope) -> None:
    moved = ExecutionEnvelope(
        python_version=envelope.python_version,
        implementation=envelope.implementation,
        platform_tag="Linux-other-arch",
        seed=envelope.seed,
        packages=envelope.packages,
    )
    assert "platform_tag" in moved.differences(envelope)
    assert "platform_tag" not in moved.differences(envelope, include_platform=False)


def test_envelope_validation() -> None:
    with pytest.raises(DataValidationError):
        ExecutionEnvelope(python_version="", implementation="CPython", platform_tag="x", seed=1)
    with pytest.raises(DataValidationError):
        ExecutionEnvelope(python_version="3.12", implementation="CPython", platform_tag="x", seed=-1)
    with pytest.raises(DataValidationError):
        ExecutionEnvelope(  # bool is not an acceptable seed
            python_version="3.12", implementation="CPython", platform_tag="x", seed=True  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------------------------
# Canonical form and digests
# --------------------------------------------------------------------------------------------


def test_nan_is_digested_as_nan_not_as_a_mismatch() -> None:
    """``nan != nan`` in Python; the digest must still treat two NaNs as the same value."""
    assert math.nan != math.nan
    assert canonical_form(math.nan) == canonical_form(float("nan"))
    assert result_digest(math.nan) == result_digest(float("nan"))
    assert result_digest(math.nan) != result_digest(None)
    assert result_digest(math.nan) != result_digest(0.0)


def test_nan_inside_a_structure_is_also_stable() -> None:
    left = {"a": [1.0, math.nan], "b": {"c": math.nan}}
    right = {"b": {"c": float("nan")}, "a": [1.0, float("nan")]}
    assert result_digest(left) == result_digest(right)


def test_mapping_order_does_not_change_the_digest() -> None:
    assert result_digest({"x": 1, "y": 2}) == result_digest({"y": 2, "x": 1})


def test_list_order_does_change_the_digest() -> None:
    assert result_digest([1.0, 2.0]) != result_digest([2.0, 1.0])


def test_set_order_does_not_change_the_digest() -> None:
    assert result_digest({"a", "b", "c"}) == result_digest({"c", "b", "a"})


def test_negative_zero_is_distinguished_from_zero() -> None:
    assert -0.0 == 0.0  # they compare equal...
    assert result_digest(-0.0) != result_digest(0.0)  # ...but are not the same result


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (True, 1),           # bool is not the integer 1
        (1, 1.0),            # int is not the float (different canonical tags)
        ("1", 1),
        (None, 0),
        (float("inf"), 1e308),
    ],
)
def test_digest_never_conflates_distinct_values(left, right) -> None:
    assert result_digest(left) != result_digest(right)


def test_digest_round_trips_are_stable_across_runs() -> None:
    value = {"metric": 0.1 + 0.2, "labels": ["a", "b"], "flag": True}
    assert result_digest(value) == result_digest(value)
    assert len(result_digest(value)) == 64


def test_numpy_scalars_and_reordered_frames() -> None:
    """numpy scalars must not collide with Python primitives by accident."""
    assert result_digest(np.float64(1.5)) != result_digest(1)
    # A frame rendered to records is order-insensitive per mapping, order-sensitive per row.
    rows_a = [{"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 4.0}]
    rows_b = [{"y": 2.0, "x": 1.0}, {"y": 4.0, "x": 3.0}]
    assert result_digest(rows_a) == result_digest(rows_b)


# --------------------------------------------------------------------------------------------
# record / replay
# --------------------------------------------------------------------------------------------


def test_record_and_replay_match(envelope: ExecutionEnvelope) -> None:
    run, value = record("run-1", lambda: {"score": 0.25, "rows": 10}, envelope=envelope)
    assert value == {"score": 0.25, "rows": 10}
    outcome = replay(run, lambda: {"rows": 10, "score": 0.25}, current=envelope)
    assert outcome.status is ReplayStatus.MATCH
    assert outcome.matched is True
    assert outcome.divergences == ()
    assert outcome.to_dict()["status"] == "match"


def test_replay_refuses_outside_the_envelope_and_does_not_compute(envelope: ExecutionEnvelope) -> None:
    run, _ = record("run-2", lambda: 1.0, envelope=envelope)
    calls: list[int] = []

    def compute() -> float:
        calls.append(1)
        return 1.0

    moved = ExecutionEnvelope.capture(seed=envelope.seed + 1, packages=("numpy",))
    with pytest.raises(EnvelopeMismatchError) as excinfo:
        replay(run, compute, current=moved)
    assert calls == []  # the gate ran before the computation
    assert "seed" in excinfo.value.context["differences"]


def test_mismatch_inside_a_matching_envelope_is_detected(envelope: ExecutionEnvelope) -> None:
    run, _ = record("run-3", lambda: {"accuracy": 0.9}, envelope=envelope)
    with pytest.raises(ResultMismatchError) as excinfo:
        replay(run, lambda: {"accuracy": 0.9 + 1e-12}, current=envelope)
    # A one-ulp difference is still a mismatch: "close enough" is not the contract.
    assert excinfo.value.context["expected_digest"] != excinfo.value.context["observed_digest"]


def test_non_strict_replay_reports_instead_of_raising(envelope: ExecutionEnvelope) -> None:
    run, _ = record("run-4", lambda: [1.0, 2.0], envelope=envelope)
    outcome = replay(run, lambda: [1.0, 3.0], current=envelope, strict=False)
    assert outcome.status is ReplayStatus.MISMATCH
    assert outcome.matched is False
    assert outcome.divergences  # a diagnostic path is supplied


def test_summary_drives_the_divergence_report(envelope: ExecutionEnvelope) -> None:
    run, _ = record("run-5", lambda: 3.0, envelope=envelope, summary={"a": 1.0, "b": 2.0})
    outcome = replay(run, lambda: {"a": 1.0, "b": 99.0}, current=envelope, strict=False)
    assert any("b" in path for path in outcome.divergences)


def test_recorded_run_validates_its_inputs(envelope: ExecutionEnvelope) -> None:
    with pytest.raises(DataValidationError):
        RecordedRun(run_id="", envelope=envelope, result_digest="0" * 64)
    with pytest.raises(DataValidationError):
        RecordedRun(run_id="r", envelope=envelope, result_digest="not-a-digest")


def test_record_requires_a_callable(envelope: ExecutionEnvelope) -> None:
    with pytest.raises(DataValidationError):
        record("run-6", "not callable", envelope=envelope)  # type: ignore[arg-type]
    with pytest.raises(DataValidationError):
        replay("not a run", lambda: 1, current=envelope)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# Determinism that must actually hold
# --------------------------------------------------------------------------------------------


def test_seeded_randomness_replays_exactly(envelope: ExecutionEnvelope) -> None:
    """A seeded, pure computation must replay bit-exactly, including float noise."""

    def compute() -> dict[str, float]:
        rng = random.Random(envelope.seed)
        values = [rng.random() for _ in range(50)]
        return {"sum": math.fsum(values), "mean": math.fsum(values) / len(values)}

    run, _ = record("seeded", compute, envelope=envelope)
    for _ in range(3):
        assert replay(run, compute, current=envelope).matched is True


def test_unrecorded_clock_dependence_is_caught(envelope: ExecutionEnvelope) -> None:
    """Every replay sees a different value, so the mismatch detector must fire."""

    counter = iter(range(1000))
    run, _ = record("clock", lambda: float(next(counter)), envelope=envelope)
    outcome = replay(run, lambda: float(next(counter)), current=envelope, strict=False)
    assert outcome.matched is False


def test_float_determinism_across_repeated_runs(envelope: ExecutionEnvelope) -> None:
    def compute() -> float:
        np.random.seed(envelope.seed)
        return float(np.random.random_sample(100).sum())

    run, first = record("numpy-seed", compute, envelope=envelope)
    outcome = replay(run, compute, current=envelope)
    assert outcome.matched is True
    assert outcome.expected_digest == outcome.observed_digest
    assert first == first  # sanity


def test_thread_environment_only_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    before = thread_environment()
    assert before["OMP_NUM_THREADS"] == "1"
    assert "MKL_NUM_THREADS" not in before  # absent stays absent
    after = thread_environment()
    assert after == before  # reading twice is stable and mutates nothing
