"""Bit-exact replay inside a pinned execution envelope, with honest mismatch reporting.

The central claim this module makes is deliberately narrow:

    A recorded run re-executes to the *same result digest* when, and only when, the replaying
    process presents the same :class:`ExecutionEnvelope` the recording was made under.

Two consequences follow, and both are implemented:

1. **Replay is gated, not best-effort.** :func:`replay` refuses to run when the envelope does
   not match, and raises :class:`EnvelopeMismatchError` naming the diverging components
   instead of silently producing a different number and calling it "close enough".
2. **Determinism is a property of the envelope, not of the code.** Nothing here claims a
   computation is reproducible in general. It claims the *pair* (fingerprint, envelope) is
   reproducible, which is the only claim that survives a library upgrade.

What is recorded
----------------
* :class:`ExecutionEnvelope` — interpreter, platform, and the versions of every numeric
  package the result depends on, plus the RNG seed. Digest-addressed so it can be stored as
  a short string.
* :class:`ResultFingerprint` — a digest over the *canonical* form of the result, not over
  ``repr()``. Floats are rendered with ``repr`` (shortest round-trip), NaN/±inf are spelled
  explicitly so ``NaN != NaN`` cannot hide a difference, and mappings are sorted, so a
  reordered dict is not a spurious mismatch.

What is *not* claimed
---------------------
* Thread-count or BLAS-vendor independence. A result that depends on reduction order across
  threads can differ between envelopes that this module considers identical, because thread
  scheduling is not part of the envelope. Callers who need that must pin thread counts
  themselves; see :func:`thread_environment` for reading the relevant variables.
* Cross-machine bit-exactness for transcendental functions. Different libm builds can differ
  in the last bit of ``exp``; this module reports the mismatch rather than hiding it.
* That a *matching* envelope proves the computation is pure. A replay that reads the clock or
  a database can still diverge; the mismatch detector is what surfaces that.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from importlib import metadata
from typing import Any

from omniforge.core.exceptions import DataValidationError, OmniForgeError
from omniforge.core.logging import get_logger

logger = get_logger(__name__)

#: Packages whose version can change a numeric result. Only those actually installed are
#: recorded, so an envelope is not invalidated by an unrelated absent optional dependency.
NUMERIC_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "pyarrow",
    "polars",
    "duckdb",
    "statsmodels",
    "torch",
)


class ReplayError(OmniForgeError):
    """Base class for replay failures."""

    default_error_code = "OmniForge-REPLAY-001"


class EnvelopeMismatchError(ReplayError):
    """Raised when a replay is attempted outside the envelope it was recorded under."""

    default_error_code = "OmniForge-REPLAY-002"


class ResultMismatchError(ReplayError):
    """Raised when a replay inside a matching envelope produced a different result."""

    default_error_code = "OmniForge-REPLAY-003"


class ReplayStatus(StrEnum):
    """Outcome of a replay attempt."""

    MATCH = "match"
    MISMATCH = "mismatch"


def _installed_version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # pragma: no cover - defensive against broken distributions
        return None


def _sha256(payload: Any, *, domain: bytes) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(domain + encoded.encode("utf-8")).hexdigest()


def canonical_form(value: Any) -> Any:
    """Return a JSON-safe, order-insensitive canonical form of ``value``.

    This is the heart of the mismatch detector. It is intentionally explicit about the cases
    where naive equality lies:

    * ``float('nan')`` becomes ``{"__float__": "nan"}`` because ``nan != nan``, so a plain
      comparison would report "no difference" only by accident, and a JSON dump would emit
      ``NaN`` which is not valid JSON.
    * ``inf``/``-inf`` are spelled out for the same reason.
    * ``-0.0`` is distinguished from ``0.0`` because they compare equal but serialise
      differently and can indicate a different code path.
    * Mappings are sorted by key and their keys are rendered as strings, so declaration order
      never causes a spurious mismatch.
    * Sets are sorted by their canonical rendering, so iteration order never leaks in.
    """
    if isinstance(value, Mapping):
        return {"__map__": [[str(key), canonical_form(item)] for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))]}
    if isinstance(value, (list, tuple)):
        return [canonical_form(item) for item in value]
    if isinstance(value, (set, frozenset)):
        rendered = [canonical_form(item) for item in value]
        return {"__set__": sorted(rendered, key=lambda item: json.dumps(item, sort_keys=True))}
    if isinstance(value, bool):
        return {"__bool__": value}
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "nan"}
        if math.isinf(value):
            return {"__float__": "inf" if value > 0 else "-inf"}
        if value == 0.0:
            return {"__float__": "-0.0" if math.copysign(1.0, value) < 0 else "0.0"}
        # repr() is the shortest string that round-trips to the same float.
        return {"__float__": repr(value)}
    if isinstance(value, int):
        return {"__int__": str(value)}
    if value is None:
        return None
    if isinstance(value, str):
        return value
    # Unknown types are recorded by type name so a type change is a mismatch rather than a
    # silently identical ``str(value)``.
    return {"__type__": type(value).__name__, "__repr__": repr(value)}


def result_digest(value: Any) -> str:
    """Digest of a result's canonical form. Two equal digests mean the same canonical value."""
    return _sha256(canonical_form(value), domain=b"omniforge-replay-result-v1|")


@dataclass(frozen=True, slots=True)
class ExecutionEnvelope:
    """Everything that must match for a replay to be attempted.

    ``packages`` holds only installed versions, so an envelope does not change when an
    unrelated optional dependency is added to the environment.
    """

    python_version: str
    implementation: str
    platform_tag: str
    seed: int
    packages: Mapping[str, str] = field(default_factory=dict)
    #: Optional free-form descriptors (hardware, container image digest). Whatever a caller
    #: adds here becomes part of the envelope digest and therefore of the replay gate.
    labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("python_version", "implementation", "platform_tag"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise DataValidationError(f"ExecutionEnvelope.{name} must be a non-empty string.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise DataValidationError("ExecutionEnvelope.seed must be a non-negative integer.")
        for package, version in self.packages.items():
            if not isinstance(package, str) or not isinstance(version, str):
                raise DataValidationError("ExecutionEnvelope.packages must map package name to version string.")

    @classmethod
    def capture(
        cls,
        *,
        seed: int,
        packages: Sequence[str] | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> ExecutionEnvelope:
        """Capture the envelope of the current process.

        Args:
            seed: The RNG seed the computation will use.
            packages: Packages to record. Defaults to :data:`NUMERIC_PACKAGES`; only packages
                that are installed are included.
            labels: Extra descriptors to fold into the envelope.
        """
        requested = NUMERIC_PACKAGES if packages is None else tuple(packages)
        recorded: dict[str, str] = {}
        for package in requested:
            version = _installed_version(package)
            if version is not None:
                recorded[package] = version
        return cls(
            python_version=".".join(str(part) for part in sys.version_info[:3]),
            implementation=platform.python_implementation(),
            platform_tag=platform.platform(),
            seed=seed,
            packages=recorded,
            labels=dict(labels or {}),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "python_version": self.python_version,
            "implementation": self.implementation,
            "platform_tag": self.platform_tag,
            "seed": self.seed,
            "packages": dict(sorted(self.packages.items())),
            "labels": dict(sorted(self.labels.items())),
        }

    @property
    def digest(self) -> str:
        return _sha256(self.as_dict(), domain=b"omniforge-replay-envelope-v1|")

    def differences(self, other: ExecutionEnvelope, *, include_platform: bool = True) -> dict[str, tuple[Any, Any]]:
        """Component-wise differences, as ``name -> (recorded, replayed)``.

        Returning the components (rather than a boolean) is what lets a caller say *which*
        pin broke, which is the difference between an actionable failure and "replay failed".
        """
        diffs: dict[str, tuple[Any, Any]] = {}
        if self.python_version != other.python_version:
            diffs["python_version"] = (self.python_version, other.python_version)
        if self.implementation != other.implementation:
            diffs["implementation"] = (self.implementation, other.implementation)
        if include_platform and self.platform_tag != other.platform_tag:
            diffs["platform_tag"] = (self.platform_tag, other.platform_tag)
        if self.seed != other.seed:
            diffs["seed"] = (self.seed, other.seed)
        for package in sorted(set(self.packages) | set(other.packages)):
            left = self.packages.get(package)
            right = other.packages.get(package)
            if left != right:
                diffs[f"package:{package}"] = (left, right)
        for label in sorted(set(self.labels) | set(other.labels)):
            left = self.labels.get(label)
            right = other.labels.get(label)
            if left != right:
                diffs[f"label:{label}"] = (left, right)
        return diffs


@dataclass(frozen=True, slots=True)
class RecordedRun:
    """A recorded computation: enough to re-execute and to detect divergence."""

    run_id: str
    envelope: ExecutionEnvelope
    result_digest: str
    #: Optional compact description of the result, for human diagnosis only. It is *not* used
    #: for matching, because a human-readable summary can agree while the value differs.
    summary: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise DataValidationError("RecordedRun.run_id must be a non-empty string.")
        if not isinstance(self.envelope, ExecutionEnvelope):
            raise DataValidationError("RecordedRun.envelope must be an ExecutionEnvelope.")
        if len(self.result_digest) != 64 or any(c not in "0123456789abcdef" for c in self.result_digest):
            raise DataValidationError("RecordedRun.result_digest must be a 64-character lowercase hex digest.")

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "envelope": self.envelope.as_dict(),
            "envelope_digest": self.envelope.digest,
            "result_digest": self.result_digest,
            "summary": canonical_form(self.summary),
        }


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    """Result of a replay attempt. ``status`` is the only field a caller should branch on."""

    run_id: str
    status: ReplayStatus
    expected_digest: str
    observed_digest: str
    envelope_digest: str
    #: Empty on match; on mismatch this names the first handful of diverging paths.
    divergences: tuple[str, ...] = ()

    @property
    def matched(self) -> bool:
        return self.status is ReplayStatus.MATCH

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status.value,
            "expected_digest": self.expected_digest,
            "observed_digest": self.observed_digest,
            "envelope_digest": self.envelope_digest,
            "divergences": list(self.divergences),
        }


def record(
    run_id: str,
    compute: Callable[[], Any],
    *,
    envelope: ExecutionEnvelope,
    summary: Mapping[str, Any] | None = None,
) -> tuple[RecordedRun, Any]:
    """Execute ``compute`` once and record a run whose replay must reproduce it.

    Returns both the record and the computed value so a caller does not pay for a second run.
    """
    if not callable(compute):
        raise DataValidationError("record expects a zero-argument callable.")
    value = compute()
    run = RecordedRun(
        run_id=run_id,
        envelope=envelope,
        result_digest=result_digest(value),
        summary=dict(summary or {}),
    )
    logger.info(
        "replay_recorded",
        run_id=run_id,
        envelope_digest=envelope.digest,
        result_digest=run.result_digest,
    )
    return run, value


_MAX_DEPTH = 8


def _diverge_paths(
    expected: Any, observed: Any, *, path: str = "", limit: int = 5, depth: int = 0,
) -> list[str]:
    """Locate where two canonical forms differ, for a useful mismatch message.

    Bounded in both depth and count: a pathological structure must not turn a mismatch report
    into an unbounded walk.
    """
    if expected == observed or limit <= 0 or depth > _MAX_DEPTH:
        return []
    paths: list[str] = []
    if expected == observed:
        return paths
    if isinstance(expected, Mapping) and isinstance(observed, Mapping):
        for key in sorted(set(expected) | set(observed)):
            child = f"{path}.{key}" if path else str(key)
            paths.extend(
                _diverge_paths(
                    expected.get(key), observed.get(key), path=child, limit=limit - len(paths), depth=depth + 1,
                )
            )
            if len(paths) >= limit:
                break
        return paths
    if isinstance(expected, list) and isinstance(observed, list):
        for index in range(min(len(expected), len(observed))):
            paths.extend(
                _diverge_paths(
                    expected[index], observed[index], path=f"{path}[{index}]", limit=limit - len(paths),
                    depth=depth + 1,
                )
            )
            if len(paths) >= limit:
                break
        if len(paths) < limit and len(expected) != len(observed):
            paths.append(f"{path or '<root>'}.length")
        return paths
    paths.append(path or "<root>")
    return paths


def _raise_on_divergence(expected: Any, observed: Any, *, limit: int) -> list[str]:
    if expected == observed:
        return []
    return _diverge_paths(expected, observed, limit=limit)


def replay(
    run: RecordedRun,
    compute: Callable[[], Any],
    *,
    current: ExecutionEnvelope,
    check_platform: bool = True,
    strict: bool = True,
) -> ReplayOutcome:
    """Re-execute ``compute`` and compare against ``run`` inside a matching envelope.

    Args:
        run: The recorded run to reproduce.
        compute: Zero-argument callable performing the same computation.
        current: The envelope of the replaying process.
        check_platform: Whether the platform tag must match. Set false when replaying on a
            deliberately different but pinned host, and record that decision in ``labels``.
        strict: When true (default) a mismatch raises :class:`ResultMismatchError` after the
            outcome is built; when false the outcome is returned so a caller can report it.

    Raises:
        EnvelopeMismatchError: The envelopes differ. Raised *before* ``compute`` is called, so
            a mismatched replay costs nothing and cannot silently produce a plausible number.
        ResultMismatchError: The envelopes matched but the result digest did not, and
            ``strict`` is true.
    """
    if not isinstance(run, RecordedRun):
        raise DataValidationError("replay expects a RecordedRun.")
    if not isinstance(current, ExecutionEnvelope):
        raise DataValidationError("replay expects an ExecutionEnvelope for the current process.")
    if not callable(compute):
        raise DataValidationError("replay expects a zero-argument callable.")

    differences = run.envelope.differences(current, include_platform=check_platform)
    if differences:
        raise EnvelopeMismatchError(
            f"Run {run.run_id!r} was recorded under a different execution envelope.",
            suggestions=[
                "Replay inside the recorded envelope (same interpreter, package pins, seed).",
                "If the environment change is intended, re-record the run and diff the digests.",
            ],
            context={
                "run_id": run.run_id,
                "recorded_envelope": run.envelope.digest,
                "current_envelope": current.digest,
                "differences": {name: list(pair) for name, pair in differences.items()},
            },
        )

    observed_value = compute()
    observed_digest = result_digest(observed_value)
    if observed_digest == run.result_digest:
        return ReplayOutcome(
            run_id=run.run_id,
            status=ReplayStatus.MATCH,
            expected_digest=run.result_digest,
            observed_digest=observed_digest,
            envelope_digest=current.digest,
        )

    # Locate the divergence by value when the recorded summary is informative, otherwise at
    # the root. The digest is authoritative; paths are diagnostic. Detect over the *raw*
    # values rather than their canonical forms, so a reported path names a real key/index
    # instead of a position inside the canonical envelope.
    divergences = _raise_on_divergence(run.summary, observed_value, limit=5)
    if not divergences:
        divergences = ["<result>"]
    outcome = ReplayOutcome(
        run_id=run.run_id,
        status=ReplayStatus.MISMATCH,
        expected_digest=run.result_digest,
        observed_digest=observed_digest,
        envelope_digest=current.digest,
        divergences=tuple(divergences),
    )
    if strict:
        raise ResultMismatchError(
            f"Replay of run {run.run_id!r} produced a different result inside a matching envelope.",
            suggestions=[
                "Check for unrecorded inputs: clock, environment, filesystem, or network reads.",
                "Pin thread counts and BLAS vendor if the computation reduces across threads.",
            ],
            context={
                "run_id": run.run_id,
                "expected_digest": run.result_digest,
                "observed_digest": observed_digest,
                "divergences": list(outcome.divergences),
            },
        )
    logger.warning("replay_mismatch", run_id=run.run_id, observed=observed_digest)
    return outcome


def thread_environment() -> dict[str, str]:
    """Read the thread-control variables that can change numeric reduction order.

    Recorded as envelope ``labels`` when a caller needs reduction-order reproducibility. This
    function only *reads*; it never mutates the environment.
    """
    import os

    names = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "PYTHONHASHSEED",
    )
    return {name: os.environ[name] for name in names if name in os.environ}
