"""Versioned semantic metrics with deterministic evidence and cache identity.

A *semantic metric* is a named, versioned definition over a declared schema: the body is a
validated aggregate expression, the signature is the column contract it assumes, and the
``version`` identifies the definition text. Editing a metric's definition or changing its
declared schema produces a new :class:`MetricVersion`; it never silently reinterprets an old
definition under a new schema.

The registry (:class:`SemanticMetricRegistry`) is content-addressed:

* ``definition_digest`` — SHA-256 over the canonical definition text (columns, filters,
  aggregate) and the metric name. Two registrations with the same name and different text
  must carry different versions, and re-registering identical text is idempotent.
* ``schema_digest`` — SHA-256 over the declared column contract, so a version pins the exact
  schema it was authored against.

Execution is engine-portable (see :mod:`omniforge.semantics.engines`), and evidence for a
result is deterministic: :class:`MetricEvidence` records the definition digest, schema
digest, engine name, engine version, source fingerprint, and query text, hashed into a
single ``evidence_digest``. The same inputs produce the same evidence digest on the same
engine, which is what :mod:`omniforge.semantics.lineage` uses to detect staleness.

Deliberately out of scope: SQL dialect translation for arbitrary expressions, joins across
metric definitions (compose them in code instead), and any claim that a metric definition
is *semantically* equivalent to another under a different schema. Equivalence is a review
question; this module only makes the differences visible and attributable.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import pandas as pd

from omniforge.core.exceptions import DataValidationError, OmniForgeError
from omniforge.core.logging import get_logger

logger = get_logger(__name__)


class MetricDefinitionError(OmniForgeError):
    """Raised when a metric definition is malformed, ambiguous, or inconsistent."""

    default_error_code = "OmniForge-METRIC-001"


class MetricVersionConflictError(OmniForgeError):
    """Raised when one version identifier would denote two different definitions."""

    default_error_code = "OmniForge-METRIC-002"


class AggregateKind(StrEnum):
    """Supported aggregate functions.

    This closed set is deliberate. An arbitrary expression string cannot be validated for
    null semantics or pushed down safely, so only aggregates with defined null behaviour are
    accepted, and each documents whether nulls are ignored.
    """

    COUNT = "count"          # rows, nulls included
    COUNT_NON_NULL = "count_non_null"  # non-null values of ``column``
    SUM = "sum"              # nulls skipped; all-null group -> 0.0 for both engines
    MEAN = "mean"            # nulls skipped; all-null group -> NaN
    MIN = "min"              # nulls skipped
    MAX = "max"              # nulls skipped
    COUNT_DISTINCT = "count_distinct"  # nulls excluded
    MEDIAN = "median"        # nulls skipped; continuous interpolation


class NullPolicy(StrEnum):
    """How a metric treats null values. Recorded so the semantics are not implicit."""

    SKIP = "skip"
    INCLUDE = "include"


#: Aggregates that require a column, and whether they ignore nulls.
_REQUIRES_COLUMN: frozenset[AggregateKind] = frozenset(
    {
        AggregateKind.COUNT_NON_NULL,
        AggregateKind.SUM,
        AggregateKind.MEAN,
        AggregateKind.MIN,
        AggregateKind.MAX,
        AggregateKind.COUNT_DISTINCT,
        AggregateKind.MEDIAN,
    }
)

_NULL_SKIPPING: frozenset[AggregateKind] = frozenset(
    {
        AggregateKind.COUNT_NON_NULL,
        AggregateKind.SUM,
        AggregateKind.MEAN,
        AggregateKind.MIN,
        AggregateKind.MAX,
        AggregateKind.COUNT_DISTINCT,
        AggregateKind.MEDIAN,
    }
)


def _identifier(value: str, role: str) -> str:
    """Validate an identifier that will be quoted into engine SQL."""
    if not isinstance(value, str):
        raise MetricDefinitionError(f"{role} must be a string.")
    text = value.strip()
    if not text or text != value:
        raise MetricDefinitionError(
            f"{role} must be non-empty without surrounding whitespace.",
            suggestions=["Trim the identifier, or rename the column in the source."],
        )
    if len(text) > 128:
        raise MetricDefinitionError(f"{role} must not exceed 128 characters.")
    if "\x00" in text or "\n" in text or "\r" in text:
        raise MetricDefinitionError(f"{role} must not contain control characters.")
    return text


@dataclass(frozen=True, slots=True)
class MetricColumn:
    """One column the metric definition depends on, with its declared dtype."""

    name: str
    dtype: str = "any"

    def __post_init__(self) -> None:
        _identifier(self.name, "Metric column name")
        if self.dtype not in ("numeric", "string", "datetime", "boolean", "any"):
            raise MetricDefinitionError(
                f"Unsupported declared dtype {self.dtype!r} for column {self.name!r}.",
                suggestions=["Use one of: numeric, string, datetime, boolean, any."],
            )

    def as_canonical(self) -> dict[str, str]:
        return {"name": self.name, "dtype": self.dtype}


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class MetricVersion:
    """An immutable, versioned metric definition.

    Attributes:
        name: Metric name. Unique within a registry.
        version: Caller-supplied version label (for example ``"1.0.0"``). Must change when
            the definition or the declared schema changes.
        aggregate: The aggregate function.
        column: Column the aggregate applies to; ``None`` only for :attr:`AggregateKind.COUNT`.
        columns: The full declared schema the definition depends on, including grouping.
        group_by: Columns used to group the result. Empty means a single global metric.
        filter_expression: Optional restricted boolean predicate applied before aggregation.
            Validated by :mod:`omniforge.semantics.engines` for SQL safety, not evaluated here.
        description: Human-readable intent, included in the definition digest.
    """

    name: str
    version: str
    aggregate: AggregateKind
    column: str | None = None
    columns: tuple[MetricColumn, ...] = ()
    group_by: tuple[str, ...] = ()
    filter_expression: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        _identifier(self.name, "Metric name")
        _identifier(self.version, "Metric version")
        if not isinstance(self.aggregate, AggregateKind):
            raise MetricDefinitionError(
                "aggregate must be an AggregateKind.",
                suggestions=[f"Use one of: {', '.join(item.value for item in AggregateKind)}."],
            )
        if self.column is not None:
            _identifier(self.column, "Metric aggregate column")
        if self.aggregate in _REQUIRES_COLUMN and self.column is None:
            raise MetricDefinitionError(
                f"Aggregate {self.aggregate.value!r} requires a column.",
                suggestions=["Set column=..., or use AggregateKind.COUNT for row counts."],
            )
        if self.aggregate is AggregateKind.COUNT and self.column is not None:
            raise MetricDefinitionError(
                "Aggregate 'count' counts rows and must not name a column.",
                suggestions=["Use AggregateKind.COUNT_NON_NULL to count non-null values of a column."],
            )
        names = {column.name for column in self.columns}
        if len(names) != len(self.columns):
            raise MetricDefinitionError(f"Metric {self.name!r} declares a column twice.")
        for required in (self.column, *self.group_by):
            if required is not None and required not in names:
                raise MetricDefinitionError(
                    f"Metric {self.name!r} references undeclared column {required!r}.",
                    suggestions=["Add the column to MetricVersion.columns so the schema digest pins it."],
                )
        if len(set(self.group_by)) != len(self.group_by):
            raise MetricDefinitionError(f"Metric {self.name!r} declares a duplicate group-by column.")
        if self.filter_expression is not None:
            _identifier(self.filter_expression, "Metric filter expression")
        if not isinstance(self.description, str):
            raise MetricDefinitionError("Metric description must be a string.")

    @property
    def null_policy(self) -> NullPolicy:
        return NullPolicy.SKIP if self.aggregate in _NULL_SKIPPING else NullPolicy.INCLUDE

    def definition_payload(self) -> dict[str, Any]:
        """Canonical, ordered payload hashed into the definition digest."""
        return {
            "name": self.name,
            "version": self.version,
            "aggregate": self.aggregate.value,
            "column": self.column,
            "columns": [column.as_canonical() for column in sorted(self.columns, key=lambda c: c.name)],
            "group_by": list(self.group_by),
            "filter_expression": self.filter_expression,
            "description": self.description,
        }

    @property
    def definition_digest(self) -> str:
        """SHA-256 over the canonical definition text."""
        return _sha256("omniforge-metric-def-v1|" + _canonical_json(self.definition_payload()))

    @property
    def schema_digest(self) -> str:
        """SHA-256 over the declared column contract only.

        Kept separate from the definition digest so a schema change is attributable to the
        schema, not conflated with an edited expression.
        """
        payload = [column.as_canonical() for column in sorted(self.columns, key=lambda c: c.name)]
        return _sha256("omniforge-metric-schema-v1|" + _canonical_json(payload))

    @property
    def cache_key(self) -> str:
        """Identity of *this definition*, independent of the data it will run on."""
        return _sha256(f"{self.definition_digest}|{self.schema_digest}")

    def required_columns(self) -> tuple[str, ...]:
        """Every source column the execution must be able to resolve."""
        columns = [column.name for column in self.columns if column.name in set(self.group_by)]
        if self.column is not None and self.column not in columns:
            columns.append(self.column)
        return tuple(sorted(set(columns)))


@dataclass(frozen=True, slots=True)
class MetricEvidence:
    """Deterministic provenance for one metric execution.

    ``evidence_digest`` is a hash of the definition, schema, engine identity, source
    fingerprint, and the executed query text. Two runs with identical inputs on the same
    engine version must produce the same digest; any change to definition, schema, engine
    version, or data changes it. It is *not* a signature and does not authenticate the data.
    """

    metric: str
    version: str
    definition_digest: str
    schema_digest: str
    engine: str
    engine_version: str
    source_fingerprint: str
    query: str

    def __post_init__(self) -> None:
        for digest_field in ("definition_digest", "schema_digest", "source_fingerprint"):
            value = getattr(self, digest_field)
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise MetricDefinitionError(f"{digest_field} must be a 64-character lowercase hex digest.")

    @property
    def evidence_digest(self) -> str:
        payload = {
            "metric": self.metric,
            "version": self.version,
            "definition_digest": self.definition_digest,
            "schema_digest": self.schema_digest,
            "engine": self.engine,
            "engine_version": self.engine_version,
            "source_fingerprint": self.source_fingerprint,
            "query": self.query,
        }
        return _sha256("omniforge-metric-evidence-v1|" + _canonical_json(payload))

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "version": self.version,
            "definition_digest": self.definition_digest,
            "schema_digest": self.schema_digest,
            "engine": self.engine,
            "engine_version": self.engine_version,
            "source_fingerprint": self.source_fingerprint,
            "query": self.query,
            "evidence_digest": self.evidence_digest,
        }


@dataclass(frozen=True, slots=True)
class MetricResult:
    """A metric value or grouped values with its evidence."""

    metric: str
    version: str
    value: float | None
    groups: tuple[Mapping[str, Any], ...]
    evidence: MetricEvidence
    rows_scanned: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "version": self.version,
            "value": self.value,
            "groups": [dict(group) for group in self.groups],
            "rows_scanned": self.rows_scanned,
            "evidence": self.evidence.to_dict(),
        }


def _coerce_scalar(value: Any, aggregate: AggregateKind) -> float | None:
    """Normalise an engine scalar to ``float | None`` without inventing a value."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        result = float(value)
        if math.isnan(result) and aggregate in (AggregateKind.MIN, AggregateKind.MAX):
            # ``min``/``max`` over no observable values has no value to report, so it is
            # null. Engines disagree on how they spell that (pandas returns NaN, pandas
            # after DuckDB/Polars NULL->NaN conversion also returns NaN), so normalise here
            # rather than letting the spelling leak into the evidence payload.
            return None
        # NaN is the documented all-null result for mean/median; keep it, because that is a
        # genuine "undefined but arithmetic" value rather than an absence of values.
        return result if not math.isinf(result) else None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:  # pragma: no cover - engine contract violation
        raise DataValidationError(
            f"Aggregate {aggregate.value!r} produced a non-numeric value of type {type(value).__name__}."
        ) from exc


@dataclass
class SemanticMetricRegistry:
    """Content-addressed registry of versioned metric definitions.

    Registration is honest about conflicts:

    * registering the same ``(name, version)`` with the identical definition is idempotent;
    * registering the same ``(name, version)`` with *different* text raises
      :class:`MetricVersionConflictError` — a version label may not denote two definitions;
    * registering a new definition under an existing name with a new version is allowed and
      keeps the old version resolvable, so historical evidence stays attributable.
    """

    _versions: dict[str, dict[str, MetricVersion]] = field(default_factory=dict, init=False)

    def register(self, metric: MetricVersion) -> MetricVersion:
        if not isinstance(metric, MetricVersion):
            raise MetricDefinitionError("register() expects a MetricVersion.")
        by_version = self._versions.setdefault(metric.name, {})
        existing = by_version.get(metric.version)
        if existing is not None:
            if existing.definition_digest != metric.definition_digest:
                raise MetricVersionConflictError(
                    f"Metric {metric.name!r} version {metric.version!r} is already registered with a different definition.",
                    suggestions=[
                        "Bump the version when the definition or declared schema changes.",
                        "Use get() to inspect the registered definition before overwriting.",
                    ],
                    context={
                        "metric": metric.name,
                        "version": metric.version,
                        "registered_definition_digest": existing.definition_digest,
                        "incoming_definition_digest": metric.definition_digest,
                    },
                )
            return existing
        by_version[metric.version] = metric
        logger.info("metric_registered", metric=metric.name, version=metric.version, cache_key=metric.cache_key)
        return metric

    def get(self, name: str, version: str) -> MetricVersion:
        try:
            return self._versions[name][version]
        except KeyError as exc:
            raise MetricDefinitionError(
                f"Metric {name!r} version {version!r} is not registered.",
                suggestions=["Register the definition before executing it."],
                context={"metric": name, "version": version, "known_versions": sorted(self._versions.get(name, {}))},
            ) from exc

    def latest(self, name: str) -> MetricVersion:
        by_version = self._versions.get(name)
        if not by_version:
            raise MetricDefinitionError(f"Metric {name!r} is not registered.")
        # Version labels are opaque strings; ``latest`` means most recently registered.
        return next(reversed(by_version.values()))

    def versions(self, name: str) -> tuple[str, ...]:
        return tuple(self._versions.get(name, {}))

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._versions))

    def inventory_digest(self) -> str:
        """Digest of every registered definition, for reproducible metric builds."""
        payload = [
            [name, version, metric.definition_digest, metric.schema_digest]
            for name in sorted(self._versions)
            for version, metric in sorted(self._versions[name].items())
        ]
        return _sha256("omniforge-metric-inventory-v1|" + _canonical_json(payload))


def coerce_evidence(evidence: MetricEvidence | Mapping[str, Any]) -> MetricEvidence:
    """Accept either an evidence object or its ``to_dict()`` form."""
    if isinstance(evidence, MetricEvidence):
        return evidence
    if not isinstance(evidence, Mapping):
        raise DataValidationError("Metric evidence must be a MetricEvidence or its mapping form.")
    try:
        return MetricEvidence(
            metric=str(evidence["metric"]),
            version=str(evidence["version"]),
            definition_digest=str(evidence["definition_digest"]),
            schema_digest=str(evidence["schema_digest"]),
            engine=str(evidence["engine"]),
            engine_version=str(evidence["engine_version"]),
            source_fingerprint=str(evidence["source_fingerprint"]),
            query=str(evidence["query"]),
        )
    except KeyError as exc:
        raise DataValidationError(f"Metric evidence is missing required field {exc.args[0]!r}.") from exc


def validate_result_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the shape every engine must return for a grouped or scalar metric."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataValidationError("A metric execution must return at least one row.")
    return frame


def select_columns(frame: pd.DataFrame, metric: MetricVersion) -> pd.DataFrame:
    """Validate that every column the definition needs is present, without adding any."""
    missing = [name for name in metric.required_columns() if name not in frame.columns]
    if missing:
        raise DataValidationError(
            f"Metric {metric.name!r} cannot execute: source is missing required columns.",
            suggestions=["Fix the source schema, or register a metric version for this schema."],
            context={"metric": metric.name, "version": metric.version, "missing_columns": missing},
        )
    return frame
