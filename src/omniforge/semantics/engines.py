"""Engine-portable metric execution with real DuckDB and Polars pushdown.

Three engines are supported and they are *not* interchangeable by accident:

* :attr:`MetricEngine.PANDAS` — in-process reference implementation. Always available.
* :attr:`MetricEngine.DUCKDB` — the aggregate and predicate are executed by DuckDB's SQL
  engine over a registered relation; Python does not see the rows.
* :attr:`MetricEngine.POLARS` — the aggregate and predicate are expressed as a Polars lazy
  plan and collected by the streaming engine; Python does not see the rows.

Nulls, grouping, and time zone handling differ subtly between engines. Rather than promising
equality, this module:

1. fixes the semantics each aggregate must have (nulls skipped, ``count`` counts rows,
   all-null ``sum`` is ``0.0``, all-null ``mean``/``median`` is ``NaN``);
2. emits engine-appropriate SQL / expressions for exactly those semantics;
3. exposes :func:`assert_engine_parity`, which executes the same metric on several engines
   and *fails* when their results disagree beyond a declared tolerance, so a divergence is a
   test failure instead of a silent difference between a report and its audit.

Time zones: a ``datetime`` column is normalised to UTC instants before aggregation on every
engine, and grouping is performed on the UTC instant, not on a local wall-clock value. This
is why a naive and a tz-aware column that denote the same instant group together, and why
two columns in different zones that denote different instants do not.

Not provided: joins inside a metric definition, SQL dialect translation for arbitrary
expressions, and approximate aggregates. The filter grammar is a restricted boolean
expression parsed here — never passed through raw — so an injected predicate cannot reach
the engine.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from omniforge.core.exceptions import DataValidationError, DependencyMissingError, OmniForgeError
from omniforge.core.performance import compute_df_fingerprint
from omniforge.core.utils import is_package_available
from omniforge.semantics.metrics import (
    AggregateKind,
    MetricEvidence,
    MetricResult,
    MetricVersion,
    _coerce_scalar,
    select_columns,
    validate_result_frame,
)


class MetricEngine(StrEnum):
    """Execution engine for a semantic metric."""

    PANDAS = "pandas"
    DUCKDB = "duckdb"
    POLARS = "polars"


class MetricExecutionError(OmniForgeError):
    """Raised when an engine cannot execute a metric definition faithfully."""

    default_error_code = "OmniForge-METRIC-003"


class UnsupportedPushdownError(MetricExecutionError):
    """Raised when a definition cannot be pushed down without changing its semantics."""

    default_error_code = "OmniForge-METRIC-004"


# --------------------------------------------------------------------------------------------
# Restricted predicate grammar
# --------------------------------------------------------------------------------------------
#
# Grammar (deliberately tiny, and parsed rather than forwarded):
#
#   predicate := comparison (("AND" | "OR") comparison)*
#   comparison := operand OP operand
#   operand   := IDENTIFIER | NUMBER | 'string' | NULL
#   OP        := = | != | < | <= | > | >= | IS NULL | IS NOT NULL
#
# No parentheses, no functions, no subqueries. Anything outside the grammar raises rather
# than being interpreted, because an unparsed predicate is an injection surface.

_TOKEN_RE = re.compile(
    r"""
    \s*(?:
        (?P<op><=|>=|!=|<>|=|<|>)
      | (?P<paren>[()])
      | (?P<number>-?\d+(?:\.\d+)?)
      | (?P<string>'(?:[^']|'')*')
      | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
    )""",
    re.VERBOSE,
)

_ALLOWED_KEYWORDS = frozenset({"AND", "OR", "IS", "NOT", "NULL", "TRUE", "FALSE"})
_COMPARISON_OPS = frozenset({"=", "!=", "<>", "<", "<=", ">", ">="})


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    value: str
    position: int


@dataclass(frozen=True, slots=True)
class _Comparison:
    column: str
    op: str
    literal: str | float | bool | None
    literal_kind: str  # "number" | "string" | "boolean" | "null"


@dataclass(frozen=True, slots=True)
class ParsedPredicate:
    """A validated predicate: a conjunction/disjunction of simple comparisons."""

    comparisons: tuple[_Comparison, ...]
    connectors: tuple[str, ...]  # length len(comparisons) - 1, each "AND" or "OR"

    def columns(self) -> tuple[str, ...]:
        return tuple(sorted({comparison.column for comparison in self.comparisons}))


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    text = expression.rstrip()
    while position < len(text):
        match = _TOKEN_RE.match(text, position)
        if match is None or match.end() == match.start():
            raise UnsupportedPushdownError(
                "The metric filter contains a token outside the supported predicate grammar.",
                suggestions=[
                    "Use simple comparisons combined with AND/OR, for example: region = 'EMEA' AND score >= 0.5",
                ],
                context={"position": position, "fragment": text[position : position + 24]},
            )
        kind = match.lastgroup or ""
        tokens.append(_Token(kind=kind, value=match.group(kind), position=position))
        position = match.end()
    if not tokens:
        raise UnsupportedPushdownError("The metric filter is empty.")
    return tokens


def parse_predicate(expression: str) -> ParsedPredicate:
    """Parse the restricted predicate grammar, rejecting anything else."""
    tokens = _tokenize(expression)
    comparisons: list[_Comparison] = []
    connectors: list[str] = []
    index = 0
    expect_comparison = True
    while index < len(tokens):
        token = tokens[index]
        if expect_comparison:
            if token.kind != "ident":
                raise UnsupportedPushdownError(
                    "A predicate comparison must start with a column name.",
                    context={"found": token.value, "position": token.position},
                )
            column = token.value
            if column.upper() in _ALLOWED_KEYWORDS:
                raise UnsupportedPushdownError(f"Reserved word {column!r} cannot be used as a column.")
            index += 1
            if index >= len(tokens):
                raise UnsupportedPushdownError("A predicate comparison ended after the column name.")
            # Optional NULL test: COLUMN IS [NOT] NULL
            if tokens[index].kind == "ident" and tokens[index].value.upper() == "IS":
                index += 1
                negated = False
                if index < len(tokens) and tokens[index].kind == "ident" and tokens[index].value.upper() == "NOT":
                    negated = True
                    index += 1
                if index >= len(tokens) or tokens[index].value.upper() != "NULL":
                    raise UnsupportedPushdownError("Only 'IS NULL' and 'IS NOT NULL' are supported after IS.")
                index += 1
                comparisons.append(_Comparison(column=column, op="IS NOT NULL" if negated else "IS NULL", literal=None, literal_kind="null"))
            else:
                op_token = tokens[index]
                if op_token.kind != "op" or op_token.value not in _COMPARISON_OPS:
                    raise UnsupportedPushdownError(
                        "Expected a comparison operator after the column name.",
                        context={"found": op_token.value},
                    )
                index += 1
                if index >= len(tokens):
                    raise UnsupportedPushdownError("A predicate comparison is missing its literal.")
                literal_token = tokens[index]
                literal, literal_kind = _parse_literal(literal_token)
                index += 1
                comparisons.append(
                    _Comparison(column=column, op=op_token.value, literal=literal, literal_kind=literal_kind)
                )
            expect_comparison = False
        else:
            if token.kind != "ident" or token.value.upper() not in ("AND", "OR"):
                raise UnsupportedPushdownError(
                    "Predicate comparisons must be joined by AND or OR.",
                    context={"found": token.value},
                )
            connectors.append(token.value.upper())
            index += 1
            expect_comparison = True
    if not comparisons:
        raise UnsupportedPushdownError("The metric filter contains no comparison.")
    if len(connectors) != len(comparisons) - 1:
        raise UnsupportedPushdownError("The metric filter is incomplete: a comparison is missing.")
    return ParsedPredicate(comparisons=tuple(comparisons), connectors=tuple(connectors))


def _parse_literal(token: _Token) -> tuple[str | float | bool | None, str]:
    if token.kind == "number":
        return float(token.value), "number"
    if token.kind == "string":
        return token.value[1:-1].replace("''", "'"), "string"
    if token.kind == "ident":
        upper = token.value.upper()
        if upper == "NULL":
            return None, "null"
        if upper == "TRUE":
            return True, "boolean"
        if upper == "FALSE":
            return False, "boolean"
    raise UnsupportedPushdownError(
        "A predicate literal must be a number, a quoted string, TRUE, FALSE, or NULL.",
        context={"found": token.value},
    )


# --------------------------------------------------------------------------------------------
# Semantic SQL / expression generation
# --------------------------------------------------------------------------------------------


def _row_count_alias(metric: MetricVersion) -> str:
    return "metric_value"


def _quote_identifier(value: str) -> str:
    """Preserve a source identifier as one SQL identifier, including embedded quotes."""
    return '"' + value.replace('"', '""') + '"'


def _aggregate_sql(metric: MetricVersion, *, dialect: str) -> str:
    """Emit the aggregate expression with the documented null semantics."""
    column = _quote_identifier(metric.column) if metric.column is not None else ""
    kind = metric.aggregate
    if kind is AggregateKind.COUNT:
        return "CAST(COUNT(*) AS DOUBLE)"
    if kind is AggregateKind.COUNT_NON_NULL:
        return f"CAST(COUNT({column}) AS DOUBLE)"
    if kind is AggregateKind.COUNT_DISTINCT:
        return f"CAST(COUNT(DISTINCT {column}) AS DOUBLE)"
    if kind is AggregateKind.SUM:
        # Both engines and pandas report 0.0 for an all-null sum. COALESCE makes that
        # explicit instead of depending on an engine default.
        return f"CAST(COALESCE(SUM({column}), 0.0) AS DOUBLE)"
    if kind is AggregateKind.MEAN:
        return f"CAST(AVG(CAST({column} AS DOUBLE)) AS DOUBLE)"
    if kind is AggregateKind.MIN:
        return f"CAST(MIN({column}) AS DOUBLE)"
    if kind is AggregateKind.MAX:
        return f"CAST(MAX({column}) AS DOUBLE)"
    if kind is AggregateKind.MEDIAN:
        if dialect == "duckdb":
            return f"CAST(MEDIAN(CAST({column} AS DOUBLE)) AS DOUBLE)"
        if dialect == "polars":
            return f"CAST(MEDIAN(CAST({column} AS DOUBLE)) AS DOUBLE)"
        raise UnsupportedPushdownError("Median pushdown is only defined for DuckDB and Polars.")
    raise UnsupportedPushdownError(f"Aggregate {kind.value!r} has no pushdown translation.")


def _literal_sql(comparison: _Comparison) -> str:
    if comparison.literal_kind == "null":
        return "NULL"
    if comparison.literal_kind == "boolean":
        return "TRUE" if comparison.literal else "FALSE"
    if comparison.literal_kind == "number":
        return repr(float(comparison.literal))  # type: ignore[arg-type]  # validated numeric literal
    return "'" + str(comparison.literal).replace("'", "''") + "'"


def _predicate_sql(predicate: ParsedPredicate) -> str:
    parts: list[str] = []
    for position, comparison in enumerate(predicate.comparisons):
        column = _quote_identifier(comparison.column)
        if comparison.op in ("IS NULL", "IS NOT NULL"):
            clause = f"{column} {comparison.op}"
        else:
            clause = f"{column} {comparison.op} {_literal_sql(comparison)}"
        parts.append(f"({clause})")
        if position < len(predicate.connectors):
            parts.append(predicate.connectors[position])
    return " ".join(parts)


def _datetime_columns(metric: MetricVersion) -> frozenset[str]:
    return frozenset(column.name for column in metric.columns if column.dtype == "datetime")


def _utc_instant_sql(identifier: str) -> str:
    """Render a timestamp as a canonical UTC instant string.

    Engines format timestamps differently (DuckDB uses ``+00``, Polars ``+00:00``). Grouping
    on the raw value keeps the comparison correct but makes the *rendered* key engine
    dependent, so datetime group keys are projected as ``strftime`` of the UTC instant.
    """
    return f"strftime({identifier} AT TIME ZONE 'UTC', '%Y-%m-%dT%H:%M:%S.%fZ')"


def build_duckdb_query(metric: MetricVersion, *, predicate: ParsedPredicate | None = None) -> str:
    """Build the DuckDB SQL for a metric. Quoted identifiers only; no user text is interpolated raw."""
    aggregate = _aggregate_sql(metric, dialect="duckdb")
    select_parts = [f'{aggregate} AS "{_row_count_alias(metric)}"']
    group_parts: list[str] = []
    order_parts: list[str] = []
    datetimes = _datetime_columns(metric)
    for column in metric.group_by:
        identifier = _quote_identifier(column)
        expression = _utc_instant_sql(identifier) if column in datetimes else identifier
        select_parts.insert(0, f"{expression} AS {identifier}")
        group_parts.append(identifier)
        order_parts.append(identifier)
    query = f"SELECT {', '.join(select_parts)} FROM metric_source"
    if predicate is not None:
        query += f" WHERE {_predicate_sql(predicate)}"
    if group_parts:
        query += f" GROUP BY {', '.join(group_parts)} ORDER BY {', '.join(order_parts)}"
    return query


def build_polars_expressions(metric: MetricVersion, *, predicate: ParsedPredicate | None = None) -> list[Any]:
    """Build the projection expressions for a metric, preserving the documented null semantics.

    ``predicate`` is accepted for signature symmetry with :func:`build_duckdb_query`; it is
    applied by :func:`build_polars_predicate` and must not appear in the projection.
    """
    import polars as pl

    column = pl.col(metric.column) if metric.column is not None else None
    kind = metric.aggregate
    if kind is AggregateKind.COUNT:
        aggregate = pl.len().cast(pl.Float64)
    elif kind is AggregateKind.COUNT_NON_NULL:
        assert column is not None
        aggregate = column.count().cast(pl.Float64)
    elif kind is AggregateKind.COUNT_DISTINCT:
        assert column is not None
        # Polars n_unique() counts null as a distinct value, unlike SQL COUNT(DISTINCT) and
        # pandas nunique(dropna=True). Drop nulls explicitly so all three agree.
        aggregate = column.drop_nulls().n_unique().cast(pl.Float64)
    elif kind is AggregateKind.SUM:
        assert column is not None
        aggregate = column.sum().fill_null(0.0).cast(pl.Float64)
    elif kind is AggregateKind.MEAN:
        assert column is not None
        aggregate = column.cast(pl.Float64).mean().cast(pl.Float64)
    elif kind is AggregateKind.MIN:
        assert column is not None
        aggregate = column.cast(pl.Float64).min().cast(pl.Float64)
    elif kind is AggregateKind.MAX:
        assert column is not None
        aggregate = column.cast(pl.Float64).max().cast(pl.Float64)
    elif kind is AggregateKind.MEDIAN:
        assert column is not None
        aggregate = column.cast(pl.Float64).median().cast(pl.Float64)
    else:  # pragma: no cover - closed enum
        raise UnsupportedPushdownError(f"Aggregate {kind.value!r} has no Polars translation.")
    datetimes = _datetime_columns(metric)
    expressions: list[Any] = [
        (
            pl.col(name).dt.convert_time_zone("UTC").dt.strftime("%Y-%m-%dT%H:%M:%S.%6fZ").alias(name)
            if name in datetimes
            else pl.col(name).alias(name)
        )
        for name in metric.group_by
    ]
    expressions.append(aggregate.alias(_row_count_alias(metric)))

    return expressions


def build_polars_predicate(predicate: ParsedPredicate) -> Any:
    """Build a Polars boolean expression for a parsed predicate.

    Applied with ``LazyFrame.filter`` over the source columns. It is deliberately *not*
    projected as a select alias: a filter must run before aggregation on the raw frame.
    """
    import polars as pl

    def comparison_expr(comparison: _Comparison) -> Any:
        target = pl.col(comparison.column)
        if comparison.op == "IS NULL":
            return target.is_null()
        if comparison.op == "IS NOT NULL":
            return target.is_not_null()
        literal = comparison.literal
        op = comparison.op
        if op == "=":
            return target == literal
        if op in ("!=", "<>"):
            return target != literal
        if op == "<":
            return target < literal
        if op == "<=":
            return target <= literal
        if op == ">":
            return target > literal
        if op == ">=":
            return target >= literal
        raise UnsupportedPushdownError(f"Unsupported comparison operator {op!r}.")  # pragma: no cover

    combined = comparison_expr(predicate.comparisons[0])
    for connector, comparison in zip(predicate.connectors, predicate.comparisons[1:], strict=True):
        right = comparison_expr(comparison)
        combined = (combined & right) if connector == "AND" else (combined | right)
    return combined


# --------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------


def _normalise_frame(frame: pd.DataFrame, metric: MetricVersion) -> pd.DataFrame:
    """Normalise datetimes to UTC instants so every engine groups identically."""
    working = select_columns(frame, metric).copy()
    for name in metric.required_columns():
        series = working[name]
        if isinstance(series.dtype, pd.DatetimeTZDtype):
            working[name] = series.dt.tz_convert("UTC")
        elif pd.api.types.is_datetime64_any_dtype(series.dtype):
            # is_datetime64_any_dtype is true for tz-aware too, so this is the naive branch.
            working[name] = series.dt.tz_localize("UTC")
    return working


def _source_fingerprint(frame: pd.DataFrame, metric: MetricVersion) -> str:
    """Fingerprint only the columns the metric reads, so unrelated edits do not invalidate it.

    This is what makes lineage invalidation *targeted*: an upstream change to a column the
    metric never reads must not invalidate the metric's evidence.

    ``compute_df_fingerprint`` emits a blake2b-128 (32 hex characters) content hash used for
    in-process caching. Evidence fields are SHA-256 so that every digest in a release record
    has one length; the cache fingerprint is folded in rather than truncated.
    """
    columns = list(metric.required_columns())
    subset = frame.loc[:, columns] if columns else frame
    return hashlib.sha256(b"omniforge-metric-source-v1|" + compute_df_fingerprint(subset).encode("ascii")).hexdigest()


def _engine_version(engine: MetricEngine) -> str:
    package = {"pandas": "pandas", "duckdb": "duckdb", "polars": "polars"}[engine.value]
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:  # pragma: no cover - pandas is a hard dependency
        return "unknown"


def _require_engine(engine: MetricEngine) -> None:
    if engine is MetricEngine.DUCKDB:
        try:
            import duckdb  # noqa: F401
        except ImportError as exc:
            raise DependencyMissingError(
                "DuckDB pushdown was requested but 'duckdb' is not installed.",
                suggestions=["Install the 'data' extra, or execute with MetricEngine.PANDAS."],
            ) from exc
    if engine is MetricEngine.POLARS:
        try:
            import polars  # noqa: F401
        except ImportError as exc:
            raise DependencyMissingError(
                "Polars pushdown was requested but 'polars' is not installed.",
                suggestions=["Install the 'data' extra, or execute with MetricEngine.PANDAS."],
            ) from exc
        # Polars converts a pandas frame through Arrow whenever a column is not backed by a
        # plain numpy dtype (object/string columns are the common case). Without pyarrow that
        # surfaces as an opaque ImportError from inside Polars, so fail closed here instead.
        if not is_package_available("pyarrow"):
            raise DependencyMissingError(
                "The Polars metric engine needs 'pyarrow' to convert pandas frames with "
                "non-numpy-backed columns.",
                suggestions=[
                    "Install the 'data' extra, or execute with MetricEngine.PANDAS.",
                    "Casting object columns to categorical or numeric dtype also avoids the conversion.",
                ],
                context={"engine": engine.value, "package": "pyarrow"},
            )


def _execute_pandas(frame: pd.DataFrame, metric: MetricVersion, predicate: ParsedPredicate | None) -> tuple[list[dict[str, Any]], float | None, int]:
    working = frame
    if predicate is not None:
        mask = pd.Series(True, index=working.index)
        for position, comparison in enumerate(predicate.comparisons):
            clause = _pandas_comparison(working, comparison)
            if position == 0:
                mask = clause
            else:
                connector = predicate.connectors[position - 1]
                mask = (mask & clause) if connector == "AND" else (mask | clause)
        working = working.loc[mask]
    rows_scanned = int(len(working))
    if metric.group_by:
        grouped = working.groupby(list(metric.group_by), dropna=False, observed=True, sort=True)
        groups: list[dict[str, Any]] = []
        values: list[float | None] = []
        for key, chunk in grouped:
            key_tuple = key if isinstance(key, tuple) else (key,)
            row = {name: _jsonable(value) for name, value in zip(metric.group_by, key_tuple, strict=True)}
            value = _pandas_aggregate(chunk, metric)
            row[_row_count_alias(metric)] = value
            groups.append(row)
            values.append(value)
        return groups, None, rows_scanned
    return [], _pandas_aggregate(working, metric), rows_scanned


def _jsonable(value: Any) -> Any:
    if value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        instant = value.tz_convert("UTC") if value.tzinfo is not None else value.tz_localize("UTC")
        return instant.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _pandas_comparison(frame: pd.DataFrame, comparison: _Comparison) -> pd.Series:
    series = frame[comparison.column]
    if comparison.op == "IS NULL":
        return series.isna()
    if comparison.op == "IS NOT NULL":
        return series.notna()
    if comparison.literal_kind == "number" and not pd.api.types.is_numeric_dtype(series):
        raise MetricExecutionError(
            f"Predicate compares non-numeric column {comparison.column!r} to a number.",
            suggestions=["Compare numeric columns to numbers and text columns to quoted strings."],
        )
    literal = comparison.literal
    if comparison.op == "=":
        return series == literal
    if comparison.op in ("!=", "<>"):
        return series != literal
    if comparison.op == "<":
        return series < literal
    if comparison.op == "<=":
        return series <= literal
    if comparison.op == ">":
        return series > literal
    if comparison.op == ">=":
        return series >= literal
    raise MetricExecutionError(f"Unsupported comparison operator {comparison.op!r}.")  # pragma: no cover


def _pandas_aggregate(frame: pd.DataFrame, metric: MetricVersion) -> float | None:
    kind = metric.aggregate
    if kind is AggregateKind.COUNT:
        return float(len(frame))
    series = frame[metric.column] if metric.column is not None else None
    assert series is not None
    if kind is AggregateKind.COUNT_NON_NULL:
        return float(series.notna().sum())
    if kind is AggregateKind.COUNT_DISTINCT:
        return float(series.dropna().nunique())
    numeric = pd.to_numeric(series, errors="coerce")
    if kind is AggregateKind.SUM:
        total = numeric.sum(min_count=0)
        return 0.0 if pd.isna(total) else float(total)
    if kind is AggregateKind.MEAN:
        return float(numeric.mean()) if numeric.notna().any() else float("nan")
    if kind is AggregateKind.MIN:
        return float(numeric.min()) if numeric.notna().any() else None
    if kind is AggregateKind.MAX:
        return float(numeric.max()) if numeric.notna().any() else None
    if kind is AggregateKind.MEDIAN:
        return float(numeric.median()) if numeric.notna().any() else float("nan")
    raise MetricExecutionError(f"Unsupported aggregate {kind.value!r}.")  # pragma: no cover


def _execute_duckdb(
    frame: pd.DataFrame, metric: MetricVersion, predicate: ParsedPredicate | None,
) -> tuple[list[dict[str, Any]], float | None, int, str]:
    import duckdb

    query = build_duckdb_query(metric, predicate=predicate)
    connection = duckdb.connect(config={
        "enable_external_access": False,
        "autoload_known_extensions": False,
        "autoinstall_known_extensions": False,
    })
    try:
        connection.register("metric_source", frame)
        result = connection.sql(query).df()
    finally:
        connection.close()
    return _frame_to_result(result, metric, query)


def _execute_polars(
    frame: pd.DataFrame, metric: MetricVersion, predicate: ParsedPredicate | None,
) -> tuple[list[dict[str, Any]], float | None, int, str]:
    import polars as pl

    expressions = build_polars_expressions(metric, predicate=predicate)
    lazy = pl.from_pandas(frame).lazy()
    if predicate is not None:
        lazy = lazy.filter(build_polars_predicate(predicate))
    if metric.group_by:
        # Aggregations must be evaluated per group; a bare select would broadcast the
        # global aggregate across every group key. The key projections are already emitted
        # by group_by(), so they must not be repeated inside agg().
        keys = set(metric.group_by)
        aggregations = [expression for expression in expressions if expression.meta.output_name() not in keys]
        plan = lazy.group_by(list(metric.group_by)).agg(aggregations).sort(list(metric.group_by))
    else:
        plan = lazy.select(expressions)
    result = plan.collect().to_pandas()
    query = repr(plan.explain())
    return _frame_to_result(result, metric, query)


def _canonical_instant(value: Any) -> Any:
    """Render a datetime group key as a canonical UTC instant string.

    Each engine renders timestamps differently (pandas ``+00:00``, DuckDB ``+00``, Polars
    ``+00:00``), so the canonical form is fixed here at the shared boundary rather than
    relying on per-engine formatting. Non-datetime values pass through unchanged.
    """
    if isinstance(value, str) and _looks_like_instant(value):
        parsed = pd.Timestamp(value)
        if parsed.tzinfo is None:
            parsed = parsed.tz_localize("UTC")
        return parsed.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"
    return value


def _looks_like_instant(value: str) -> bool:
    return len(value) >= 19 and value[4] == "-" and value[7] == "-" and value[10] in "T " and value[-1] in "Z+"


def _frame_to_result(
    frame: pd.DataFrame, metric: MetricVersion, query: str,
) -> tuple[list[dict[str, Any]], float | None, int, str]:
    validate_result_frame(frame)
    alias = _row_count_alias(metric)
    if alias not in frame.columns:
        raise MetricExecutionError(
            "The engine did not return the metric value column.",
            context={"metric": metric.name, "columns": [str(column) for column in frame.columns]},
        )
    if metric.group_by:
        groups: list[dict[str, Any]] = []
        for record in frame.to_dict("records"):
            row = {name: _canonical_instant(_jsonable(record[name])) for name in metric.group_by}
            row[alias] = _coerce_scalar(record[alias], metric.aggregate)
            groups.append(row)
        return groups, None, 0, query
    return [], _coerce_scalar(frame[alias].iloc[0], metric.aggregate), 0, query


def execute_metric(
    frame: pd.DataFrame,
    metric: MetricVersion,
    *,
    engine: MetricEngine = MetricEngine.PANDAS,
) -> MetricResult:
    """Execute ``metric`` over ``frame`` on ``engine`` and return value plus evidence."""
    if not isinstance(frame, pd.DataFrame):
        raise DataValidationError("execute_metric expects a pandas DataFrame.")
    if not isinstance(metric, MetricVersion):
        raise DataValidationError("execute_metric expects a MetricVersion.")
    _require_engine(engine)
    working = _normalise_frame(frame, metric)
    predicate = parse_predicate(metric.filter_expression) if metric.filter_expression else None
    fingerprint = _source_fingerprint(working, metric)

    if engine is MetricEngine.PANDAS:
        groups, value, rows_scanned = _execute_pandas(working, metric, predicate)
        query = "pandas-reference"
    elif engine is MetricEngine.DUCKDB:
        groups, value, _unused, query = _execute_duckdb(working, metric, predicate)
        rows_scanned = _count_scanned_duckdb(working, predicate)
    elif engine is MetricEngine.POLARS:
        groups, value, _unused, query = _execute_polars(working, metric, predicate)
        rows_scanned = _count_scanned_polars(working, predicate)
    else:  # pragma: no cover - closed enum
        raise MetricExecutionError(f"Unsupported engine {engine!r}.")

    evidence = MetricEvidence(
        metric=metric.name,
        version=metric.version,
        definition_digest=metric.definition_digest,
        schema_digest=metric.schema_digest,
        engine=engine.value,
        engine_version=_engine_version(engine),
        source_fingerprint=fingerprint,
        query=query,
    )
    return MetricResult(
        metric=metric.name,
        version=metric.version,
        value=value,
        groups=tuple(groups),
        evidence=evidence,
        rows_scanned=rows_scanned,
    )


def _count_scanned_pandas(frame: pd.DataFrame, predicate: ParsedPredicate | None) -> int:
    if predicate is None:
        return int(len(frame))
    mask = pd.Series(True, index=frame.index)
    for position, comparison in enumerate(predicate.comparisons):
        clause = _pandas_comparison(frame, comparison)
        if position == 0:
            mask = clause
        else:
            connector = predicate.connectors[position - 1]
            mask = (mask & clause) if connector == "AND" else (mask | clause)
    return int(mask.sum())


def _count_scanned_polars(frame: pd.DataFrame, predicate: ParsedPredicate | None) -> int:
    """Count predicate-passing rows with Polars, so the number is engine-derived."""
    if predicate is None:
        return int(len(frame))
    import polars as pl

    lazy = (
        pl.from_pandas(frame)
        .lazy()
        .filter(build_polars_predicate(predicate))
        .select(pl.len().alias("n"))
    )
    return int(lazy.collect().to_dicts()[0]["n"])


def _count_scanned_duckdb(frame: pd.DataFrame, predicate: ParsedPredicate | None) -> int:
    """Count rows that survive the predicate, using DuckDB so the number is engine-derived."""
    if predicate is None:
        return int(len(frame))
    import duckdb

    query = f"SELECT CAST(COUNT(*) AS BIGINT) FROM metric_source WHERE {_predicate_sql(predicate)}"
    connection = duckdb.connect(config={
        "enable_external_access": False,
        "autoload_known_extensions": False,
        "autoinstall_known_extensions": False,
    })
    try:
        connection.register("metric_source", frame)
        # DuckDB 2.0 relations keep no result across calls; fetch explicitly.
        return int(connection.sql(query).limit(1).fetchall()[0][0])
    finally:
        connection.close()


def assert_engine_parity(
    frame: pd.DataFrame,
    metric: MetricVersion,
    *,
    engines: Sequence[MetricEngine] = (MetricEngine.DUCKDB, MetricEngine.POLARS),
    reference: MetricEngine = MetricEngine.PANDAS,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """Execute on several engines and raise if any disagrees with the reference.

    Comparison is order-insensitive for grouped metrics: the group keys are matched as a set,
    because engine sort order is not part of the metric's semantics. Null values must agree
    as nulls (``NaN`` matches ``NaN``), and a missing group is a failure, not an empty group.
    """
    baseline = execute_metric(frame, metric, engine=reference)
    report: dict[str, Any] = {
        "metric": metric.name,
        "version": metric.version,
        "reference_engine": reference.value,
        "reference_evidence": baseline.evidence.evidence_digest,
        "engines": {},
    }
    for engine in engines:
        candidate = execute_metric(frame, metric, engine=engine)
        _assert_results_match(baseline, candidate, rtol=rtol, atol=atol)
        report["engines"][engine.value] = {
            "engine_version": candidate.evidence.engine_version,
            "evidence_digest": candidate.evidence.evidence_digest,
            "value": candidate.value,
            "groups": [dict(group) for group in candidate.groups],
            "matched": True,
        }
    return report


def _assert_results_match(reference: MetricResult, candidate: MetricResult, *, rtol: float, atol: float) -> None:
    if reference.metric != candidate.metric or reference.version != candidate.version:
        raise MetricExecutionError("Parity check compared different metric definitions.")
    if not reference.groups:
        _assert_scalars_match(reference.value, candidate.value, rtol=rtol, atol=atol, label="scalar metric")
        if candidate.groups:
            raise MetricExecutionError("Engine returned groups for a scalar metric.")
        return
    alias = _row_count_alias(MetricVersion(name="p", version="v", aggregate=AggregateKind.COUNT))
    key_names = tuple(name for name in reference.groups[0] if name != alias)
    reference_index = {_group_key(group, key_names): group[alias] for group in reference.groups}
    candidate_index = {_group_key(group, key_names): group[alias] for group in candidate.groups}
    if reference_index.keys() != candidate_index.keys():
        missing = set(reference_index) - set(candidate_index)
        extra = set(candidate_index) - set(reference_index)
        raise MetricExecutionError(
            "Engines produced different group keys for the same metric.",
            context={"missing_groups": sorted(missing)[:5], "unexpected_groups": sorted(extra)[:5]},
        )
    for key in reference_index:
        _assert_scalars_match(
            reference_index[key], candidate_index[key], rtol=rtol, atol=atol, label=f"group {key!r}",
        )


def _group_key(group: Mapping[str, Any], key_names: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(_comparable(group[name]) for name in key_names)


def _comparable(value: Any) -> Any:
    if value is None or value is pd.NaT:
        return ("<null>",)
    if isinstance(value, float) and math.isnan(value):
        return ("<null>",)
    if isinstance(value, pd.Timestamp):
        return ("<ts>", value.tz_convert("UTC").isoformat() if value.tzinfo else value.isoformat())
    return ("<value>", value)


def _assert_scalars_match(
    expected: float | None, actual: float | None, *, rtol: float, atol: float, label: str,
) -> None:
    expected_nan = expected is not None and isinstance(expected, float) and math.isnan(expected)
    actual_nan = actual is not None and isinstance(actual, float) and math.isnan(actual)
    if expected_nan or actual_nan:
        if not (expected_nan and actual_nan):
            raise MetricExecutionError(
                f"Engines disagree on a null aggregate result for {label}.",
                context={"reference": expected, "candidate": actual},
            )
        return
    if expected is None or actual is None:
        if expected is not actual:
            raise MetricExecutionError(
                f"Engines disagree on the presence of a value for {label}.",
                context={"reference": expected, "candidate": actual},
            )
        return
    if not math.isclose(expected, actual, rel_tol=rtol, abs_tol=atol):
        raise MetricExecutionError(
            f"Engines disagree on the metric value for {label} beyond tolerance.",
            context={"reference": expected, "candidate": actual, "rtol": rtol, "atol": atol},
        )
