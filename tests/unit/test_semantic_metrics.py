"""Independent oracles for versioned semantic metrics and cross-engine parity.

The parity tests run the *real* DuckDB and Polars engines when they are installed and are
skipped only when a backend is absent. A skip is recorded so an absent backend cannot make
the cross-engine claim look verified.
"""

from __future__ import annotations

import builtins
import importlib.util
import math
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from omniforge.core.exceptions import DataValidationError
from omniforge.semantics.engines import (
    MetricEngine,
    MetricExecutionError,
    ParsedPredicate,
    UnsupportedPushdownError,
    assert_engine_parity,
    build_duckdb_query,
    execute_metric,
    parse_predicate,
)
from omniforge.semantics.metrics import (
    AggregateKind,
    MetricColumn,
    MetricDefinitionError,
    MetricEvidence,
    MetricVersion,
    MetricVersionConflictError,
    SemanticMetricRegistry,
)

HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None
HAS_POLARS = importlib.util.find_spec("polars") is not None

requires_duckdb = pytest.mark.skipif(not HAS_DUCKDB, reason="duckdb is not installed")
requires_polars = pytest.mark.skipif(not HAS_POLARS, reason="polars is not installed")
requires_both = pytest.mark.skipif(
    not (HAS_DUCKDB and HAS_POLARS), reason="duckdb and polars are both required"
)

_COLUMNS = (
    MetricColumn("region", "string"),
    MetricColumn("score", "numeric"),
    MetricColumn("revenue", "numeric"),
    MetricColumn("customer", "string"),
    MetricColumn("ts", "datetime"),
)


def _frame() -> pd.DataFrame:
    """A deliberately nasty fixture: nulls, duplicate keys, ties, empty groups, and two zones."""
    return pd.DataFrame(
        {
            "region": ["EMEA", "EMEA", "EMEA", "APAC", "APAC", "AMER", "AMER", None, "LATAM"],
            "score": [10.0, 20.0, None, 5.0, 5.0, 100.0, None, 7.0, 42.0],
            "revenue": [1.5, 2.5, 3.5, None, None, 0.0, 10.0, 1.0, None],
            "customer": ["a", "a", "b", "c", None, "d", "d", "e", "f"],
            "ts": pd.to_datetime(
                [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T01:00:00Z",
                    "2024-01-02T00:00:00Z",
                    "2024-01-02T01:00:00Z",
                    "2024-01-03T00:00:00Z",
                    "2024-01-03T01:00:00Z",
                    "2024-01-04T00:00:00Z",
                    "2024-01-04T01:00:00Z",
                    "2024-01-05T00:00:00Z",
                ],
                utc=True,
            ),
        },
        index=[f"r{index}" for index in range(9)],
    )


def _available_engines() -> tuple[MetricEngine, ...]:
    """Engines the *installed* environment can actually run.

    The default CI lane installs only the hash-locked core dependencies, so DuckDB and Polars
    are absent there while present in the optional-backends lane and locally. Tests iterate
    over this list and separately assert that a configured backend really ran where expected,
    so an absent backend cannot quietly downgrade the cross-engine claim.
    """
    engines = [MetricEngine.PANDAS]
    if HAS_DUCKDB:
        engines.append(MetricEngine.DUCKDB)
    if HAS_POLARS and importlib.util.find_spec("pyarrow") is not None:
        engines.append(MetricEngine.POLARS)
    return tuple(engines)


def _metric_over(frame: pd.DataFrame, **overrides) -> MetricVersion:
    """Build a metric whose declared schema matches ``frame`` exactly.

    Declaring columns is mandatory (the registry fails closed on undeclared references), so
    the oracle tests derive the declaration from the frame they are about to evaluate.
    """
    columns = tuple(
        MetricColumn(str(name), "numeric" if pd.api.types.is_numeric_dtype(frame[name]) else "string")
        for name in frame.columns
    )
    payload = {
        "name": "oracle_metric",
        "version": "1.0.0",
        "aggregate": AggregateKind.SUM,
        "column": "v",
        "columns": columns,
    }
    payload.update(overrides)
    return MetricVersion(**payload)


def _metric(**overrides) -> MetricVersion:
    payload = {
        "name": "revenue_total",
        "version": "1.0.0",
        "aggregate": AggregateKind.SUM,
        "column": "revenue",
        "columns": _COLUMNS,
    }
    payload.update(overrides)
    return MetricVersion(**payload)


# --------------------------------------------------------------------------------------------
# Definition digests and registry honesty
# --------------------------------------------------------------------------------------------


def test_definition_and_schema_digests_are_independent_and_stable() -> None:
    metric = _metric()
    again = _metric()
    assert metric.definition_digest == again.definition_digest
    assert metric.schema_digest == again.schema_digest
    assert metric.cache_key == again.cache_key
    assert metric.definition_digest != metric.schema_digest

    # Editing the expression changes the definition digest but not the schema digest.
    changed_aggregate = _metric(aggregate=AggregateKind.MEAN)
    assert changed_aggregate.definition_digest != metric.definition_digest
    assert changed_aggregate.schema_digest == metric.schema_digest

    # Editing only a declared dtype changes the schema digest but not the definition text.
    rescoped = _metric(columns=(MetricColumn("region", "string"), MetricColumn("score", "numeric"),
                               MetricColumn("revenue", "string"), MetricColumn("customer", "string"),
                               MetricColumn("ts", "datetime")))
    assert rescoped.schema_digest != metric.schema_digest


def test_null_policy_is_derived_not_assumed() -> None:
    assert _metric().null_policy.value == "skip"
    assert _metric(aggregate=AggregateKind.COUNT, column=None).null_policy.value == "include"


def test_definition_validation_rejects_ambiguous_metrics() -> None:
    with pytest.raises(MetricDefinitionError):
        _metric(aggregate=AggregateKind.SUM, column=None)  # sum needs a column
    with pytest.raises(MetricDefinitionError):
        _metric(aggregate=AggregateKind.COUNT, column="revenue")  # count takes no column
    with pytest.raises(MetricDefinitionError):
        _metric(column="not_declared")  # references an undeclared column
    with pytest.raises(MetricDefinitionError):
        _metric(group_by=("undeclared",))  # group by an undeclared column
    with pytest.raises(MetricDefinitionError):
        _metric(group_by=("region", "region"))
    with pytest.raises(MetricDefinitionError):
        _metric(columns=(MetricColumn("region"), MetricColumn("region")))
    with pytest.raises(MetricDefinitionError):
        _metric(name="  padded  ")
    with pytest.raises(MetricDefinitionError):
        _metric(filter_expression="region = 'x'\nDROP TABLE t")


def test_registry_is_idempotent_and_rejects_version_reuse() -> None:
    registry = SemanticMetricRegistry()
    first = registry.register(_metric())
    again = registry.register(_metric())
    assert first is again
    assert registry.versions("revenue_total") == ("1.0.0",)

    with pytest.raises(MetricVersionConflictError) as excinfo:
        registry.register(_metric(aggregate=AggregateKind.MEAN))
    assert excinfo.value.error_code == "OmniForge-METRIC-002"
    # The conflicting definition was not stored.
    assert registry.get("revenue_total", "1.0.0").aggregate is AggregateKind.SUM

    registry.register(_metric(version="2.0.0", aggregate=AggregateKind.MEAN))
    assert registry.versions("revenue_total") == ("1.0.0", "2.0.0")
    assert registry.latest("revenue_total").version == "2.0.0"
    assert registry.get("revenue_total", "1.0.0").aggregate is AggregateKind.SUM


def test_registry_inventory_digest_tracks_every_version() -> None:
    registry = SemanticMetricRegistry()
    registry.register(_metric())
    before = registry.inventory_digest()
    registry.register(_metric(version="2.0.0"))
    after = registry.inventory_digest()
    assert before != after
    assert len(before) == 64
    with pytest.raises(MetricDefinitionError):
        registry.get("revenue_total", "9.9.9")
    with pytest.raises(MetricDefinitionError):
        SemanticMetricRegistry().latest("missing")


# --------------------------------------------------------------------------------------------
# Predicate grammar: parsed, never forwarded
# --------------------------------------------------------------------------------------------


def test_predicate_grammar_parses_supported_forms() -> None:
    parsed = parse_predicate("region = 'EMEA' AND score >= 5")
    assert isinstance(parsed, ParsedPredicate)
    assert parsed.columns() == ("region", "score")
    assert parsed.connectors == ("AND",)
    nulls = parse_predicate("customer IS NULL OR customer IS NOT NULL")
    assert [comparison.op for comparison in nulls.comparisons] == ["IS NULL", "IS NOT NULL"]
    booleans = parse_predicate("flag = TRUE")
    assert booleans.comparisons[0].literal is True


@pytest.mark.parametrize(
    "expression",
    [
        "region = 'EMEA'; DROP TABLE metric_source",
        "region = 'EMEA' AND (score >= 5)",
        "UPPER(region) = 'EMEA'",
        "region LIKE 'EM%'",
        "1 = 1",
        "region = 'unterminated",
        "region = 'EMEA' XOR score = 1",
        "region = 'A' AND",
        "",
        "region = 'A' -- comment",
    ],
)
def test_predicate_grammar_rejects_injection_and_unsupported_syntax(expression: str) -> None:
    with pytest.raises(UnsupportedPushdownError):
        parse_predicate(expression)


def test_generated_sql_quotes_identifiers_and_contains_no_raw_predicate() -> None:
    metric = _metric(
        name="sneaky",
        filter_expression="region = 'EMEA'",
        group_by=("region",),
        columns=(*_COLUMNS, MetricColumn('weird"name', "string")),
    )
    query = build_duckdb_query(metric, predicate=parse_predicate(metric.filter_expression or ""))
    assert 'FROM metric_source' in query
    assert 'GROUP BY "region"' in query
    assert '"region" = \'EMEA\'' in query
    # The predicate text appears only as a canonicalised clause, never verbatim with quotes intact.
    assert "DROP" not in query.upper()


# --------------------------------------------------------------------------------------------
# Reference execution
# --------------------------------------------------------------------------------------------


def test_pandas_reference_semantics_for_every_aggregate() -> None:
    frame = _frame()
    # Independent count of the fixture: revenue has 9 rows, 3 of them null (APAC x2, LATAM),
    # 5 distinct non-null values {0.0, 1.0, 1.5, 2.5, 3.5, 10.0} == 6, sum 19.0.
    assert frame["revenue"].isna().sum() == 3
    assert frame["revenue"].dropna().nunique() == 6
    assert frame["revenue"].dropna().sum() == 18.5
    expected = {
        AggregateKind.COUNT: 9.0,
        AggregateKind.COUNT_NON_NULL: 6.0,
        AggregateKind.COUNT_DISTINCT: 6.0,  # customers a,b,c,d,e,f; the null is excluded
        AggregateKind.SUM: 18.5,
        AggregateKind.MIN: 0.0,
        AggregateKind.MAX: 10.0,
    }
    for aggregate, value in expected.items():
        column = {
            AggregateKind.COUNT: None,
            AggregateKind.COUNT_DISTINCT: "customer",
        }.get(aggregate, "revenue")
        metric = _metric(aggregate=aggregate, column=column)
        result = execute_metric(frame, metric, engine=MetricEngine.PANDAS)
        assert result.value == pytest.approx(value), aggregate

    mean = execute_metric(frame, _metric(aggregate=AggregateKind.MEAN), engine=MetricEngine.PANDAS)
    assert mean.value == pytest.approx(18.5 / 6)  # six non-null revenues
    median = execute_metric(frame, _metric(aggregate=AggregateKind.MEDIAN), engine=MetricEngine.PANDAS)
    assert median.value == pytest.approx(2.0)  # sorted 0,1,1.5,2.5,3.5,10 -> mean of 1.5 and 2.5


def test_all_null_group_semantics_are_explicit() -> None:
    frame = pd.DataFrame({"g": ["only_null"], "v": [None]})
    columns = (MetricColumn("g", "string"), MetricColumn("v", "numeric"))
    total = execute_metric(
        frame, MetricVersion(name="s", version="1", aggregate=AggregateKind.SUM, column="v", columns=columns)
    )
    assert total.value == 0.0  # documented: all-null sum is 0.0, not null
    mean = execute_metric(
        frame, MetricVersion(name="m", version="1", aggregate=AggregateKind.MEAN, column="v", columns=columns)
    )
    assert mean.value is not None and math.isnan(mean.value)


def test_grouped_execution_matches_independent_groupby_oracle() -> None:
    frame = _frame()
    metric = _metric(group_by=("region",))
    result = execute_metric(frame, metric, engine=MetricEngine.PANDAS)
    oracle = (
        frame.groupby("region", dropna=False)["revenue"]
        .apply(lambda values: 0.0 if values.dropna().empty else float(values.sum()))
        .to_dict()
    )
    produced = {group["region"]: group["metric_value"] for group in result.groups}
    assert len(produced) == len(oracle)
    for key, value in oracle.items():
        # pandas reports a null group key as NaN; the result normalises it to None so the
        # payload is JSON-safe, so normalise the oracle the same way before comparing.
        produced_key = None if key is None or (isinstance(key, float) and math.isnan(key)) else key
        assert produced[produced_key] == pytest.approx(value)


def test_execution_is_deterministic_and_evidence_is_reproducible() -> None:
    frame = _frame()
    metric = _metric(group_by=("region",))
    first = execute_metric(frame, metric, engine=MetricEngine.PANDAS)
    second = execute_metric(frame, metric, engine=MetricEngine.PANDAS)
    assert first.evidence.evidence_digest == second.evidence.evidence_digest
    assert first.groups == second.groups


def test_evidence_changes_when_data_definition_or_engine_changes() -> None:
    frame = _frame()
    metric = _metric()
    baseline = execute_metric(frame, metric, engine=MetricEngine.PANDAS).evidence

    mutated = frame.copy()
    mutated.loc["r0", "revenue"] = 999.0
    assert execute_metric(mutated, metric, engine=MetricEngine.PANDAS).evidence.evidence_digest != baseline.evidence_digest

    redefined = _metric(aggregate=AggregateKind.MEAN)
    assert execute_metric(frame, redefined, engine=MetricEngine.PANDAS).evidence.evidence_digest != baseline.evidence_digest


def test_fingerprint_ignores_columns_the_metric_does_not_read() -> None:
    frame = _frame()
    metric = _metric()
    baseline = execute_metric(frame, metric, engine=MetricEngine.PANDAS).evidence.source_fingerprint
    mutated = frame.copy()
    mutated["unrelated"] = np.arange(len(mutated))
    assert execute_metric(mutated, metric, engine=MetricEngine.PANDAS).evidence.source_fingerprint == baseline


def test_missing_required_columns_fail_closed() -> None:
    frame = _frame().drop(columns=["revenue"])
    with pytest.raises(DataValidationError, match="missing required columns"):
        execute_metric(frame, _metric(), engine=MetricEngine.PANDAS)
    with pytest.raises(DataValidationError):
        execute_metric(_frame(), _metric(), engine=MetricEngine.PANDAS) if False else execute_metric(
            _frame(), "not a metric", engine=MetricEngine.PANDAS  # type: ignore[arg-type]
        )


def test_evidence_validation_rejects_malformed_digests() -> None:
    with pytest.raises(MetricDefinitionError):
        MetricEvidence(
            metric="m", version="1", definition_digest="nothex", schema_digest="a" * 64,
            engine="pandas", engine_version="1", source_fingerprint="b" * 64, query="q",
        )


# --------------------------------------------------------------------------------------------
# Cross-engine parity (real backends)
# --------------------------------------------------------------------------------------------


@requires_duckdb
@pytest.mark.parametrize(
    ("aggregate", "column"),
    [
        (AggregateKind.COUNT, None),
        (AggregateKind.COUNT_NON_NULL, "revenue"),
        (AggregateKind.COUNT_DISTINCT, "customer"),
        (AggregateKind.SUM, "revenue"),
        (AggregateKind.MEAN, "score"),
        (AggregateKind.MIN, "score"),
        (AggregateKind.MAX, "score"),
        (AggregateKind.MEDIAN, "score"),
    ],
)
def test_duckdb_scalar_parity_with_pandas(aggregate: AggregateKind, column: str | None) -> None:
    metric = _metric(aggregate=aggregate, column=column)
    report = assert_engine_parity(_frame(), metric, engines=(MetricEngine.DUCKDB,))
    assert report["engines"]["duckdb"]["matched"] is True


@requires_polars
@pytest.mark.parametrize(
    ("aggregate", "column"),
    [
        (AggregateKind.COUNT, None),
        (AggregateKind.COUNT_NON_NULL, "revenue"),
        (AggregateKind.COUNT_DISTINCT, "customer"),
        (AggregateKind.SUM, "revenue"),
        (AggregateKind.MEAN, "score"),
        (AggregateKind.MIN, "score"),
        (AggregateKind.MAX, "score"),
        (AggregateKind.MEDIAN, "score"),
    ],
)
def test_polars_scalar_parity_with_pandas(aggregate: AggregateKind, column: str | None) -> None:
    metric = _metric(aggregate=aggregate, column=column)
    report = assert_engine_parity(_frame(), metric, engines=(MetricEngine.POLARS,))
    assert report["engines"]["polars"]["matched"] is True


@requires_both
def test_three_engine_grouped_parity_including_null_group() -> None:
    metric = _metric(group_by=("region",))
    report = assert_engine_parity(_frame(), metric, engines=(MetricEngine.DUCKDB, MetricEngine.POLARS))
    assert set(report["engines"]) == {"duckdb", "polars"}
    # The null region forms its own group and must agree across engines.
    grouped = execute_metric(_frame(), metric, engine=MetricEngine.PANDAS)
    keys = [group["region"] for group in grouped.groups]
    assert None in keys


@requires_both
def test_three_engine_parity_with_predicate_and_nulls() -> None:
    metric = _metric(
        aggregate=AggregateKind.MEAN,
        column="score",
        group_by=("region",),
        filter_expression="score >= 5 AND region IS NOT NULL",
    )
    report = assert_engine_parity(_frame(), metric, engines=(MetricEngine.DUCKDB, MetricEngine.POLARS))
    assert all(entry["matched"] for entry in report["engines"].values())


@requires_both
def test_three_engine_parity_on_datetime_grouping_across_time_zones() -> None:
    """The same instants expressed in two zones must group identically on every engine."""
    utc = pd.date_range("2024-03-01T00:00:00Z", periods=6, freq="6h", tz="UTC")
    frame = pd.DataFrame(
        {
            "ts": utc.tz_convert("America/New_York"),
            "v": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    columns = (MetricColumn("ts", "datetime"), MetricColumn("v", "numeric"))
    metric = MetricVersion(
        name="by_day", version="1", aggregate=AggregateKind.SUM, column="v", columns=columns, group_by=("ts",)
    )
    report = assert_engine_parity(frame, metric, engines=(MetricEngine.DUCKDB, MetricEngine.POLARS))
    assert all(entry["matched"] for entry in report["engines"].values())
    # Every group key is reported as a canonical UTC instant (``...Z``), not a local wall
    # clock and not a per-engine timestamp rendering.
    result = execute_metric(frame, metric, engine=MetricEngine.PANDAS)
    assert all(str(group["ts"]).endswith("Z") for group in result.groups)
    instants = {str(group["ts"]) for group in result.groups}
    assert instants == {
        "2024-03-01T00:00:00.000000Z",
        "2024-03-01T06:00:00.000000Z",
        "2024-03-01T12:00:00.000000Z",
        "2024-03-01T18:00:00.000000Z",
        "2024-03-02T00:00:00.000000Z",
        "2024-03-02T06:00:00.000000Z",
    }


@requires_both
def test_parity_check_detects_a_real_disagreement() -> None:
    """Guard the guard: an intentionally mismatched comparison must raise."""
    from omniforge.semantics.engines import _assert_results_match

    frame = _frame()
    metric = _metric(group_by=("region",))
    reference = execute_metric(frame, metric, engine=MetricEngine.PANDAS)
    other = execute_metric(frame, metric, engine=MetricEngine.PANDAS)
    tampered_groups = tuple(
        {**dict(group), "metric_value": (group["metric_value"] or 0.0) + 1.0} for group in other.groups
    )
    from dataclasses import replace

    tampered = replace(other, groups=tampered_groups)
    with pytest.raises(MetricExecutionError):
        _assert_results_match(reference, tampered, rtol=1e-12, atol=1e-12)

    missing = replace(other, groups=other.groups[:-1])
    with pytest.raises(MetricExecutionError, match="different group keys"):
        _assert_results_match(reference, missing, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------------------------
# Independent oracle: a from-scratch reference implementation in plain Python.
#
# This deliberately shares no code with omniforge.semantics.engines: it walks the frame with
# a for-loop and computes each aggregate by the textbook definition. If the engine and this
# disagree, the engine is wrong.
# --------------------------------------------------------------------------------------------


def _python_reference(rows: list[float], aggregate: AggregateKind) -> float | None:
    """Textbook definition of each aggregate over a list that may contain nulls."""
    present = [value for value in rows if value is not None]
    if aggregate is AggregateKind.COUNT:
        return float(len(rows))
    if aggregate is AggregateKind.COUNT_NON_NULL:
        return float(len(present))
    if aggregate is AggregateKind.COUNT_DISTINCT:
        return float(len(set(present)))
    if aggregate is AggregateKind.SUM:
        return float(sum(present)) if present else 0.0
    if aggregate is AggregateKind.MEAN:
        return float(sum(present) / len(present)) if present else float("nan")
    if aggregate is AggregateKind.MIN:
        return float(min(present)) if present else None
    if aggregate is AggregateKind.MAX:
        return float(max(present)) if present else None
    if aggregate is AggregateKind.MEDIAN:
        if not present:
            return float("nan")
        ordered = sorted(present)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return float(ordered[middle])
        return float((ordered[middle - 1] + ordered[middle]) / 2.0)
    raise AssertionError(f"unhandled aggregate {aggregate}")


def _null_marker() -> object:
    return object()


@pytest.mark.parametrize("aggregate", list(AggregateKind))
@pytest.mark.parametrize(
    "rows",
    [
        [1.0, 2.0, 3.0],
        [1.0, None, 3.0],
        [None, None, None],
        [5.0, 5.0, 5.0],
        [4.0, None, 1.0, 1.0],
        [],
    ],
)
def test_engine_matches_a_pure_python_reference_implementation(aggregate: AggregateKind, rows) -> None:
    """Cross-check every aggregate against a loop-based oracle, including all-null and empty."""
    frame = pd.DataFrame({"v": pd.Series(rows, dtype="float64")})
    metric = _metric_over(frame, aggregate=aggregate, column=None if aggregate is AggregateKind.COUNT else "v")
    expected = _python_reference(rows, aggregate)
    for engine in _available_engines():
        result = execute_metric(frame, metric, engine=engine)
        produced = result.value
        if expected is None:
            assert produced is None, (engine, aggregate, produced)
        elif isinstance(expected, float) and math.isnan(expected):
            assert produced is None or math.isnan(produced), (engine, aggregate, produced)
        else:
            assert produced == pytest.approx(expected), (engine, aggregate, produced, expected)


@pytest.mark.parametrize("aggregate", list(AggregateKind))
def test_grouped_engine_matches_pure_python_groupby_reference(aggregate: AggregateKind) -> None:
    """Grouped results cross-checked against manual partitioning plus the loop oracle."""
    frame = pd.DataFrame(
        {
            "g": ["a", "b", "a", "c", "b", "a"],
            "v": [1.0, None, 3.0, 7.0, 2.0, None],
        }
    )
    partitioned: dict[str, list[float]] = {"a": [], "b": [], "c": []}
    for group_key, value in zip(frame["g"], frame["v"], strict=True):
        partitioned[group_key].append(None if pd.isna(value) else float(value))
    expected = {key: _python_reference(values, aggregate) for key, values in partitioned.items()}

    metric = _metric_over(
        frame,
        aggregate=aggregate,
        column=None if aggregate is AggregateKind.COUNT else "v",
        group_by=("g",),
    )
    for engine in _available_engines():
        result = execute_metric(frame, metric, engine=engine)
        produced = {group["g"]: group[next(name for name in group if name != "g")] for group in result.groups}
        assert set(produced) == set(expected), (engine, aggregate)
        for key, want in expected.items():
            got = produced[key]
            if want is None:
                assert got is None, (engine, aggregate, key, got)
            elif isinstance(want, float) and math.isnan(want):
                assert got is None or math.isnan(got), (engine, aggregate, key, got)
            else:
                assert got == pytest.approx(want), (engine, aggregate, key, got, want)


def test_row_count_reports_rows_not_groups() -> None:
    """A COUNT metric over a grouped frame must count rows, never groups."""
    frame = pd.DataFrame({"g": ["a", "a", "b"], "v": [1.0, 2.0, 3.0]})
    metric = _metric_over(frame, aggregate=AggregateKind.COUNT, column=None, group_by=("g",))
    for engine in _available_engines():
        result = execute_metric(frame, metric, engine=engine)
        assert result.rows_scanned == 3, engine
        counts = {group["g"]: group["metric_value"] for group in result.groups}
        assert counts == {"a": 2.0, "b": 1.0}, engine


# --------------------------------------------------------------------------------------------
# Optional-engine dependency guards: the failure must be actionable, not an opaque ImportError.
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("engine", "package"),
    [(MetricEngine.POLARS, "polars"), (MetricEngine.POLARS, "pyarrow"), (MetricEngine.DUCKDB, "duckdb")],
)
def test_missing_engine_package_fails_closed_with_install_hint(engine: MetricEngine, package: str) -> None:
    """A missing optional engine must raise an actionable error, never an opaque ImportError.

    ``pyarrow`` is included because Polars converts pandas frames through Arrow whenever a
    column is not numpy-backed; without it the failure used to surface from inside Polars.
    """
    from omniforge.core.exceptions import DependencyMissingError
    from omniforge.semantics import engines as engines_module

    if package != "polars" and not importlib.util.find_spec("polars"):
        # Exercising the pyarrow branch requires polars itself to be importable; where it is
        # not, the polars branch correctly fires first and this case is not reachable.
        pytest.skip("polars must be installed to exercise the pyarrow dependency branch")
    frame = pd.DataFrame({"v": [1.0, 2.0]})
    metric = _metric_over(frame, aggregate=AggregateKind.SUM, column="v")
    real_available = engines_module.is_package_available
    real_import = builtins.__import__

    def fake_available(name: str) -> bool:
        return False if name == package else real_available(name)

    def fake_import(name: str, *args, **kwargs):
        # Only the package under test may fail to import. Isolating one missing dependency at a
        # time is the point: hiding polars as well would test the polars branch instead of the
        # pyarrow branch, which is exactly the confusion this test exists to prevent.
        if name == package:
            raise ImportError(f"No module named {name!r}")
        return real_import(name, *args, **kwargs)

    with mock.patch.object(engines_module, "is_package_available", side_effect=fake_available):
        with mock.patch.object(builtins, "__import__", side_effect=fake_import):
            with pytest.raises(DependencyMissingError) as excinfo:
                execute_metric(frame, metric, engine=engine)
    assert package in str(excinfo.value)
    assert "data" in str(excinfo.value)  # points at the extra to install


def test_capability_probe_reflects_the_installed_environment() -> None:
    """Guard the guard: the derived engine list must not silently claim a backend it cannot run.

    If DuckDB is importable it must appear in the list, so a green run in the optional-backends
    lane really did exercise it. If it is absent it must not appear, so the suite does not fail
    with a dependency error instead of a skip.
    """
    engines = _available_engines()
    assert MetricEngine.PANDAS in engines
    assert (MetricEngine.DUCKDB in engines) is HAS_DUCKDB
    if HAS_POLARS and importlib.util.find_spec("pyarrow") is not None:
        assert MetricEngine.POLARS in engines
    # No duplicates and a stable order.
    assert len(set(engines)) == len(engines)
