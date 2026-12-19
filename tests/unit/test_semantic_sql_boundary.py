from __future__ import annotations

import pandas as pd
import pytest

from omniforge.semantics.engines import MetricEngine, execute_metric
from omniforge.semantics.metrics import AggregateKind, MetricColumn, MetricVersion


@pytest.mark.parametrize("column", ['amount"quoted', 'x")+(SELECT 99),1) AS DOUBLE) AS "metric_value" FROM metric_source--'])
def test_aggregate_names_are_literal_identifiers(column):
    frame = pd.DataFrame({column: [2.0, 3.0], "x": [7.0, 8.0]})
    metric = MetricVersion("sum", "1", AggregateKind.SUM, column=column,
                           columns=(MetricColumn(column), MetricColumn("x")))
    result = execute_metric(frame, metric, engine=MetricEngine.DUCKDB)
    assert result.value == 5.0
    assert result.rows_scanned == 2


def test_quoted_group_name_preserves_groups():
    column = 'region"label'
    frame = pd.DataFrame({column: ["a", "a", "b"], "amount": [1, 2, 4]})
    metric = MetricVersion("sum", "1", AggregateKind.SUM, column="amount",
                           columns=(MetricColumn(column), MetricColumn("amount")), group_by=(column,))
    result = execute_metric(frame, metric, engine=MetricEngine.DUCKDB)
    assert list(result.groups) == [{column: "a", "metric_value": 3.0}, {column: "b", "metric_value": 4.0}]


def test_both_duckdb_connections_disable_external_access(monkeypatch):
    import duckdb

    connect = duckdb.connect
    settings = []
    def capture(*args, **kwargs):
        connection = connect(*args, **kwargs)
        settings.append(connection.sql(
            "select current_setting('enable_external_access'), "
            "current_setting('autoload_known_extensions'), current_setting('autoinstall_known_extensions')"
        ).fetchall()[0])
        return connection
    monkeypatch.setattr(duckdb, "connect", capture)
    frame = pd.DataFrame({"amount": [1, 3]})
    metric = MetricVersion("sum", "1", AggregateKind.SUM, column="amount",
                           columns=(MetricColumn("amount"),), filter_expression="amount > 1")
    assert execute_metric(frame, metric, engine=MetricEngine.DUCKDB).value == 3.0
    assert settings == [(False, False, False), (False, False, False)]
