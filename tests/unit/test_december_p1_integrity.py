from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omniforge.automl.pipeline_search import AutoMLPipelineSearch
from omniforge.causal.inference import CausalInferenceEngine
from omniforge.core.contracts import LeakageGuard
from omniforge.core.exceptions import CausalInferenceError, DataValidationError, EvaluationError
from omniforge.core.security import AuditLogger, DataFramePIIGuard, _sanitize_tenant_for_env
from omniforge.core.utils import sanitize_spreadsheet_value
from omniforge.data.splitting import LeakageSafeSplitter, SplitConfig
from omniforge.evaluation.backtesting import BacktestingEngine
from omniforge.evaluation.fairness_drift import (
    DriftMetric,
    FairnessDriftError,
    GroupObservation,
    WindowStatus,
    build_window,
)
from omniforge.evaluation.robustness import adaptive_conformal_intervals
from omniforge.evaluation.validation import CombinatorialPurgedKFold
from omniforge.pipelines.notebook import CellSession, UnsafeCellError, validate_cell_sql
from omniforge.privacy.differential_privacy import GaussianMechanism, PrivacyBudgetLedger, analytic_gaussian_delta
from omniforge.privacy.k_anonymity import k_anonymity


def test_guard_handles_mixed_categories_and_integer_cards(monkeypatch):
    monkeypatch.setenv("OMNIFORGE_PSEUDONYM_SALT", "example-only-for-test-" + "b" * 40)
    frame = pd.DataFrame(
        {
            "mixed": ["alice@example.org", 42],
            "category": pd.Categorical(["bob@example.org", None]),
            "card": [4111111111111111, 42],
            "invalid": ["999.999.999.999", "1234-5678-9012-3456"],
        }
    )
    guard = DataFramePIIGuard()
    assert set(guard.detect(frame)) == {"mixed", "category", "card"}
    result = guard.enforce(frame)
    for name in ("mixed", "category", "card"):
        assert result[name][0] != frame[name][0]
    assert result["mixed"][1] == 42 and pd.isna(result["category"][1])


def test_separate_exact_privacy_budgets():
    assert not PrivacyBudgetLedger(100, 0).can_afford(1, 1e-30)
    assert not PrivacyBudgetLedger(1, 1e-15).can_afford(1, 1e-12)
    budget = PrivacyBudgetLedger(1, 1e-10)
    for _ in range(10):
        budget.spend(mechanism="test", epsilon=0.1, delta=1e-11)
    assert budget.remaining_delta == budget.remaining_epsilon == 0
    assert not budget.can_afford(1e-30)


@pytest.mark.parametrize("eps", [1.0, 800.0])
def test_calibration_stays_on_feasible_side(eps):
    t = GaussianMechanism(epsilon=eps, delta=1e-5)._t()
    assert 0.999999e-5 < analytic_gaussian_delta(eps, t) <= 1e-5


@pytest.mark.parametrize("literal", ["'a /* b */ c'", "'http://example.org -- note'", "$$hello; world$$", "'a''b;--c'"])
def test_sql_preserves_literals_and_nested_comments(literal):
    pytest.importorskip("duckdb")
    with CellSession() as session:
        result = session.execute(f"SELECT /* outer /* inner */ end */ {literal}")
        assert result.rows[0][0] == literal.strip("$'").replace("''", "'")


@pytest.mark.parametrize(
    "name", ['"read_csv"', "query", "query_table", "duckdb_settings", "pragma_platform", "current_setting"]
)
def test_notebook_rejects_restricted_calls(name):
    with pytest.raises(UnsafeCellError):
        validate_cell_sql(f"select {name}()")


def test_sensitivity_and_binary_did():
    engine = CausalInferenceEngine()
    assert engine.compute_sensitivity_bounds(3, 1, 10)["robustness_value_q_alpha"] == pytest.approx(0.176610, abs=1e-6)
    frame = pd.DataFrame({"g": [0, 0, 1, 1, 2], "post": [0, 1, 0, 1, 0], "y": [0, 1, 1, 4, 99]})
    with pytest.raises(CausalInferenceError):
        engine.difference_in_differences(frame, group_col="g", post_col="post", outcome_col="y")


def test_matching_ties_are_order_independent():
    engine = CausalInferenceEngine()

    def estimate(order):
        y = np.array([1.0, 3.0, 6.0, 10.0, 14.0, 20.0])[order]
        t = np.array([0, 0, 0, 1, 1, 1])[order]
        return engine._dispatch_estimator("psm", np.zeros((6, 1)), t, y, None)

    a = estimate(np.arange(6))
    b = estimate(np.array([2, 1, 0, 5, 4, 3]))
    assert a[0] == pytest.approx((44 - 10) / 3)
    assert a[0] == pytest.approx(b[0])
    assert a[3] == pytest.approx(b[3])


def test_invalid_metrics_never_win():
    valid = {"rmse": 0.1}
    rows = [{}, valid, {"rmse": None}, {"rmse": np.nan}, {"rmse": -np.inf}]
    assert AutoMLPipelineSearch.pareto_frontier(rows, "rmse", higher_is_better=False) == [valid]


def test_display_coverage_matches_returned_bounds():
    y = np.full(10, 1000.0)
    result = adaptive_conformal_intervals(y, np.zeros(10))
    actual = np.mean((result["lower"] <= y) & (y <= result["upper"]))
    assert result["empirical_coverage"] == actual == 0.9


def test_post_ruin_padding_does_not_change_metrics():
    def score(n):
        return BacktestingEngine.backtest_trading_signals(np.r_[100.0, np.full(n, 300.0)], -np.ones(n + 1))

    short, long = score(2), score(200)
    assert short.pop("max_drawdown_duration_periods") == 2
    assert long.pop("max_drawdown_duration_periods") == 200
    assert short == long


def test_invalid_pbo_inputs():
    for matrix, parts in [(np.full((40, 2), np.nan), 4), (np.ones((40, 2)), 20)]:
        with pytest.raises(EvaluationError):
            CombinatorialPurgedKFold.compute_pbo(matrix, n_partitions=parts)


def test_impossible_and_unknown_fairness_counts():
    with pytest.raises(FairnessDriftError):
        GroupObservation("g", 10, 8, 0, 5)
    assert GroupObservation("g", 10, 8).successes_trials(DriftMetric.TRUE_POSITIVE_RATE) == (0, 0)
    assert build_window("w", [GroupObservation("g", 0, 0, unlabeled=100)]).status == WindowStatus.PARTIAL


def test_release_drops_index_and_distinguishes_bins():
    def release(values):
        return k_anonymity(
            pd.DataFrame({"age": values}, index=[101, 202, 303, 404]),
            quasi_identifiers=["age"],
            k=2,
            numeric_widths={"age": 1},
        )

    result = release([10000001, 10000001, 10000002, 10000002])
    assert result.equivalence_classes == 2 and result.table.index.tolist() == list(range(4))
    with pytest.raises(DataValidationError):
        release([np.inf] * 4)


def test_invalid_time_boundaries():
    for values in [[pd.NaT] * 4, [1, 2, 2, 3], [1, 2, None, 4]]:
        df = pd.DataFrame({"t": values})
        assert not LeakageGuard.validate_split(df.iloc[:2], df.iloc[2:], time_col="t").passed
    with pytest.raises(DataValidationError):
        LeakageSafeSplitter(SplitConfig(strategy="time_series", time_col="t")).split(
            pd.DataFrame({"t": [True, False] * 20})
        )


def test_audit_limit_tenant_encoding_and_export(tmp_path):
    log = AuditLogger(tmp_path / "audit.jsonl")
    log.log_event(action="test", resource_type="example", resource_id="1")
    assert len(log.read_events()) == 1 and log.read_events(0) == []
    assert len({_sanitize_tenant_for_env(t) for t in ("a-b", "a_b", "A-B")}) == 3
    for prefix in ("\n", "\v", "\f"):
        assert sanitize_spreadsheet_value(prefix + "=SUM(1)").startswith("'")


def test_cors_preflight_does_not_consume_quota(monkeypatch):
    from fastapi.testclient import TestClient

    from omniforge.api import main

    settings = main.get_settings().model_copy(deep=True)
    settings.api.rate_limit_per_minute = 1
    settings.api.max_request_body_bytes = 32
    origin = "http://localhost:8000"
    settings.api.cors_origins = [origin]
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    path = "/api/v1/copilot/chat"
    with TestClient(main.create_app()) as client:
        for _ in range(3):
            assert (
                client.options(path, headers={"Origin": origin, "Access-Control-Request-Method": "POST"}).status_code
                == 200
            )
        for code in (413, 429):
            response = client.post(path, headers={"Origin": origin}, content=b"x" * 100)
            assert response.status_code == code
            assert response.headers["access-control-allow-origin"] == origin


def test_singleton_mondrian_group_gets_no_marginal_guarantee():
    from unittest.mock import Mock

    from omniforge.core.types import TaskType
    from omniforge.evaluation.robustness import ConformalPredictor

    model = Mock(task_type=TaskType.REGRESSION)
    model.predict.side_effect = lambda x: np.zeros(len(x))
    predictor = ConformalPredictor(model)
    predictor.calibrate(np.ones((20, 1)), np.arange(20), groups=["small"] + ["large"] * 19)
    bounds = predictor.predict_intervals(np.ones((2, 1)), groups=["small", "large"])
    assert np.isinf(bounds["upper"][0]) and np.isfinite(bounds["upper"][1])
