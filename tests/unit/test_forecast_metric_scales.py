"""Forecast relative errors must retain their meaning when measurement units change."""

from __future__ import annotations

import numpy as np
import pytest

from omniforge.core.exceptions import EvaluationError
from omniforge.evaluation.metrics import MetricsEvaluator
from omniforge.forecasting.engine import _forecast_metrics


@pytest.mark.parametrize("unit", [1.0, 1e-14])
def test_scaled_errors_preserve_units(unit: float) -> None:
    actual = np.array([1., 1.]) * unit
    predicted = actual * 2
    history = np.arange(3) * unit
    assert MetricsEvaluator.regression_metrics(actual, predicted)["mape"] == pytest.approx(100)
    assert MetricsEvaluator.forecasting_metrics(actual, predicted, y_train=history)["mase"] == pytest.approx(1)
    assert _forecast_metrics(actual, predicted, y_train_ref=history)["mase"] == pytest.approx(1)
    assert np.isnan(MetricsEvaluator.forecasting_metrics(actual, predicted, y_train=np.ones(5))["mase"])


def test_forecast_interval_counts_only_evaluable_pairs() -> None:
    values = np.array([1., 10., 9.])
    lower = np.array([0., np.nan, 0.])
    upper = np.array([2., 12., 7.])
    score = MetricsEvaluator.forecasting_metrics(values, values, y_lower=lower, y_upper=upper, alpha=.25)
    assert score["interval_coverage_n"] == 2
    assert score["interval_coverage"] == .5
    assert score["winkler_score"] == pytest.approx((2 + 7 + 2 * 2 / .25) / 2)
    with pytest.raises(EvaluationError, match="alpha"):
        MetricsEvaluator.forecasting_metrics(values, values, y_lower=lower, y_upper=upper, alpha=-1)
    with pytest.raises(EvaluationError, match="period"):
        MetricsEvaluator.forecasting_metrics(values, values, y_train=values, seasonal_period=0)


@pytest.mark.parametrize("returns", [[-0.9999999, 0.2], [2e6, 0.02], [-1.0, 0.2]])
def test_financial_growth_matches_compounded_wealth(returns: list[float]) -> None:
    observed = MetricsEvaluator.financial_metrics(np.array(returns), periods_per_year=1)
    annual_growth = np.prod(1 + np.array(returns)) ** (1 / len(returns)) - 1
    assert observed["cagr"] == pytest.approx(annual_growth, abs=5e-7)
