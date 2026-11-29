from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omniforge.core.exceptions import ForecastingError
from omniforge.core.tail_risk import empirical_tail_risk
from omniforge.domains.finance import FinanceDomainPlugin
from omniforge.evaluation.metrics import MetricsEvaluator
from omniforge.models.anomaly.detector import AnomalyDetector
from omniforge.models.time_series.ml_forecast import MLForecaster
from omniforge.simulation.engines import DiscreteEventSimulator


def test_forecast_preserves_named_exogenous_schema() -> None:
    t = np.arange(48)
    exog = pd.DataFrame({"signal": np.sin(t), "trend": t})
    model = MLForecaster("ridge", lags=[1, 2], seasonal_period=3).fit(t + 3 * np.sin(t), exog)
    future = pd.DataFrame({"signal": [0.4, -0.1], "trend": [48, 49]})
    pd.testing.assert_frame_equal(model.predict(2, future), model.predict(2, future[["trend", "signal"]]))
    for invalid in (future.head(1), future.rename(columns={"signal": "other"}), future.assign(signal=np.inf), None):
        with pytest.raises(ForecastingError):
            model.predict(2, invalid)
    with pytest.raises(ForecastingError, match="48 rows"):
        MLForecaster("ridge").fit(t, exog.iloc[:-1])


def test_missing_anomaly_prefix_and_short_history_are_append_invariant() -> None:
    first = [np.nan, np.nan, 10, 11, 12, 11, 10, 9, 14, 4, 20]
    extended = [*first, *([50] * 30)]
    detect = AnomalyDetector.detect_time_series_anomalies
    pd.testing.assert_frame_equal(detect(first, window=6), detect(extended, window=6).iloc[:len(first)])
    assert detect(first).value.iloc[:2].isna().all()
    pd.testing.assert_frame_equal(detect(first).iloc[:2], detect([np.nan, np.nan, 50, 51]).iloc[:2])
    assert not detect(first).scorable.iloc[:3].any()


def test_expected_shortfall_uses_exact_tail_mass_and_finance_loss_sign() -> None:
    returns = np.array([-0.3, -0.1, -0.1, *([0.01] * 37)])
    metrics = MetricsEvaluator.financial_metrics(returns)
    plugin = FinanceDomainPlugin().compute_domain_kpis(pd.DataFrame({"daily_return": returns}))
    assert metrics["cvar_95"] == plugin["expected_shortfall_95"] == 0.2
    assert metrics["var_95"] == plugin["value_at_risk_95"] == 0.1
    assert empirical_tail_risk(np.array([0, 1, 2, 3, 4]), 0.3) == pytest.approx((1, 1/3, 3, 11/3))


def test_queue_accounts_for_censored_arrivals_and_drains_same_cohort() -> None:
    options = {"arrival_rate": 5.0, "service_rate": 0.15, "n_servers": 1, "horizon_time": 5.0}
    simulator = DiscreteEventSimulator(random_seed=42)
    at_horizon = simulator.simulate_queue(**options)
    drained = simulator.simulate_queue(**options, end_policy="drain")
    assert at_horizon["total_arrivals"] == drained["total_arrivals"] == 23
    assert at_horizon["wait_time_observations"] == 2
    assert at_horizon["system_time_observations"] == 1
    assert at_horizon["waiting_at_horizon"] == 21
    assert at_horizon["in_service_at_horizon"] == 1
    assert at_horizon["avg_system_time"] == pytest.approx(4.372)
    assert at_horizon["system_times_right_censored"] == 22
    assert drained["system_time_observations"] == drained["wait_time_observations"] == 23
    assert drained["system_times_right_censored"] == drained["wait_times_right_censored"] == 0
    assert drained["throughput_per_time_unit"] == at_horizon["throughput_per_time_unit"]
    assert drained["avg_queue_length"] == at_horizon["avg_queue_length"]
    assert drained["study_end_time"] > drained["horizon_time"]
