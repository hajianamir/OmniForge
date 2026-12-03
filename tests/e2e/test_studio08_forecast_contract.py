"""Studio 08 chronology, execution and independent forecast interval checks."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.core.exceptions import ForecastingError
from omniforge.data.temporal import resolve_temporal_axis
from omniforge.evaluation.metrics import MetricsEvaluator
from omniforge.forecasting.engine import ForecastingEngine, _forecast_metrics
from omniforge.models.baselines import BaselineBenchmarkSuite
from omniforge.models.time_series.deep_forecast import DeepForecaster
from omniforge.models.time_series.ml_forecast import MLForecaster


def test_studio08_requires_an_explicit_unlock_before_using_reserved_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    request = {
        "target_col": "outcome", "order": "time_column", "time_col": "clock",
        "horizon": 3, "epochs": 5, "interval_evaluation_origins": 2,
    }
    monkeypatch.setattr("omniforge.models.time_series.deep_forecast.is_package_available", lambda _: False)
    monkeypatch.setattr("omniforge.models.deep.mlp.is_package_available", lambda _: False)
    frame = pd.DataFrame({"clock": np.arange(64), "outcome": 10 + np.arange(64) * 0.6})
    perturbed = frame.copy()
    perturbed.loc[52:57, "outcome"] += np.arange(1, 7) * 200

    def reject_fit(*args: object, **kwargs: object) -> None:
        pytest.fail("Forecasting must not fit any model while Split Lock is active.")

    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        for fixture in (frame, perturbed):
            headers = {"X-Session-ID": uuid4().hex}
            upload = client.post("/api/workbench/s01/upload", headers=headers, files={
                "file": ("forecast.csv", fixture.to_csv(index=False), "text/csv"),
            })
            assert upload.status_code == 200, upload.text
            locked = client.post("/api/workbench/split-lock", headers=headers, json={
                "strategy": "time_series", "time_col": "clock", "target_col": "outcome", "test_size": 0.1875,
            })
            assert locked.status_code == 200, locked.text
            assert locked.json()["split_lock"]["test_indices"] == list(range(52, 64))
            with monkeypatch.context() as patch:
                patch.setattr(ForecastingEngine, "forecast", reject_fit)
                response = client.post("/api/workbench/s08/forecast", headers=headers, json=request)
            assert response.status_code == 409, response.text
            assert "Unlock the Workbench split" in response.text
            assert "s08_forecast" not in client.get("/api/workbench/results", headers=headers).json()["results"]

        unlocked = client.delete("/api/workbench/split-lock", headers=headers)
        assert unlocked.status_code == 200, unlocked.text
        forecast = client.post("/api/workbench/s08/forecast", headers=headers, json=request)
        assert forecast.status_code == 200, forecast.text
        assert forecast.json()["time_axis"]["rows_used"] == 64
        assert forecast.json()["comparison"]["evaluation_start_position"] == 58

        previous = client.get("/api/workbench/results", headers=headers).json()["results"]["s08_forecast"]
        fit_forecast = ForecastingEngine.forecast

        def forecast_then_lock(engine: ForecastingEngine, *args: object, **kwargs: object) -> object:
            result = fit_forecast(engine, *args, **kwargs)
            locked = client.post("/api/workbench/split-lock", headers=headers, json={
                "strategy": "time_series", "time_col": "clock", "target_col": "outcome", "test_size": 0.1875,
            })
            assert locked.status_code == 200, locked.text
            return result

        with monkeypatch.context() as patch:
            patch.setattr(ForecastingEngine, "forecast", forecast_then_lock)
            conflicted = client.post("/api/workbench/s08/forecast", headers=headers, json={**request, "horizon": 4})
        assert conflicted.status_code == 409, conflicted.text
        assert "split changed during forecasting" in conflicted.text
        assert client.get("/api/workbench/results", headers=headers).json()["results"]["s08_forecast"] == previous


def test_studio08_rejects_placeholder_clock_and_unsupported_architecture() -> None:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        frame = pd.DataFrame({"clock": np.arange(24), "outcome": np.arange(24, dtype=float)})
        upload = client.post(
            "/api/workbench/s01/upload",
            files={"file": ("history.csv", frame.to_csv(index=False), "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        payload = {"target_col": "outcome", "horizon": 3, "epochs": 5}
        for extra in ({}, {"deep_arch": "nonsense", "order": "row_order"}):
            response = client.post("/api/workbench/s08/forecast", json={**payload, **extra})
            assert response.status_code == 422, response.text
        typo = client.post("/api/workbench/s08/forecast", json={**payload, "time_col": "typo"})
        assert typo.status_code == 400, typo.text
        assert "time column" in typo.json()["message"]
        rest = client.post("/api/v1/forecast/run", json={
            "records": frame.to_dict(orient="records"), "target_column": "outcome", "time_column": "typo", "horizon": 3,
        })
        assert rest.status_code == 400, rest.text


def test_studio08_normalizes_calendar_clock_and_scores_common_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("omniforge.models.time_series.deep_forecast.is_package_available", lambda _: False)
    monkeypatch.setattr("omniforge.models.deep.mlp.is_package_available", lambda _: False)
    dates = pd.date_range("2024-12-10", periods=58)
    outcome = 20 + np.sin(np.arange(len(dates)) / 3) + np.arange(len(dates)) / 3
    outcome[-2] = np.nan
    frame = pd.DataFrame({"clock": dates.strftime("%m/%d/%Y"), "outcome": outcome})
    shuffled = frame.sample(frac=1, random_state=72)
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        upload = client.post(
            "/api/workbench/s01/upload",
            files={"file": ("history.csv", shuffled.to_csv(index=False), "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        res = client.post("/api/workbench/s08/forecast", json={
            "target_col": "outcome", "order": "time_column", "time_col": "clock",
            "deep_arch": "tft", "horizon": 3, "epochs": 5, "interval_evaluation_origins": 2,
        })
        assert res.status_code == 200, res.text
        result = res.json()
        assert pd.Timestamp(result["time_axis"]["last"]).date() == dates[-1].date()
        assert result["time_axis"]["observed_outcomes"] == 57
        assert pd.Timestamp(result["deep_forecast"][0]["clock"]).date() == (dates[-1] + pd.Timedelta(days=1)).date()
        assert result["deep_execution"]["requested_architecture"] == "tft"
        assert result["deep_execution"]["executed_architecture"] == "nbeats_mlp"
        assert result["deep_execution"]["fallback_reason"] == "torch_unavailable"
        assert result["deep_arch"] == "nbeats_mlp"
        assert result["deep_intervals"]["quantile_levels"] is None
        comparison = result["comparison"]
        assert comparison["status"] == "evaluated"
        assert comparison["selection_end_position"] == comparison["evaluation_start_position"] == 52
        assert comparison["scored_origins"] == 2
        assert comparison["paired_observed_outcomes"] == comparison["paired_interval_outcomes"] == 5
        assert [row["paired_observed_outcomes"] for row in comparison["by_lead"]] == [2, 1, 2]
        assert all(row["deep"]["mean_width"] >= 0 for row in comparison["by_lead"])
        compiled = client.post("/api/workbench/s12/compile", json={"selected_sections": ["decision_intelligence"]})
        assert compiled.status_code == 200, compiled.text
        assert "Forecast Comparison by Lead" in compiled.json()["table_names"]
        assert "nbeats_mlp" in compiled.text and "torch unavailable" in compiled.text


def test_calendar_resolution_uses_a_consistent_day_month_convention() -> None:
    days = pd.date_range("2024-01-15", periods=25)
    frame = pd.DataFrame({"clock": days.strftime("%d/%m/%Y")}).sample(frac=1, random_state=2)
    axis = resolve_temporal_axis(frame, "clock")
    assert axis.regular_edges.all()
    assert pd.Timestamp(axis.display[0]).date() == days[0].date()
    assert pd.Timestamp(axis.future(1)[0]).date() == (days[-1] + pd.Timedelta(days=1)).date()


@pytest.mark.parametrize(("defect", "message"), [
    ("duplicate", "duplicate"),
    ("invalid", "unrecognized"),
    ("irregular", "irregular"),
])
def test_calendar_clock_is_validated_before_truncating_history(defect: str, message: str) -> None:
    clock = pd.date_range("2024-01-01", periods=30).strftime("%Y-%m-%d").tolist()
    if defect == "duplicate":
        clock[0] = clock[1]
    elif defect == "invalid":
        clock[0] = "bad address"
    else:
        clock[0] = "2023-12-29"
    with pytest.raises(ForecastingError, match=message):
        ForecastingEngine(include_deep=False, include_foundation=False).forecast(
            pd.DataFrame({"clock": clock, "outcome": np.arange(30)}), target_col="outcome", time_col="clock",
            horizon=3, max_history=20,
        )


def test_deep_forecaster_lead_ranks_count_observed_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("omniforge.models.deep.mlp.is_package_available", lambda _: False)
    data = np.sin(np.arange(100) / 3) + np.arange(100) / 10
    data[83::2] = np.nan
    deep = DeepForecaster("nbeats_mlp", context_length=6, horizon_train=2, epochs=2, confidence_level=0.8).fit(data)
    interval = deep.predict(3).attrs["native_interval"]
    first, second, third = interval["by_lead"]
    assert first["calibration_outcomes"] == 9 and first["calibration_status"] == "applied"
    assert second["calibration_outcomes"] == third["calibration_outcomes"] == 0
    assert second["method"] == third["method"] == "analytical_increment_scale_sqrt_lead"
    assert interval["coverage_guaranteed"] is False
    assert interval["model_refit_after_calibration"] is True
    with pytest.raises(ForecastingError, match="Unsupported deep forecast"):
        DeepForecaster("nonsense")


def test_tft_discloses_actual_quantiles_and_unachievable_ranks() -> None:
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    data = np.arange(53, dtype=float) + np.sin(np.arange(53, dtype=float))
    deep = DeepForecaster("tft", context_length=8, horizon_train=3, epochs=2, confidence_level=0.9).fit(data)
    result = deep.predict(5)
    assert result.attrs["execution"]["executed_architecture"] == "tft"
    assert result.attrs["execution"]["backend"] == "pytorch"
    interval = result.attrs["native_interval"]
    assert interval["quantile_levels"] == pytest.approx([0.05, 0.5, 0.95])
    assert interval["by_lead"][0]["calibration_status"] == "rank_unavailable"
    assert interval["by_lead"][3]["method"] == "recursive_native_quantile_head"
    assert np.all(result["yhat_lower"] <= result["yhat"])
    assert np.all(result["yhat"] <= result["yhat_upper"])


def test_forecasting_smape_is_unit_invariant_across_sdk_and_tournament() -> None:
    for unit in (1e-11, 1.0, 1e11):
        actual, predicted = np.array([unit]), np.array([2 * unit])
        assert _forecast_metrics(actual, predicted)["smape"] == pytest.approx(200 / 3)
        assert MetricsEvaluator.forecasting_metrics(actual, predicted)["smape"] == pytest.approx(200 / 3, abs=5e-5)
        baseline = BaselineBenchmarkSuite.run_forecasting(np.repeat(2 * unit, 30), actual)
        assert baseline["Baseline_naive"]["smape"] == pytest.approx(200 / 3)
    assert _forecast_metrics(np.array([0.0]), np.array([0.0]))["smape"] == 0.0


def test_ml_forecaster_trims_missing_prefix_and_preserves_exogenous_alignment() -> None:
    history = np.arange(40, dtype=float) + np.sin(np.arange(40))
    exog = pd.DataFrame({"external": np.cos(np.arange(len(history)))})
    longer_exog = pd.concat([pd.DataFrame({"external": [np.nan] * 6}), exog], ignore_index=True)
    plain = MLForecaster("ridge", lags=[1, 2]).fit(history, exog)
    prefixed = MLForecaster("ridge", lags=[1, 2]).fit(np.r_[np.full(6, np.nan), history], longer_exog)
    np.testing.assert_array_equal(prefixed._history, history)
    future_exog = pd.DataFrame({"external": [0.0, 0.5]})
    np.testing.assert_allclose(plain.predict(2, future_exog)["yhat"], prefixed.predict(2, future_exog)["yhat"])
