"""Dimensional and cohort oracles for industrial domain metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omniforge.core.exceptions import DataValidationError
from omniforge.domains import default_domain_registry as registry
from omniforge.domains.finance import plugin as finance


def test_credit_loss_aligns_one_probability_to_every_exposure() -> None:
    loans = pd.DataFrame({"loan_amount": [100.0, 1000.0]}, index=["a", "b"])
    expected = {"expected_loss_total": 94.5, "expected_loss_ratio": pytest.approx(94.5 / 1100)}
    for pd_values in (np.array([0.1, 0.2]), np.array([[0.1], [0.2]]), pd.Series([0.2, 0.1], index=["b", "a"])):
        assert finance.compute_domain_kpis(loans, predictions=pd_values) == expected
    for invalid in ([0.1], [[0.1, 0.2]], [np.nan, 0.2], [0.2, 1.2], pd.Series([0.1, 0.2], index=["a", "c"])):
        with pytest.raises(DataValidationError):
            finance.compute_domain_kpis(loans, predictions=invalid)
    with pytest.raises(DataValidationError):
        finance.compute_domain_kpis(pd.DataFrame({"loan_amount": [-1.0, 2.0]}), predictions=np.ones(2))
    assert finance.compute_domain_kpis(loans * 0, predictions=np.ones(2)) == {"expected_loss_total": 0}


def test_sharpe_zero_volatility_and_return_units() -> None:
    flat = finance.compute_domain_kpis(pd.DataFrame({"daily_return": [0.01] * 25}))
    assert "sharpe_ratio" not in flat
    returns = np.array([1.0, 2.0, 3.0, 4.0])
    expected = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
    for scale in (1, 1e-14):
        assert finance.compute_domain_kpis(pd.DataFrame({"daily_return": returns * scale}))["sharpe_ratio"] == pytest.approx(expected, abs=0.00005)


@pytest.mark.parametrize(("cadence", "samples"), [("h", 24), ("30min", 48)])
def test_degree_days_integrate_interval_average_temperature(cadence: str, samples: int) -> None:
    plugin = registry.get("energy")
    frame = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=samples, freq=cadence), "temperature_c": 28.0})
    features = plugin.engineer_domain_features(frame)
    assert features["cooling_degree_days"].sum() == pytest.approx(10.0)
    assert features["heating_degree_days"].sum() == 0


def test_degree_days_require_known_interval_support() -> None:
    energy = registry.get("energy")
    frame = pd.DataFrame({"temperature_c": [20.0, 16.0, np.nan], "timestamp": ["2026-01-01", "2026-01-02", "2026-01-04"]})
    assert energy.engineer_domain_features(frame)["cooling_degree_days"].isna().all()
    assert energy.engineer_domain_features(frame.drop(columns="timestamp"))["heating_degree_days"].isna().all()
    features = energy.engineer_domain_features(frame.assign(interval_hours=[12, 24, 48]))
    np.testing.assert_allclose(features["cooling_degree_days"], [1, 0, np.nan])
    np.testing.assert_allclose(features["heating_degree_days"], [0, 2, np.nan])


def test_freight_ratio_and_climate_population() -> None:
    transport = registry.get("transportation")
    trips = pd.DataFrame({"freight_cost": [10.0, np.nan], "distance_km": [0.25, 10], "planned_hours": [0.05, 1]})
    assert transport.compute_domain_kpis(trips)["cost_per_km"] == 40
    row = transport.engineer_domain_features(trips).iloc[0]
    assert row["cost_per_km"] == 40
    assert row["planned_speed_kmh"] == 5
    assert "cost_per_km" not in transport.compute_domain_kpis(trips.assign(distance_km=0))
    climate = registry.get("climate")
    observations = climate.compute_domain_kpis(pd.DataFrame({"temp_anomaly_c": [2.0, np.nan, np.inf]}))
    assert observations == {"mean_temp_anomaly_c": 2.0, "extreme_event_rate": 1.0, "temperature_observed_rows": 1, "temperature_missing_rows": 2}
    assert "extreme_event_rate" not in climate.compute_domain_kpis(pd.DataFrame({"temp_anomaly_c": [np.nan]}))


def test_catalog_metrics_have_reachable_domain_inputs() -> None:
    # Optional inputs are explicit so the catalog cannot pass by dropping a
    # sample key or aliasing a different physical quantity with the same name.
    for plugin in registry.list_plugins():
        frame = plugin.generate_sample_dataset(n_samples=50)
        expectations: dict[str, float] = {}
        match plugin.metadata.name:
            case "energy":
                frame = frame.assign(grid_emissions_kg_co2e=3.0, electricity_delivered_kwh=12.0)
                expectations["grid_carbon_intensity_g_kwh"] = 250
            case "manufacturing":
                frame = frame.assign(good_units=9, total_units=12)
                expectations["yield_pct"] = 75
            case "retail":
                frame = frame.assign(sales_revenue=80, cost_of_goods_sold=60, order_count=[0, 1, 2, 1, 1] * 10)
                expectations.update(gross_margin_pct=25.0, repeat_purchase_rate=0.25)
            case "agriculture":
                frame = frame.assign(nir_band=0.75, red_band=0.25)
                expectations["mean_ndvi"] = 0.5
            case "telecom":
                frame = frame.assign(drop_call_rate=0.125)
                expectations["drop_call_rate"] = 0.125
        metrics = plugin.compute_domain_kpis(plugin.engineer_domain_features(frame), predictions=np.full(len(frame), 0.1))
        assert set(metrics) == set(plugin.metadata.kpis), plugin.metadata.name
        for key, expected in expectations.items():
            assert metrics[key] == pytest.approx(expected), key


def test_agricultural_water_efficiency_respects_measured_volume_and_coverage() -> None:
    plots = pd.DataFrame({"yield_tons_ha": [0.001, 4], "rainfall_mm": [0.2, np.nan], "irrigation_mm": [0.05, 0]})
    ag = registry.get("agriculture")
    assert ag.compute_domain_kpis(plots)["water_use_efficiency"] == pytest.approx(4)
    assert "water_use_efficiency" not in ag.compute_domain_kpis(plots.assign(rainfall_mm=0, irrigation_mm=0))
    assert "per hectare per mm" in ag.summary()["kpi_definitions"]["water_use_efficiency"]


@pytest.mark.parametrize(
    ("domain", "columns", "predictions", "expected"),
    [
        (
            "energy",
            {"grid_emissions_kg_co2e": [2.0, 40.0], "electricity_delivered_kwh": [10.0, 100.0]},
            None,
            {"grid_carbon_intensity_g_kwh": 42000 / 110},
        ),
        (
            "finance",
            {"loan_amount": [50.0, 150.0]},
            [0.2, 0.4],
            {"expected_loss_total": 31.5, "expected_loss_ratio": 31.5 / 200},
        ),
        (
            "healthcare",
            {"length_of_stay_days": [3, 4, 5]},
            [0.49, 0.50, 0.9],
            {"high_risk_cohort_pct": 66.67},
        ),
        (
            "manufacturing",
            {"good_units": [2, 60], "total_units": [10, 90]},
            None,
            {"yield_pct": 62.0},
        ),
        (
            "retail",
            {"sales_revenue": [20.0, 80.0], "cost_of_goods_sold": [15.0, 50.0]},
            None,
            {"gross_margin_pct": 35.0},
        ),
    ],
)
def test_conditional_catalog_metrics_with_independent_expected_values(
    domain: str,
    columns: dict[str, list[float]],
    predictions: list[float] | None,
    expected: dict[str, float],
) -> None:
    plugin = registry.get(domain)
    metrics = plugin.compute_domain_kpis(
        pd.DataFrame(columns), predictions=None if predictions is None else np.array(predictions),
    )
    for key, value in expected.items():
        assert metrics[key] == pytest.approx(value)


def test_kpi_availability_identifies_missing_inputs_and_undefined_values() -> None:
    plugin = registry.get("energy")
    missing = pd.DataFrame({"electricity_delivered_kwh": [5.0]})
    key = "grid_carbon_intensity_g_kwh"
    assert plugin.sample_kpi_availability(missing, {})[key] == {
        "status": "unavailable",
        "reason": "missing_inputs",
        "missing_inputs": ["grid_emissions_kg_co2e"],
    }
    no_delivery = pd.DataFrame({"electricity_delivered_kwh": [0.0], "grid_emissions_kg_co2e": [0.0]})
    assert plugin.sample_kpi_availability(no_delivery, plugin.compute_domain_kpis(no_delivery))[key] == {
        "status": "unavailable",
        "reason": "no_finite_value",
        "missing_inputs": [],
    }
