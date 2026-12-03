"""Energy, Utilities & Smart Grid Domain Plugin: Load Forecasting, Solar/Wind Generation, Carbon Intensity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from omniforge.data.validation import ValidationRule
from omniforge.domains.plugin_sdk import BaseDomainPlugin, DomainMetadata, SampleKPIInputs


class EnergyDomainPlugin(BaseDomainPlugin):
    """Enterprise Energy & Utilities Analytics plugin (NERC-CIP / ISO-50001)."""

    metadata = DomainMetadata(
        name="energy",
        display_name="Energy, Utilities & Smart Grid",
        description="Grid load forecasting, renewable generation modeling, battery dispatch optimization, and outage risk.",
        compliance_frameworks=["NERC-CIP", "ISO-50001"],
        kpis=["load_factor", "peak_demand_mw", "renewable_penetration_pct", "mean_net_load_mw", "grid_carbon_intensity_g_kwh"],
        kpi_definitions={
            "grid_carbon_intensity_g_kwh": "1000 × sum(grid_emissions_kg_co2e) / sum(electricity_delivered_kwh), in gCO₂e/kWh across complete records with positive total delivered energy.",
            "mean_net_load_mw": "Mean of load_mw − solar_mw − wind_mw across complete observations.",
        },
        sample_kpi_inputs={
            "grid_carbon_intensity_g_kwh": SampleKPIInputs(columns=["grid_emissions_kg_co2e", "electricity_delivered_kwh"]),
        },
        recommended_models=["forecasting_engine", "gradient_boosting", "linear_programming"],
        default_target="load_mw",
        config_file="configs/domains/energy.yaml",
    )

    def engineer_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Integrate an interval-average temperature over its coverage in days.

        Use declared interval_hours when supplied. For regular, ordered
        timestamped samples each row (including the last) represents one
        cadence. Irregular or undated observations need explicit durations.
        """
        out = df.copy()
        if "temperature_c" in out.columns:
            seconds_per_day = 86_400
            if "interval_hours" in out:
                hours = pd.to_numeric(out["interval_hours"], errors="coerce")
                days = hours.where(np.isfinite(hours) & hours.gt(0)) / 24
            else:
                days = pd.Series(np.nan, index=out.index)
                if "timestamp" in out and len(out) >= 2:
                    times = pd.to_datetime(out["timestamp"], errors="coerce", utc=True, format="mixed")
                    steps = times.diff().iloc[1:].dt.total_seconds()
                    if times.notna().all() and steps.iloc[0] > 0 and steps.eq(steps.iloc[0]).all():
                        days[:] = steps.iloc[0] / seconds_per_day
            degrees = pd.to_numeric(out["temperature_c"], errors="coerce").replace([np.inf, -np.inf], np.nan) - 18.0
            out["cooling_degree_days"] = degrees.clip(lower=0) * days
            out["heating_degree_days"] = (-degrees).clip(lower=0) * days
        return out

    def compute_domain_kpis(self, df: pd.DataFrame, *, predictions: np.ndarray | None = None) -> dict[str, float]:
        kpis: dict[str, float] = {}
        if "load_mw" in df.columns:
            peak = float(df["load_mw"].max())
            avg = float(df["load_mw"].mean())
            kpis["peak_demand_mw"] = round(peak, 3)
            if peak > 0:
                kpis["load_factor"] = round(avg / peak, 4)
        if {"solar_mw", "wind_mw", "load_mw"}.issubset(df.columns):
            net_load = df["load_mw"] - df["solar_mw"] - df["wind_mw"]
            kpis["mean_net_load_mw"] = float(net_load.mean())
            ren = float((df["solar_mw"] + df["wind_mw"]).sum())
            tot = float(df["load_mw"].sum())
            if tot > 0:
                kpis["renewable_penetration_pct"] = round(100.0 * ren / tot, 2)
        if {"grid_emissions_kg_co2e", "electricity_delivered_kwh"}.issubset(df):
            amounts = df[["grid_emissions_kg_co2e", "electricity_delivered_kwh"]].replace([np.inf, -np.inf], np.nan).dropna()
            delivered = float(amounts["electricity_delivered_kwh"].sum())
            if delivered > 0:
                kpis["grid_carbon_intensity_g_kwh"] = 1000.0 * float(amounts["grid_emissions_kg_co2e"].sum()) / delivered
        return kpis

    def get_validation_rules(self) -> list[ValidationRule]:
        return [ValidationRule(name="load_non_negative", rule_type="range", column="load_mw", params={"min": 0})]

    def generate_sample_dataset(self, n_samples: int = 200, random_state: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(random_state)
        hours = np.arange(n_samples)
        temp = 18.0 + 9.0 * np.sin(2 * np.pi * hours / 24.0) + rng.normal(0, 1.5, n_samples)
        solar = np.maximum(0.0, 45.0 * np.sin(np.pi * (hours % 24) / 24.0) + rng.normal(0, 3.0, n_samples))
        wind = np.maximum(0.0, rng.normal(25.0, 8.0, n_samples))
        load = 120.0 + 3.5 * np.abs(temp - 18.0) + 20.0 * np.sin(2 * np.pi * hours / 24.0) + rng.normal(0, 4.0, n_samples)
        load = np.round(np.maximum(load, 10.0), 2)
        solar = np.round(solar, 2)
        wind = np.round(wind, 2)
        # Each synthetic observation covers one hour. Residual load uses fossil generation.
        fossil_generation_kwh = np.maximum(load - solar - wind, 0.0) * 1000
        return pd.DataFrame(
            {
                "timestamp": pd.date_range("2025-01-01", periods=n_samples, freq="h"),
                "temperature_c": np.round(temp, 2),
                "solar_mw": solar,
                "wind_mw": wind,
                "load_mw": load,
                "electricity_delivered_kwh": load * 1000,
                "grid_emissions_kg_co2e": np.round(fossil_generation_kwh * 0.45, 2),
            }
        )


plugin = EnergyDomainPlugin()
