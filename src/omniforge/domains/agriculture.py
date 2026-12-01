"""Agriculture & Precision AgTech Domain Plugin: Crop Yield, NDVI Vegetation, Irrigation Optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from omniforge.domains.plugin_sdk import BaseDomainPlugin, DomainMetadata


class AgricultureDomainPlugin(BaseDomainPlugin):
    """Precision Agriculture & Agronomy Analytics plugin (GAP / FAO-Sustainability)."""

    metadata = DomainMetadata(
        name="agriculture",
        display_name="Agriculture & Precision AgTech",
        description="Crop yield forecasting, NDVI satellite vigor monitoring, soil moisture modeling, and irrigation scheduling.",
        compliance_frameworks=["GLOBALG.A.P.", "ISO-14001"],
        kpis=["mean_yield_tons_per_ha", "water_use_efficiency", "mean_ndvi"],
        kpi_definitions={
            "mean_ndvi": "Arithmetic mean of (nir_band − red_band) / (nir_band + red_band) across observations with positive total reflectance.",
            "water_use_efficiency": "Sum of yield_tons_ha × 1000 divided by total rainfall_mm + irrigation_mm across complete observations, in kg per hectare per mm.",
        },
        recommended_models=["random_forest", "gradient_boosting", "forecasting_engine"],
        default_target="yield_tons_ha",
        config_file="configs/domains/agriculture.yaml",
    )

    def engineer_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if {"nir_band", "red_band"}.issubset(out.columns):
            total_reflectance = out["nir_band"] + out["red_band"]
            out["ndvi"] = (out["nir_band"] - out["red_band"]) / total_reflectance.where(total_reflectance.gt(0))
        if {"rainfall_mm", "irrigation_mm"}.issubset(out.columns):
            out["total_water_mm"] = out["rainfall_mm"] + out["irrigation_mm"]
        return out

    def compute_domain_kpis(self, df: pd.DataFrame, *, predictions: np.ndarray | None = None) -> dict[str, float]:
        kpis: dict[str, float] = {}
        if {"nir_band", "red_band"}.issubset(df):
            ndvi = self.engineer_domain_features(df[["nir_band", "red_band"]])["ndvi"].dropna()
            if len(ndvi):
                kpis["mean_ndvi"] = float(ndvi.mean())
        if "yield_tons_ha" in df.columns:
            kpis["mean_yield_tons_per_ha"] = round(float(df["yield_tons_ha"].mean()), 3)
        if {"yield_tons_ha", "rainfall_mm", "irrigation_mm"}.issubset(df.columns):
            plots = df[["yield_tons_ha", "rainfall_mm", "irrigation_mm"]].replace([np.inf, -np.inf], np.nan).dropna()
            water = float((plots["rainfall_mm"] + plots["irrigation_mm"]).sum())
            if water > 0 and plots[["rainfall_mm", "irrigation_mm"]].ge(0).all().all():
                kpis["water_use_efficiency"] = round(float(plots["yield_tons_ha"].sum()) * 1000 / water, 4)
        return kpis

    def generate_sample_dataset(self, n_samples: int = 200, random_state: int = 42) -> pd.DataFrame:
        rng = np.random.default_rng(random_state)
        rain = rng.uniform(180, 650, n_samples)
        irrig = rng.uniform(50, 300, n_samples)
        nir = rng.uniform(0.45, 0.85, n_samples)
        red = rng.uniform(0.08, 0.25, n_samples)
        nitrogen = rng.uniform(60, 220, n_samples)
        ndvi = (nir - red) / (nir + red)
        yld = 2.0 + 6.5 * ndvi + 0.005 * (rain + irrig) + 0.012 * nitrogen + rng.normal(0, 0.5, n_samples)
        return pd.DataFrame(
            {
                "rainfall_mm": np.round(rain, 1),
                "irrigation_mm": np.round(irrig, 1),
                "nir_band": np.round(nir, 3),
                "red_band": np.round(red, 3),
                "nitrogen_kg_ha": np.round(nitrogen, 1),
                "yield_tons_ha": np.round(np.maximum(yld, 0.5), 2),
            }
        )


plugin = AgricultureDomainPlugin()
