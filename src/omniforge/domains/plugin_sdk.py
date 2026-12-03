"""Extensible Industry Domain Plugin SDK with entry-point discovery, feature engineering, KPIs, and compliance."""

from __future__ import annotations

import inspect
import math
import re
from abc import ABC, abstractmethod
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field

from omniforge.config.loader import load_packaged_domain_config
from omniforge.core.exceptions import DomainPluginError
from omniforge.core.logging import get_logger
from omniforge.data.validation import ValidationRule
from omniforge.domains.validation import DomainValidationEvidence, validate_domain_rules

logger = get_logger(__name__)


class SampleKPIInputs(BaseModel):
    """Prerequisites for a KPI that may be unavailable in a catalog sample."""

    columns: list[str] = Field(default_factory=list)
    predictions: str | None = None


class DomainMetadata(BaseModel):
    """Metadata describing an industry domain plugin."""

    name: str
    display_name: str
    description: str
    version: str = "1.0.0"
    compliance_frameworks: list[str] = Field(default_factory=list)
    kpis: list[str] = Field(default_factory=list)
    kpi_definitions: dict[str, str] = Field(default_factory=dict)
    sample_kpi_inputs: dict[str, SampleKPIInputs] = Field(default_factory=dict)
    recommended_models: list[str] = Field(default_factory=list)
    default_target: str = "target"
    config_file: str | None = None


class BaseDomainPlugin(ABC):
    """Abstract base class for all OmniForge industry plugins."""

    metadata: DomainMetadata

    def load_config(self, config_dir: str | Path = "configs/domains") -> dict[str, Any]:
        """Use a local domain override first, then the installed built-in default."""
        name = self.metadata.name
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
            raise DomainPluginError("Domain names must use letters, digits, underscores, or hyphens.")
        root = Path(config_dir).resolve()
        override = (root / f"{name}.yaml").resolve()
        if not override.is_relative_to(root):
            raise DomainPluginError("Domain overrides must be inside the configured directory.")
        if override.is_file():
            content = yaml.safe_load(override.read_text(encoding="utf-8"))
            if content is None:
                return {}
            if not isinstance(content, dict):
                raise DomainPluginError("The domain override must be a YAML mapping.")
            return dict(content)
        packaged = load_packaged_domain_config(name.lower())
        return packaged if packaged is not None else {"domain": name}

    @abstractmethod
    def engineer_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific derived features safely without mutating the caller's DataFrame."""

    @abstractmethod
    def compute_domain_kpis(
        self, df: pd.DataFrame, *, predictions: np.ndarray | None = None
    ) -> dict[str, float]:
        """Compute industry-standard KPI metrics from ``df`` and optional model predictions."""

    def get_validation_rules(self) -> list[ValidationRule]:
        """Return industry-specific data validation expectations."""
        return []

    def validate_rules(self, df: pd.DataFrame) -> DomainValidationEvidence:
        """Execute this plugin's declared validation rules and report their coverage."""
        return validate_domain_rules(
            df, domain=self.metadata.name, version=self.metadata.version,
            frameworks=self.metadata.compliance_frameworks, rules=self.get_validation_rules(),
        )

    @abstractmethod
    def generate_sample_dataset(self, n_samples: int = 200, random_state: int = 42) -> pd.DataFrame:
        """Generate a realistic domain-specific synthetic dataset for onboarding, demos, and testing."""

    def sample_kpi_availability(
        self, df: pd.DataFrame, values: dict[str, float]
    ) -> dict[str, dict[str, Any]]:
        """Account for every declared KPI in a sample without model predictions."""
        availability: dict[str, dict[str, Any]] = {}
        for kpi in self.metadata.kpis:
            value = values.get(kpi)
            if value is not None and math.isfinite(value):
                availability[kpi] = {"status": "available", "value": value}
                continue

            inputs = self.metadata.sample_kpi_inputs.get(kpi, SampleKPIInputs())
            missing_inputs = [column for column in inputs.columns if column not in df.columns]
            if inputs.predictions is not None:
                missing_inputs.append(inputs.predictions)
            availability[kpi] = {
                "status": "unavailable",
                "reason": "missing_inputs" if missing_inputs else "no_finite_value",
                "missing_inputs": missing_inputs,
            }
        return availability

    def summary(self) -> dict[str, Any]:
        """Return JSON-serializable plugin metadata summary."""
        return self.metadata.model_dump()


class DomainPluginRegistry:
    """Central registry managing built-in and externally installed industry domain plugins."""

    def __init__(self) -> None:
        self._plugins: dict[str, BaseDomainPlugin] = {}

    def register(self, plugin: BaseDomainPlugin) -> None:
        """Register a domain plugin instance by its canonical slug."""
        self._plugins[plugin.metadata.name.lower()] = plugin

    def get(self, name: str) -> BaseDomainPlugin:
        """Retrieve a registered domain plugin by slug."""
        key = name.lower().strip()
        if key not in self._plugins:
            raise DomainPluginError(
                f"Domain plugin '{name}' is not registered.",
                suggestions=[f"Available domains: {sorted(self._plugins.keys())}"],
            )
        return self._plugins[key]

    def list_plugins(self) -> list[BaseDomainPlugin]:
        """Return all registered domain plugins sorted alphabetically by slug."""
        return [self._plugins[k] for k in sorted(self._plugins.keys())]

    def list_names(self) -> list[str]:
        """Return sorted list of registered domain slugs."""
        return sorted(self._plugins.keys())

    def discover_entry_points(
        self, group: str = "omniforge.domains", *, skip_existing: bool = False
    ) -> int:
        """Dynamically load external plugins registered under setuptools entry points."""
        loaded = 0
        try:
            eps = importlib_metadata.entry_points(group=group)
            for ep in eps:
                try:
                    if skip_existing and ep.name.lower().strip() in self._plugins:
                        continue
                    plugin_obj = ep.load()
                    if (
                        inspect.isclass(plugin_obj)
                        and issubclass(plugin_obj, BaseDomainPlugin)
                        and plugin_obj is not BaseDomainPlugin
                        and not inspect.isabstract(plugin_obj)
                    ):
                        cls_meta = getattr(plugin_obj, "metadata", None)
                        if (
                            skip_existing
                            and isinstance(cls_meta, DomainMetadata)
                            and cls_meta.name.lower() in self._plugins
                        ):
                            continue
                        plugin_obj = plugin_obj()
                    if isinstance(plugin_obj, BaseDomainPlugin):
                        if skip_existing and plugin_obj.metadata.name.lower() in self._plugins:
                            continue
                        self.register(plugin_obj)
                        loaded += 1
                except Exception as exc:
                    logger.warning("domain_entrypoint_load_failed", entry_point=ep.name, reason=str(exc))
        except Exception as exc:
            logger.debug("domain_entrypoint_discovery_skipped", group=group, error=str(exc))
        return loaded


default_domain_registry = DomainPluginRegistry()
