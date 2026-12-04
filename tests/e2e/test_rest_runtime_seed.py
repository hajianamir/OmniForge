"""Trace the configured REST seed to real split allocations and fitted estimators."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.config.settings import OmniForgeSettings, get_settings
from omniforge.data.splitting import LeakageSafeSplitter, SplitResult
from omniforge.models.baselines import DecisionStumpRegressorBaseline
from omniforge.models.classical import ClassicalMLModel


@pytest.fixture(params=[None, 173, 2**32 - 1], ids=["default", "custom", "uint32-max"])
def configured_seed(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[int]:
    if request.param is None:
        monkeypatch.delenv("OMNIFORGE_RANDOM_SEED", raising=False)
    else:
        monkeypatch.setenv("OMNIFORGE_RANDOM_SEED", str(request.param))
    get_settings.cache_clear()
    try:
        yield 42 if request.param is None else request.param
    finally:
        get_settings.cache_clear()


def test_rest_automl_seed_reaches_split_and_fitted_reference(
    configured_seed: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[SplitResult] = []
    fitted_tree_seeds: list[int] = []
    split = LeakageSafeSplitter.split
    fit_stump = DecisionStumpRegressorBaseline._fit

    def record_split(self: LeakageSafeSplitter, *args: Any, **kwargs: Any) -> SplitResult:
        result = split(self, *args, **kwargs)
        observed.append(result)
        return result

    def record_reference(self: DecisionStumpRegressorBaseline, *args: Any, **kwargs: Any) -> None:
        fit_stump(self, *args, **kwargs)
        fitted_tree_seeds.append(self._model.get_params()["random_state"])

    monkeypatch.setattr(LeakageSafeSplitter, "split", record_split)
    monkeypatch.setattr(DecisionStumpRegressorBaseline, "_fit", record_reference)
    n = 64
    records = [{"x": i, "z": i % 7, "y": i * 0.37 + (i % 3) * 0.13} for i in range(n)]
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        response = client.post("/api/v1/automl/train", json={
            "records": records, "target_column": "y", "time_budget_seconds": 5,
        })
    assert response.status_code == 200, response.text
    outer = observed[0]
    assert outer.strategy_used == "random"

    # Independent positional oracle: shuffle positions, then shuffle the complement.
    shuffled = np.random.RandomState(configured_seed).permutation(n)
    n_test = math.ceil(n * 0.2)
    development = shuffled[n_test:]
    inner = np.random.RandomState((configured_seed + 1) % (2**32)).permutation(development)
    n_val = math.ceil(len(development) * 0.25)
    np.testing.assert_array_equal(outer.test_indices, shuffled[:n_test])
    np.testing.assert_array_equal(outer.val_indices, inner[:n_val])
    np.testing.assert_array_equal(outer.train_indices, inner[n_val:])
    assert fitted_tree_seeds and set(fitted_tree_seeds) == {configured_seed}


def test_rest_forecast_seed_reaches_fitted_forecasters(
    configured_seed: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeds_seen: list[int] = []
    fit = ClassicalMLModel._fit

    def record_forest(self: ClassicalMLModel, *args: Any, **kwargs: Any) -> None:
        fit(self, *args, **kwargs)
        if self.algorithm == "random_forest":
            seeds_seen.append(self._estimator.get_params()["random_state"])

    monkeypatch.setattr(ClassicalMLModel, "_fit", record_forest)
    records = [{"timestamp": date.isoformat(), "y": 25 + 0.3 * i + 3 * math.sin(i / 4)}
               for i, date in enumerate(pd.date_range("2025-01-01", periods=64))]
    with TestClient(create_app(), headers={"X-API-Key": get_api_key()}) as client:
        response = client.post("/api/v1/forecast/run", json={"records": records, "horizon": 3})
    assert response.status_code == 200, response.text
    result = response.json()
    assert len(result["forecast"]) == 3
    assert any(row["model"] == "ML_RandomForest" for row in result["leaderboard"])
    assert len(seeds_seen) >= 2 and set(seeds_seen) == {configured_seed}


@pytest.mark.parametrize("value", [-1, 2**32])
def test_out_of_range_runtime_seed_is_rejected_at_configuration(
    value: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OMNIFORGE_RANDOM_SEED", str(value))
    with pytest.raises(ValidationError, match="random_seed"):
        OmniForgeSettings()
