"""Studio 08 binds portfolio estimates to explicit and comparable observations."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.covariance import LedoitWolf

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.core.exceptions import DataValidationError, OptimizationError
from omniforge.optimization import optimize_portfolio_history


def test_shuffled_prices_use_joint_regular_edges_without_bridging_missing_rows() -> None:
    frame = pd.DataFrame({
        "when": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"],
        "a": [100.0, 110.0, 132.0, 264.0, 277.2, np.nan, 300.0],
        "b": [100.0, 102.0, 110.16, 70.0, 72.8, 80.0, 88.0],
        "irrelevant": np.arange(7),
    }).iloc[[4, 0, 6, 2, 5, 1, 3]]
    oracle = np.array([[0.10, 0.02], [0.20, 0.08], [0.05, 0.04]])
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        uploaded = client.post("/api/workbench/s01/upload", files={"file": ("prices.csv", frame.to_csv(index=False), "text/csv")})
        assert uploaded.status_code == 200, uploaded.text
        response = client.post("/api/workbench/s08/optimize", json={
            "asset_cols": ["b", "a"], "input_mode": "prices", "order": "time_column", "time_col": "when",
        })
        assert response.status_code == 200, response.text
        payload = response.json()["optimization"]
        meta = payload["return_estimation"]
        assert meta["asset_columns"] == ["b", "a"]
        assert meta["n_source_rows"] == 7
        assert meta["n_candidate_intervals"] == 6
        assert meta["n_intervals"] == 3
        assert meta["n_invalid_intervals"] == 2
        assert meta["n_irregular_intervals"] == 1
        assert meta["used_time_start"] == "2024-01-01T00:00:00+00:00"
        assert meta["used_time_end"] == "2024-01-06T00:00:00+00:00"
        assert meta["expected_returns"] == pytest.approx({"a": oracle[:, 0].mean(), "b": oracle[:, 1].mean()})
        weights = np.array([payload["solution"]["a"], payload["solution"]["b"]])
        assert weights.sum() == pytest.approx(1.0, abs=1e-9)
        covariance = np.cov(oracle, rowvar=False, ddof=1)
        assert payload["details"]["volatility"] == pytest.approx(np.sqrt(weights @ covariance @ weights))
        omitted = client.post("/api/workbench/s08/optimize", json={})
        assert omitted.status_code == 422
        for request in (
            {"asset_cols": ["a", "typo"], "order": "row_order"},
            {"asset_cols": ["a", "a"], "order": "row_order"},
            {"asset_cols": ["a", "b"], "order": "time_column", "time_col": "typo"},
        ):
            rejected = client.post("/api/workbench/s08/optimize", json={"input_mode": "prices", **request})
            assert rejected.status_code == 400, rejected.text
        exclusion = client.post("/api/workbench/exclusions", json={"excluded_columns": ["a"]})
        assert exclusion.status_code == 200, exclusion.text
        rejected = client.post("/api/workbench/s08/optimize", json={
            "asset_cols": ["a", "b"], "input_mode": "prices", "order": "row_order",
        })
        assert rejected.status_code == 400, rejected.text


def test_sdk_uses_declared_returns_and_ledoit_wolf_onto_comparable_periods() -> None:
    frame = pd.DataFrame({
        "clock": ["10", "2", "3", "4", "200"],
        "a": [8.0, 2.0, -130.0, 4.0, 1.0],
        "b": [-3.0, 3.0, 4.0, np.nan, 2.0],
    })
    oracle = np.array([[0.02, 0.03], [0.08, -0.03], [0.01, 0.02]])
    result = optimize_portfolio_history(
        frame, asset_columns=["a", "b"], input_mode="returns", input_return_unit="percent",
        order="time_column", time_column="clock", covariance_estimator="ledoit_wolf",
    )
    meta = result.return_estimation
    assert meta.expected_returns == pytest.approx(dict(zip(("a", "b"), oracle.mean(axis=0), strict=True)))
    assert meta.n_intervals == 3 and meta.n_invalid_intervals == 2
    assert meta.n_off_cadence_transitions == 2 and meta.n_irregular_intervals == 0
    assert (meta.used_time_start, meta.used_time_end) == (2, 200)
    assert meta.covariance_method == "ledoit_wolf_2004"
    covariance = LedoitWolf().fit(oracle).covariance_
    weights = np.array([result.solution["a"], result.solution["b"]])
    assert result.details["volatility"] == pytest.approx(np.sqrt(weights @ covariance @ weights))


def test_sdk_rejects_ambiguous_roles_and_invalid_clock() -> None:
    frame = pd.DataFrame({"clock": [1, 1, 2, 3], "a": [5, 6, 7, 8], "b": [7, 8, 9, 10]})
    with pytest.raises(DataValidationError, match="duplicate"):
        optimize_portfolio_history(frame, asset_columns=["a", "b"], input_mode="prices", order="time_column", time_column="clock")
    with pytest.raises(OptimizationError, match="cannot also be an asset"):
        optimize_portfolio_history(frame, asset_columns=["clock", "b"], input_mode="prices", order="time_column", time_column="clock")
    with pytest.raises(OptimizationError, match="fractions or percentages"):
        optimize_portfolio_history(frame, asset_columns=["a", "b"], input_mode="returns", order="row_order")
