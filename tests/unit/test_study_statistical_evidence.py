"""Studio statistical oracles for exact separation, clock order and eligibility."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from omniforge.api.studios.s04_stats import _evaluate_stat_test
from omniforge.api.studios.schemas import HypothesisReq
from omniforge.eda.diagnostics import UniversalDiagnosticsSuite
from omniforge.features.selection import FeatureSelector


def test_perfect_class_separation_precedes_a_finite_weaker_predictor() -> None:
    labels = np.tile([0, 1], 40)
    frame = pd.DataFrame({"weak": labels + np.random.default_rng(22).normal(size=80), "exact": labels * 1e-18})
    selector = FeatureSelector("f_test", task="classification", max_features=1).fit(frame, labels)
    assert selector.selected_features_ == ["exact"]
    assert np.isposinf(selector.scores_["exact"])
    assert 0 < selector.scores_["weak"] < np.inf


@pytest.mark.parametrize("alpha", [0, -0.01, 1, 1.1, float("nan")])
def test_all_hypothesis_modes_reject_invalid_alpha(alpha: float) -> None:
    for mode in ("custom", "auto", "complete"):
        with pytest.raises(ValidationError):
            HypothesisReq.model_validate({"alpha": alpha, "mode": mode})


def test_shapiro_is_unit_invariant_and_uses_only_the_finite_capped_sample() -> None:
    values = np.random.default_rng(77).normal(size=100)
    expected = stats.shapiro(values)
    for scale in (1, 1e-14):
        result = _evaluate_stat_test(pd.DataFrame({"x": values * scale}), "shapiro", "x", None, 0.05)
        assert result["evaluable"]
        assert result["p_value"] == pytest.approx(expected.pvalue, abs=1e-10)
    capped = _evaluate_stat_test(pd.DataFrame({"x": [np.inf, *([0] * 5000), 1]}), "shapiro", "x", None, 0.05)
    assert not capped["evaluable"]
    assert capped["p_value"] is None
    assert capped["shapiro_sample"]["tested_rows"] == 0
    assert capped["shapiro_sample"]["available_rows"] == 5001
    assert capped["shapiro_sample"]["cap_omitted_rows"] == 1


def test_sequential_diagnostics_sort_before_lagging_and_retain_tail_probability() -> None:
    n = 160
    series = np.random.default_rng(42).normal(size=n).cumsum()
    frame = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=n), "signal": series})
    suite = UniversalDiagnosticsSuite()
    expected = acorr_ljungbox(series, lags=[10], return_df=True)
    for data in (frame, frame.sample(frac=1, random_state=22)):
        report = suite.run(data, selected_modules=["stationarity_autocorrelation"])
        row = next(row for row in report.hypothesis_ledger if row["family"] == "Autocorrelation")
        assert row["statistic"] == pytest.approx(expected.iloc[0]["lb_stat"], abs=1e-6)
        assert row["p_value"] == pytest.approx(expected.iloc[0]["lb_pvalue"], rel=1e-9, abs=0)
        assert report.scan_limits["stationarity_autocorrelation"]["time_column"] == "date"


@pytest.mark.parametrize("case", ["missing_value", "missing_date", "duplicate_clock", "short", "no_clock"])
def test_invalid_sequential_cohorts_do_not_enter_the_correction_family(case: str) -> None:
    frame = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=50), "signal": np.arange(50, dtype=float)})
    if case == "missing_value":
        frame.loc[23, "signal"] = np.nan
    elif case == "missing_date":
        frame = frame.drop(index=23)
    elif case == "duplicate_clock":
        frame.loc[23, "date"] = frame.loc[22, "date"]
    elif case == "short":
        frame = frame.head(10)
    else:
        frame = frame.drop(columns="date")
    report = UniversalDiagnosticsSuite().run(frame, selected_modules=["stationarity_autocorrelation"])
    assert report.correction_family["n_evaluable"] == 0
    assert "stationarity_autocorrelation" not in report.executed_modules
    assert len(report.hypothesis_ledger) == 2
    assert all(row["p_value"] is None and row["decision"] == "Not evaluable" for row in report.hypothesis_ledger)


def test_studio05_json_preserves_infinite_f_order_and_consensus() -> None:
    from uuid import uuid4

    from fastapi.testclient import TestClient

    from omniforge.api.auth import get_api_key
    from omniforge.api.main import create_app

    labels = np.tile([0, 1], 40)
    frame = pd.DataFrame({"weaker": labels + np.random.default_rng(17).normal(size=80), "perfect": labels, "target": labels})
    client = TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex})
    uploaded = client.post("/api/workbench/s01/upload", files={"file": ("signals.csv", frame.to_csv(index=False), "text/csv")})
    assert uploaded.status_code == 200, uploaded.text
    for mode in ("custom", "complete"):
        response = client.post("/api/workbench/s05/select", json={"mode": mode, "target": "target", "method": "f_test", "top_k": 1, "significant_only": False})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["selected_features"] == ["perfect"]
        first, second = result["rankings"]
        assert first["feature"] == "perfect"
        assert first["normalized_score"] > second["normalized_score"]
        if mode == "custom":
            assert first["score"] is None and first["score_status"] == "perfect_separation"
        assert next(m for m in result["method_breakdown"] if m["method"] == "f_test")["perfect_features"] == ["perfect"]
