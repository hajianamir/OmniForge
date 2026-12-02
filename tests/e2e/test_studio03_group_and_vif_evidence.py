"""Original Studio 03 counterexamples through authenticated Workbench routes."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app


def _run_diagnostics(frame: pd.DataFrame, modules: list[str], **criteria: str) -> dict:
    headers = {"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}
    with TestClient(create_app(), headers=headers) as client:
        upload = client.post(
            "/api/workbench/s01/upload",
            files={"file": ("diagnostics.csv", frame.to_csv(index=False), "text/csv")},
        )
        assert upload.status_code == 200, upload.text
        response = client.post(
            "/api/workbench/s03/run", json={"mode": "custom", "selected_modules": modules, **criteria},
        )
        assert response.status_code == 200, response.text
        return response.json()["report"]


def test_vif_distinguishes_exact_collinearity_from_unavailable_predictors() -> None:
    rng = np.random.default_rng(42)
    x, z = rng.normal(size=(2, 100))
    report = _run_diagnostics(
        pd.DataFrame({"x": x, "z": z, "combined": 0.6 * x + z, "constant": np.ones(100), "target": rng.normal(size=100)}),
        ["multicollinearity_vif"],
    )
    evidence = report["vif_diagnostics"]
    for column in ("x", "z", "combined"):
        assert report["vif_scores"][column] is None
        assert evidence[column] == {
            "status": "perfect_collinearity", "value": None,
            "reason": "linearly_dependent_at_numeric_precision", "n_complete": 100,
        }
    assert evidence["constant"]["status"] == "unavailable"
    assert evidence["constant"]["reason"] == "constant_on_complete_rows"
    assert "target" not in evidence


def test_vif_preserves_large_finite_values() -> None:
    rng = np.random.default_rng(113)
    original = rng.normal(size=100)
    proxy = 2.0 * original + rng.normal(scale=5e-8, size=100)
    report = _run_diagnostics(
        pd.DataFrame({"original": original, "proxy": proxy, "target": rng.normal(size=100)}),
        ["multicollinearity_vif"],
    )
    entry = report["vif_diagnostics"]["original"]
    assert entry["status"] == "finite"
    centered = original - original.mean()
    predictor = proxy - proxy.mean()
    residual = centered - (centered @ predictor) / (predictor @ predictor) * predictor
    assert entry["value"] == pytest.approx((centered @ centered) / (residual @ residual), rel=5e-8)


@pytest.mark.parametrize("group_counts", [(18, 18), (10, 25, 47)])
def test_group_screen_uses_welch_without_pooled_normality_selection(group_counts: tuple[int, ...]) -> None:
    groups = [
        np.linspace(-1, 1, count) * (1 + i if len(group_counts) == 3 else 1) + 8 * i
        for i, count in enumerate(group_counts)
    ]
    frame = pd.DataFrame({
        "response": np.concatenate(groups),
        "group": np.repeat(list("ABC"[:len(groups)]), group_counts),
    })
    assert stats.shapiro(frame["response"]).pvalue < 0.05
    report = _run_diagnostics(frame, ["normality_distribution", "group_difference_tests"], parametric_mode="auto")
    row = next(item for item in report["hypothesis_ledger"] if item["family"] == "Group Comparison")
    if len(groups) == 2:
        reference = stats.ttest_ind(*groups, equal_var=False)
        assert row["test_name"] == "welch_t_test"
        assert [row["n_a"], row["n_b"]] == list(group_counts)
    else:
        reference = stats.f_oneway(*groups, equal_var=False)
        assert row["test_name"] == "welch_one_way_anova"
        assert row["group_sizes"] == list(group_counts)
    assert row["statistic"] == pytest.approx(reference.statistic, abs=5e-7)
    assert row["p_value"] == pytest.approx(reference.pvalue, rel=1e-9, abs=1e-30)
    assert row["interpretation"].startswith("Unadjusted test:")
    assert report["inference_scope"]["purpose"] == "exploratory_screening"
    assert report["inference_scope"]["group_comparison_policy"] == "welch_t_or_welch_anova"
