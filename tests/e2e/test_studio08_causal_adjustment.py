"""Explicit causal roles and adjustment through the authenticated studio."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.causal import CausalInferenceEngine
from omniforge.core.exceptions import CausalInferenceError

ROOT = "/api/workbench"


@pytest.mark.parametrize("instrument", ["constant", "conditional_duplicate", "conditionally_irrelevant"])
def test_workbench_iv_rejects_unidentified_effects(instrument: str) -> None:
    control, driver, unused = np.tile(
        np.array([[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]]), (25, 1),
    ).T
    treatment = 2 * control + driver
    instruments = {"constant": np.ones(100), "conditional_duplicate": 7 + 3 * control,
                   "conditionally_irrelevant": 2 * control + unused}
    study = pd.DataFrame({"control": control, "treatment": treatment, "instrument": instruments[instrument],
                          "outcome": 3 * treatment + control + np.random.default_rng(1).normal(size=100)})
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        uploaded = client.post(
            f"{ROOT}/s01/upload", files={"file": ("iv.csv", study.to_csv(index=False), "text/csv")},
        )
        assert uploaded.status_code == 200, uploaded.text
        response = client.post(f"{ROOT}/s08/causal", json={
            "method": "iv_2sls", "treatment_col": "treatment", "outcome_col": "outcome",
            "confounders": ["control"], "instrument_col": "instrument",
        })
        assert response.status_code == 400, response.text
        assert "unidentified" in response.json()["message"]
        assert "s08_causal" not in client.get(f"{ROOT}/results").json()["results"]


def test_iv_2sls_preserves_identified_effect_and_structural_hc1_across_instrument_units() -> None:
    rng = np.random.default_rng(29)
    control, instrument, endogeneity, noise = rng.normal(size=(4, 150))
    treatment = 2 * instrument + 0.5 * control + endogeneity
    outcome = 3 * treatment + 0.7 * control + endogeneity + (1 + np.abs(control)) * noise
    intercept = np.ones_like(control)
    design = np.column_stack((intercept, control, treatment))
    instruments = np.column_stack((intercept, control, instrument))
    projected_design = instruments @ np.linalg.lstsq(instruments, design, rcond=None)[0]
    beta = np.linalg.lstsq(projected_design, outcome, rcond=None)[0]
    structural_residuals = outcome - design @ beta
    bread = np.linalg.inv(projected_design.T @ projected_design)
    score = projected_design * structural_residuals[:, None]
    cov = len(outcome) / (len(outcome) - design.shape[1]) * bread @ score.T @ score @ bread

    for scale in (1.0, 1e-15, -1e12):
        study = pd.DataFrame({"control": control, "redundant_control": 2 * control + 1,
                              "instrument": instrument * scale, "treatment": treatment, "outcome": outcome})
        result = CausalInferenceEngine().estimate_ate(
            study, method="iv_2sls", treatment_col="treatment", outcome_col="outcome",
            instrument_col="instrument", confounders=["control", "redundant_control"],
        )
        assert result.ate == pytest.approx(beta[-1], abs=5e-7)
        assert result.std_error == pytest.approx(np.sqrt(cov[-1, -1]), abs=5e-7)
        assert result.details["first_stage_fit"] == "estimated"
        assert result.refutations["placebo_treatment"]["status"] == "unavailable"


def _fixture() -> pd.DataFrame:
    rng = np.random.default_rng(19)
    n = 120
    group = np.repeat(np.arange(12), 10)
    x = rng.normal(size=n)
    t = np.tile([0, 1], n // 2)
    t[:40] = 0
    t[80:] = 1
    y = 2.0 * t + 0.5 * x + rng.normal(scale=0.2, size=n)
    return pd.DataFrame({
        "segment": group, "confounder": x, "noise": rng.random(n), "proxy_y": y, "treatment": t, "outcome": y,
    })


def test_workbench_causal_adjustment_requires_explicit_valid_study_roles() -> None:
    study = _fixture()
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        uploaded = client.post(
            f"{ROOT}/s01/upload", files={"file": ("causal.csv", study.to_csv(index=False), "text/csv")},
        )
        assert uploaded.status_code == 200, uploaded.text
        selected = client.post(f"{ROOT}/targets", json={"targets": ["outcome"]})
        assert selected.status_code == 200, selected.text
        excluded = client.post(f"{ROOT}/exclusions", json={"excluded_columns": ["noise"]})
        assert excluded.status_code == 200, excluded.text
        lock = client.post(f"{ROOT}/split-lock", json={"strategy": "group", "group_col": "segment", "test_size": 0.25})
        assert lock.status_code == 200, lock.text

        url = f"{ROOT}/s08/causal"
        base = {"treatment_col": "treatment", "outcome_col": "outcome", "method": "aipw"}
        omitted = client.post(url, json=base)
        assert omitted.status_code == 400
        assert "explicitly choose no adjustment" in omitted.json()["detail"]
        for bad in (["missing"], ["noise"], ["segment"], ["confounder", "confounder"], ["outcome"], ["treatment"]):
            response = client.post(url, json={**base, "confounders": bad})
            assert response.status_code == 400, response.text
        extra_role = client.post(url, json={**base, "confounders": [], "instrument_col": "confounder"})
        assert extra_role.status_code == 400
        assert "IV-2SLS" in extra_role.json()["detail"]
        assert "s08_causal" not in client.get(f"{ROOT}/results").json()["results"]

        unadjusted = client.post(url, json={**base, "confounders": []})
        adjusted = client.post(url, json={**base, "confounders": ["confounder"]})
        for response, columns, status in ((unadjusted, [], "explicit_empty"), (adjusted, ["confounder"], "explicit")):
            assert response.status_code == 200, response.text
            result = response.json()["causal"]
            expected = CausalInferenceEngine().estimate_ate(
                study, treatment_col="treatment", outcome_col="outcome", confounders=columns, run_refutations=False,
            )
            assert result["ate"] == pytest.approx(expected.ate, abs=5e-6)
            assert result["study_design"] == {
                "scope": "active_study", "method": "aipw", "roles": {"treatment": "treatment", "outcome": "outcome"},
                "adjustment": status, "adjustment_columns": columns,
            }
            assert result["details"]["adjustment_columns"] == columns
            assert result["details"]["nuisance_fit_scope"] == "cross_fitted_complete_cases"
            assert result["details"]["identification_assumptions"]
            assert result["details"]["sample_accounting"]["n_complete"] == len(study)
        assert adjusted.json()["causal"]["ate"] == pytest.approx(2.0, abs=0.1)


def test_causal_sdk_cannot_silently_ignore_wrong_method_instrument_or_hidden_did_code() -> None:
    study = _fixture()
    engine = CausalInferenceEngine()
    args = dict(treatment_col="treatment", outcome_col="outcome", confounders=[])
    with pytest.raises(CausalInferenceError, match="used only"):
        engine.estimate_ate(study, **args, method="aipw", instrument_col="noise")
    with pytest.raises(CausalInferenceError, match="requires"):
        engine.estimate_ate(study, **args, method="iv_2sls")
    with pytest.raises(CausalInferenceError, match="distinct"):
        engine.estimate_ate(study, **args, method="iv_2sls", instrument_col="outcome")

    study = study.assign(group=(study["segment"] >= 6).astype(int), post=np.arange(len(study)) % 2)
    did_args = dict(group_col="group", post_col="post", outcome_col="outcome", cluster_col="segment")
    complete = engine.difference_in_differences(study, **did_args)
    assert complete["sample_accounting"]["cell_counts"] == {
        "control_pre": 30, "control_post": 30, "treated_pre": 30, "treated_post": 30,
    }
    study.loc[0, "outcome"] = np.nan
    study.loc[0, "post"] = 2
    with pytest.raises(CausalInferenceError, match="binary treatment and period"):
        engine.difference_in_differences(study, **did_args)
