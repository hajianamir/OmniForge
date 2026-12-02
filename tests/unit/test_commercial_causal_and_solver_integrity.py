"""Regression checks for numerical contracts from the commercial integrity audit."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.causal import CausalInferenceEngine
from omniforge.core.exceptions import CausalInferenceError, OptimizationError
from omniforge.optimization import OptimizationEngine, solvers


def test_linear_solution_preserves_small_equality_and_transportation_flow() -> None:
    demand = 4e-7
    engine = OptimizationEngine()
    for result in (
        engine.solve_lp([2.0], A_eq=[[1.0]], b_eq=[demand]),
        engine.solve_milp([2.0], [0], A_eq=[[1.0]], b_eq=[demand]),
    ):
        assert result.optimal and result.solution == pytest.approx([demand], abs=1e-15)
        assert result.objective_value == pytest.approx(2.0 * demand, abs=1e-15)
        assert result.details["max_equality_residual"] == 0.0
    flow = engine.solve_transportation([demand], [demand], [[2.0]])
    assert flow.solution == {"flow_matrix": [[demand]]}
    assert flow.details["max_equality_residual"] == 0.0


@pytest.mark.parametrize("field,value,pair", [
    ("A_ub", [[1.0]], "A_ub and b_ub"),
    ("b_ub", [3.0], "A_ub and b_ub"),
    ("A_eq", [[1.0]], "A_eq and b_eq"),
    ("b_eq", [3.0], "A_eq and b_eq"),
])
def test_linear_solvers_require_complete_constraint_pairs(
    field: str, value: list[float] | list[list[float]], pair: str,
) -> None:
    engine = OptimizationEngine()
    with pytest.raises(OptimizationError, match=pair):
        engine.solve_lp([1.0], **{field: value})
    with pytest.raises(OptimizationError, match=pair):
        engine.solve_milp([1.0], [1], upper_bounds=[5.0], maximize=True, **{field: value})


def test_linear_solvers_check_feasibility_of_solver_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(solvers, "linprog", lambda **_: SimpleNamespace(success=True, x=[0.0]))
    monkeypatch.setattr(solvers, "milp", lambda **_: SimpleNamespace(success=True, x=[0.5]))
    engine = OptimizationEngine()
    with pytest.raises(OptimizationError, match="failed feasibility verification") as lp:
        engine.solve_lp([1.0], A_eq=[[1.0]], b_eq=[4e-7])
    assert lp.value.context["max_equality_residual"] == 4e-7
    with pytest.raises(OptimizationError, match="failed feasibility verification") as milp:
        engine.solve_milp([1.0], [1], upper_bounds=[1.0])
    assert milp.value.context["max_integrality_residual"] == 0.5


def test_milp_accepts_semi_integer_zero_but_rejects_fractional_codes() -> None:
    engine = OptimizationEngine()
    result = engine.solve_milp([1.0], [3], lower_bounds=[2.0], upper_bounds=[4.0])
    assert result.optimal and result.solution == [0.0]
    assert result.details["max_bound_violation"] == 0.0
    with pytest.raises(OptimizationError, match="integrality codes"):
        engine.solve_milp([1.0], np.array([1.5]))


def test_portfolio_handles_zero_and_small_positive_volatility() -> None:
    engine = OptimizationEngine()
    zero = engine.optimize_portfolio([0.02], [[0.0]])
    assert zero.details["sharpe_ratio"] is None
    assert zero.details["sharpe_status"] == "undefined_zero_volatility"
    small = engine.optimize_portfolio([0.02], [[1e-26]])
    assert small.details["volatility"] == pytest.approx(1e-13, abs=1e-20)
    assert small.details["sharpe_ratio"] == pytest.approx(2e11)


@pytest.mark.parametrize("method", ["aipw", "ipw", "psm", "t_learner", "s_learner", "x_learner"])
def test_binary_methods_reject_separated_propensity_support(method: str) -> None:
    df = pd.DataFrame({"t": [0, 1] * 20, "x": [0, 1] * 20, "y": [0, 2] * 20})
    with pytest.raises(CausalInferenceError, match="propensity ranges do not overlap"):
        CausalInferenceEngine().estimate_ate(
            df, treatment_col="t", outcome_col="y", confounders=["x"], method=method, run_refutations=False,
        )


def test_binary_estimation_reports_samples_and_partial_overlapping_support() -> None:
    df = pd.DataFrame({
        "t": [0] * 20 + [1] * 20 + [1],
        "x": [-2, -1, 0, 1] * 5 + [0, 1, 2, 3] * 5 + [None],
        "y": [0] * 20 + [2] * 21,
    })
    result = CausalInferenceEngine(bootstrap_rounds=10).estimate_ate(
        df, treatment_col="t", outcome_col="y", confounders=["x"], method="ipw", run_refutations=False,
    )
    assert result.ate == 2.0
    assert result.n_treated == result.n_control == 20
    assert result.details["sample_accounting"] == {
        "n_input": 41, "n_complete": 40, "n_excluded_missing": 1, "n_treatment_other_than_0_or_1": 0,
    }
    overlap = result.details["treatment_contract"]["estimated_propensity_overlap"]
    assert overlap["status"] == "partial" and overlap["n_outside_common_support"] == 20


@pytest.mark.parametrize(("column", "method", "message"), [
    ("t", "dml", "Treatment values must be finite"),
    ("y", "ipw", "Outcome values must be finite"),
    ("x", "ipw", "Numeric confounder values must be finite"),
    ("z", "iv_2sls", "Instrument values must be finite"),
])
def test_causal_methods_fail_on_nonfinite_complete_inputs(column: str, method: str, message: str) -> None:
    df = pd.DataFrame({"t": [0., 1.] * 20, "x": [0., 1., 1., 0.] * 10, "y": [0., 2.] * 20, "z": [0., 1.] * 20})
    df.loc[0, column] = np.inf
    with pytest.raises(CausalInferenceError, match=message):
        CausalInferenceEngine().estimate_ate(
            df, treatment_col="t", outcome_col="y", confounders=["x"], method=method,
            instrument_col="z" if method == "iv_2sls" else None, run_refutations=False,
        )


def test_dml_uses_distinct_numeric_treatment_contract() -> None:
    t = np.linspace(2.0, 6.0, 40)
    df = pd.DataFrame({"t": t, "y": t * 2.0})
    args = dict(treatment_col="t", outcome_col="y", confounders=[], method="dml", run_refutations=False)
    engine = CausalInferenceEngine()
    result = engine.estimate_ate(df, **args)
    assert result.ate == pytest.approx(2.0, abs=0.01)
    assert result.details["treatment_contract"]["effect_scale"] == "per_unit_treatment"
    assert result.details["sample_accounting"]["n_treatment_other_than_0_or_1"] == len(df)
    with pytest.raises(CausalInferenceError, match="variation in treatment"):
        engine.estimate_ate(df.assign(t=0.0), **args)


def test_causal_and_portfolio_integrity_reaches_rest_and_workbench() -> None:
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        records = [{"t": t, "y": t} for t in [0, 1, 2] * 20]
        rest = client.post(
            "/api/v1/causal/estimate",
            json={"records": records, "treatment_col": "t", "outcome_col": "y", "confounders": [], "method": "ipw"},
        )
        assert rest.status_code == 400, rest.text
        assert rest.json()["error_code"] == "OmniForge-CAUS-001"
        csv = pd.DataFrame(records).to_csv(index=False)
        upload = client.post("/api/workbench/s01/upload", files={"file": ("causal.csv", csv, "text/csv")})
        assert upload.status_code == 200, upload.text
        causal = client.post(
            "/api/workbench/s08/causal", json={"treatment_col": "t", "outcome_col": "y", "method": "ipw", "confounders": []},
        )
        assert causal.status_code == 400, causal.text
        assert causal.json()["error_code"] == "OmniForge-CAUS-001"

        rest = client.post("/api/v1/optimization/portfolio", json={
            "expected_returns": [0.02, 0.02], "covariance_matrix": [[0., 0.], [0., 0.]],
        })
        assert rest.status_code == 200, rest.text
        assert rest.json()["details"]["sharpe_ratio"] is None
        prices = b"asset_a,asset_b\n1,4\n2,8\n4,16\n8,32\n"
        upload = client.post("/api/workbench/s01/upload", files={"file": ("prices.csv", prices, "text/csv")})
        assert upload.status_code == 200, upload.text
        response = client.post("/api/workbench/s08/optimize", json={
            "asset_cols": ["asset_a", "asset_b"], "input_mode": "prices", "order": "row_order",
        })
        assert response.status_code == 200, response.text
        portfolio = response.json()["optimization"]
        assert portfolio["details"]["volatility"] == 0.0
        assert portfolio["details"]["sharpe_ratio"] is None
        assert portfolio["return_estimation"]["covariance_method"] == "sample_covariance"
