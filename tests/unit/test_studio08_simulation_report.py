"""Studio 08 numerical scenario and Studio 12 compiled/exported evidence contracts."""

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from omniforge.api import workbench as wb
from omniforge.api.studios.s08_causal import s08_optimize, s08_simulate
from omniforge.api.studios.s12_reports import _compile_report_payload
from omniforge.api.studios.schemas import OptimizeReq, ReportCompileReq, SimulateReq
from omniforge.reporting.generator import ReportGenerator
from omniforge.ui.state import load_new_dataset


def _session():
    sid = str(uuid4())
    state = wb.get_session_state(sid)
    frame = pd.DataFrame({"a": np.sin(np.arange(50)) / 10, "b": np.cos(np.arange(50)) / 10})
    load_new_dataset(state, frame, "scenario", "test")
    return sid, state


@pytest.mark.parametrize("horizon", [12, 48])
def test_scenario_draws_match_population_formula_and_record_omissions(horizon):
    sid, state = _session()
    state["uap_df"].loc[[1, 5], "a"] = [np.nan, np.inf]
    value = state["uap_df"]["a"].replace(np.inf, np.nan).dropna()
    req = SimulateReq(target_col="a", n_simulations=20000, horizon_steps=horizon, seed=31)
    result = s08_simulate(req, sid)["simulation"]
    assert result == s08_simulate(req, sid)["simulation"]
    scenario = result["scenario"]
    assert (scenario["target_column"], scenario["horizon_steps"], scenario["seed"]) == ("a", horizon, 31)
    assert (scenario["n_used_rows"], scenario["n_source_rows"]) == (48, 50)
    assert scenario["omitted_study_positions_zero_based"] == [1, 5]
    assert result["mean"] == pytest.approx(value.mean(), abs=0.00003)
    assert result["std"] == pytest.approx(value.std(ddof=0) * np.sqrt(1 + horizon / 16), rel=0.012)
    assert result["cvar_95"] <= result["var_95"] < result["mean"]


def test_constant_simulation_and_all_missing():
    sid, state = _session()
    state["uap_df"]["a"] = 1.23e-10
    req = SimulateReq(target_col="a", n_simulations=256)
    result = s08_simulate(req, sid)["simulation"]
    assert result["mean"] == result["min"] == result["max"] == result["var_95"] == result["cvar_95"] == 1.23e-10
    assert result["std"] == 0
    state["uap_df"]["a"] = np.nan
    with pytest.raises(HTTPException, match="finite numeric observation"):
        s08_simulate(req, sid)


@pytest.mark.parametrize("kind", ["optimization", "simulation"])
def test_standalone_report_preserves_cached_result_and_exports(tmp_path, kind):
    sid, state = _session()
    if kind == "optimization":
        record = s08_optimize(OptimizeReq(asset_cols=["a", "b"], input_mode="returns", order="row_order", input_return_unit="fraction"), sid)[kind]
        table = "Portfolio Optimization"
        expected = "Budget residual"
    else:
        record = s08_simulate(SimulateReq(target_col="a", horizon_steps=17), sid)[kind]
        table = "Simulation Scenario"
        expected = "17 scenario steps"

    def compile_report(selected, tables=True):
        return _compile_report_payload(state, ReportCompileReq(
            selected_sections=selected, include_charts=False, include_tables=tables, include_dataset_appendix=False,
        ))

    payload = compile_report(["decision_intelligence"])
    assert payload["decision_results"] == {kind: record}
    assert [section["section_id"] for section in payload["sections"]] == ["decision_intelligence"]
    if kind == "optimization":
        assert payload["tables"][table][0]["budget_residual"] == record["details"]["budget_residual"]
        assert {r["asset"]: r["weight"] for r in payload["tables"]["Portfolio Allocations"]} == record["solution"]
    else:
        assert payload["tables"][table][0]["seed"] == record["scenario"]["seed"]
        assert payload["tables"]["Simulation Histogram"] == record["histogram"]
    markdown = ReportGenerator().export(payload, tmp_path / "report.md").read_text()
    assert expected in markdown and table in markdown
    assert not compile_report(["decision_intelligence"], tables=False)["tables"]
    assert "decision_results" not in compile_report([])
