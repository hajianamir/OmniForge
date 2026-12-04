"""Independent checks for split allocation and SDK temporal contract propagation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from omniforge.core.exceptions import DataValidationError
from omniforge.data.splitting import LeakageSafeSplitter, SplitConfig, SplitResult
from omniforge.pipelines.builder import PipelineBuilder
from omniforge.pipelines.executor import PipelineExecutor


def test_infeasible_stratification_describes_the_actual_allocation() -> None:
    df = pd.DataFrame({"x": np.arange(30), "target": ["rare", *(["common"] * 29)]})
    result = LeakageSafeSplitter(SplitConfig(strategy="stratified")).split(df, target_col="target")
    _, reference_holdout = train_test_split(np.arange(30), test_size=0.2, random_state=42)
    np.testing.assert_array_equal(result.test_indices, reference_holdout)
    assert result.config.strategy == "stratified"
    assert result.strategy_used == "random"
    assert result.audit_report is not None
    assert result.audit_report.strategy_used == "random"
    assert any("unstratified" in warning for warning in result.audit_report.warnings)


def test_group_validation_is_returned_or_rejected_but_never_omitted() -> None:
    config = SplitConfig(strategy="group", group_col="entity", val_size=0.2)
    df = pd.DataFrame({"entity": np.repeat(["a", "b", "c"], 10), "x": np.arange(30)})
    result = LeakageSafeSplitter(config).split(df)
    assert result.val_df is not None
    partitions = [set(part.entity) for part in (result.train_df, result.val_df, result.test_df)]
    assert len(set.union(*partitions)) == sum(map(len, partitions)) == 3
    with pytest.raises(DataValidationError, match="Grouped validation requires"):
        LeakageSafeSplitter(config).split(df.iloc[:20])


@pytest.mark.parametrize("named_clock", [False, True])
def test_sdk_temporal_cleaning_enforces_prior_only_fill(named_clock: bool) -> None:
    clock = np.arange(40)
    signal = clock.astype(float) + 100
    signal[[4, 34]] = np.nan
    df = pd.DataFrame({"clock": clock, "signal": signal, "target": clock**2})
    dag = PipelineBuilder.from_dict({"steps": [
        {"step_id": "outer", "step_type": "split", "config": {
            "strategy": "time_series", "target_column": "target", "time_col": "clock" if named_clock else None,
        }},
        {"step_id": "prepare", "step_type": "clean", "depends_on": ["outer"], "config": {
            "numeric_imputation": "bfill", "causal_time_series": False,
            "outlier_method": "none", "drop_exact_duplicates": False,
        }},
    ]})
    run = PipelineExecutor(track_carbon=False).execute(dag, initial_artifacts={"raw_data": df})
    assert run.status == "success", run.to_dict()
    assert run.context.get("train_data").loc[4, "signal"] == 103
    assert run.context.get("test_data").loc[34, "signal"] == 133
    assert run.context.get("cleaning_report").effective_numeric_imputation == "causal_ffill"


def test_sdk_automl_keeps_outer_chronology_gap_and_predictor_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[SplitResult] = []
    actual = LeakageSafeSplitter.split

    def observe(self: LeakageSafeSplitter, df: pd.DataFrame, *, target_col: str | None = None) -> SplitResult:
        result = actual(self, df, target_col=target_col)
        calls.append(result)
        return result

    monkeypatch.setattr(LeakageSafeSplitter, "split", observe)
    rng = np.random.default_rng(734)
    time = np.arange(88)
    data = pd.DataFrame({"clock": time, "signal": rng.normal(size=88), "target": time**1.25})
    dag = PipelineBuilder.from_dict({"steps": [
        {"step_id": "outer", "step_type": "split", "config": {
            "strategy": "time_series", "time_col": "clock", "gap": 4, "target_column": "target",
        }},
        {"step_id": "fit", "step_type": "automl", "depends_on": ["outer"], "config": {
            "target_column": "target", "include_deep": False, "enable_ensembling": False,
            "cv_folds": 2, "tune_top_k": 1, "tune_trials": 2, "time_budget_seconds": 20,
        }},
    ]})
    run = PipelineExecutor(track_carbon=False).execute(dag, initial_artifacts={"raw_data": data})
    assert run.status == "success", run.to_dict()
    outer, inner = calls[:2]
    for partition in (outer, inner):
        assert partition.strategy_used == "time_series" and partition.config.gap == 4
        assert partition.test_df.clock.min() - partition.train_df.clock.max() >= 5
    assert set(inner.test_df.clock).isdisjoint(outer.test_df.clock)
    evaluation = run.context.get("automl_result").metadata["evaluation"]
    assert evaluation["validation_split_strategy"] == "time_series"
    assert evaluation["input_columns"] == ["signal"]


def test_reusing_a_removed_column_label_cannot_inherit_its_row_local_certificate() -> None:
    from omniforge.ui.state import (
        default_workspace_dict,
        feature_fit_scopes,
        get_protected_engineered_columns,
        load_new_dataset,
        set_engineered_feature_sources,
        update_active_dataset,
    )

    state = default_workspace_dict()
    raw = pd.DataFrame({"signal": [1, 2, 3], "outcome": [0, 0, 1]})
    load_new_dataset(state, raw, "provenance", "unit", default_targets=["outcome"])
    derived = raw.assign(fitted=raw["outcome"] + 1, reused=raw["signal"] ** 2)
    set_engineered_feature_sources(derived, raw, {"fitted": ("outcome",), "reused": ("signal",)})
    update_active_dataset(state, derived, "Features", "materialize", row_index_preserved=True,
                          new_feature_fit_scopes={"fitted": [0, 1, 2], "reused": []})
    active = state["uap_df"].drop(columns="reused").rename(columns={"fitted": "reused"})
    update_active_dataset(state, active, "Cleaning", "drop then rename", row_index_preserved=True,
                          renamed_columns={"signal": "signal", "outcome": "outcome", "fitted": "reused"})
    assert feature_fit_scopes(state["uap_df"]) == {"reused": [0, 1, 2]}
    assert get_protected_engineered_columns(state, state["uap_df"]) == ["reused"]
