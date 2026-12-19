from __future__ import annotations

import json
import runpy
import secrets
from concurrent.futures import ThreadPoolExecutor

import nbformat
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from omniforge.core.logging import get_tenant_context, set_tenant_context
from omniforge.core.performance import GLOBAL_DF_CACHE, lttb_downsample, smart_sample_df
from omniforge.data.cleaning import CleaningConfig, DataCleaner
from omniforge.data.feature_store import FeatureEntity, LocalFeatureStore
from omniforge.data.quality import DataQualityProfiler
from omniforge.models.baselines import LogisticBaseline
from omniforge.reporting.exporters import ReportExporters


def test_forest_chain_replays_training_rounds_without_refitting(monkeypatch):
    from sklearn.ensemble import RandomForestRegressor

    x = np.arange(40, dtype=float)
    train = pd.DataFrame({"a": x, "b": x**2, "c": x * 3})
    train.loc[::4, "a"] = np.nan
    train.loc[1::3, "b"] = np.nan
    cleaner = DataCleaner(
        CleaningConfig(numeric_imputation="missforest", random_seed=173, imputation_max_iter=4, outlier_method="none")
    )
    cleaner.fit(train)
    chain = cleaner._state.iterative_imputer
    assert chain is not None and chain.n_iter_ >= 2
    assert all(step.estimator.random_state == 173 and step.estimator.n_jobs > 0 for step in chain.imputation_sequence_)

    def fail_fit(*args, **kwargs):
        pytest.fail("Forest refit during transform")

    monkeypatch.setattr(RandomForestRegressor, "fit", fail_fit)
    first, _ = cleaner.transform(train.iloc[:6])
    second, _ = cleaner.transform(train)
    assert not first.isna().any().any()
    pd.testing.assert_frame_equal(first, second.iloc[:6])


def test_generated_service_uses_distinct_secrets_and_verifies_artifact(tmp_path, monkeypatch):
    signing = secrets.token_hex(32)
    api_key = secrets.token_hex(32)
    monkeypatch.setenv("OMNIFORGE_ARTIFACT_SIGNING_KEY", signing)
    monkeypatch.delenv("OMNIFORGE_INFERENCE_API_KEY", raising=False)
    X = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6]})
    model = LogisticBaseline().fit(X, np.array([0, 0, 0, 1, 1, 1]))
    artifact = tmp_path / "model.joblib"
    model.save(artifact)
    service = ReportExporters.export_microservice_bundle(tmp_path / "service", model_artifact_path=artifact)
    app = service / "app.py"
    assert signing not in app.read_text()
    with pytest.raises(RuntimeError, match="INFERENCE_API_KEY"):
        runpy.run_path(str(app))
    monkeypatch.setenv("OMNIFORGE_INFERENCE_API_KEY", api_key)
    with TestClient(runpy.run_path(str(app))["app"]) as client:
        data = {"records": [{"x": 2}]}
        assert client.post("/predict", json=data).status_code == 401
        headers = {"X-API-Key": api_key}
        result = client.post("/predict", json=data, headers=headers)
        assert result.json()["predictions"] == model.predict(X.iloc[[1]]).tolist()
        assert client.post("/predict", json={"records": [{"z": 2}]}, headers=headers).status_code == 422
    (service / artifact.name).write_bytes(b"changed")
    from omniforge.core.exceptions import SecurityError

    with pytest.raises(SecurityError):
        runpy.run_path(str(app))


def test_notebook_separates_model_input_and_diagnostics(tmp_path):
    notebook = nbformat.read(ReportExporters.to_jupyter_notebook(tmp_path / "analysis.ipynb"), as_version=4)
    code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    compile(code, "notebook", "exec")
    assert (
        code.index(".fit(X, y)")
        < code.index("df_raw.drop(index=automl_res.test_indices)")
        < code.index("cleaner.fit_transform(development)")
    )


def test_concurrent_registry_writers_preserve_all_entities(tmp_path):
    store = LocalFeatureStore(tmp_path)

    def add(i):
        store.register_entity(FeatureEntity(name=f"entity_{i}", join_key="id"))

    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(add, range(30)))
    assert len(json.loads((tmp_path / "registry.json").read_text())["entities"]) == 30


def test_sampling_and_nonuniform_x_axis():
    frame = pd.DataFrame({"group": ["a"] * 99 + ["b"] * 99 + ["c"] * 2})
    sample, _ = smart_sample_df(frame, 10, stratify_col="group")
    assert len(sample) == 10 and set(sample.group) == {"a", "b", "c"}
    x, _ = lttb_downsample([0, 1, 2, 99, 100], [0, 2, 3, 4, 5], 3)
    assert list(x) == [0, 2, 100]


def test_quality_cache_is_tenant_scoped_and_keeps_private_copies():
    before = get_tenant_context()
    GLOBAL_DF_CACHE.clear()
    try:
        frame = pd.DataFrame({"x": [1, 2, 3]})
        profiler = DataQualityProfiler()
        set_tenant_context("first")
        report = profiler.profile(frame)
        report.recommendations.append("mutation")
        assert "mutation" not in profiler.profile(frame).recommendations
        set_tenant_context("second")
        assert profiler.profile(frame).profiled_at != report.profiled_at
    finally:
        set_tenant_context(before)
        GLOBAL_DF_CACHE.clear()


@pytest.mark.parametrize("tool", ["train_automl", "pareto_automl"])
def test_copilot_passes_locked_rows_and_gap_to_search(tool, monkeypatch):
    from omniforge.automl.pipeline_search import AutoMLPipelineSearch
    from omniforge.copilot.memory import CopilotMemory
    from omniforge.copilot.tools import CopilotError, CopilotToolRegistry

    memory = CopilotMemory()
    frame = pd.DataFrame({"ts": range(60), "x": np.arange(60)**2, "target": np.arange(60)*3})
    memory.set_dataset("series", frame)
    registry = CopilotToolRegistry(memory)
    registry.invoke("split_lock", dict(strategy="time_series", time_col="ts", gap=2, cv_folds=3, target_col="target"))
    calls = []

    def capture(self, X, y, *, holdout, holdout_strategy):
        calls.append((X.ts.tolist(), holdout[0].ts.tolist(), holdout_strategy))
        raise RuntimeError("stop before fitting")

    monkeypatch.setattr(AutoMLPipelineSearch, "fit", capture)
    with pytest.raises(CopilotError) as error:
        registry.invoke(tool)
    assert isinstance(error.value.__cause__, RuntimeError), repr(error.value.__cause__)
    assert calls == [(list(range(46)), list(range(48, 60)), "time_series")]
    memory.set_dataset("series", frame.assign(target=-1))
    with pytest.raises(CopilotError) as error:
        registry.invoke(tool)
    assert "Dataset changed" in str(error.value.__cause__)
    assert len(calls) == 1


def test_sql_query_honors_limit(tmp_path, monkeypatch):
    from omniforge.data.connectors import ensure_demo_sqlite_database, sql_load_dataframe

    monkeypatch.setenv("OMNIFORGE_ALLOWED_DB_DIRS", str(tmp_path))
    path = ensure_demo_sqlite_database(tmp_path)
    result = sql_load_dataframe(f"sqlite:///{path}", query="SELECT 1 AS n UNION ALL SELECT 2", limit=1)
    assert result.to_dict("list") == {"n": [1]}


def test_champion_change_invalidates_derived_reports():
    from omniforge.ui.state import record_active_holdout

    keys = ("uap_automl", "uap_future_scores", "uap_report_payload", "uap_active_model_equation")
    state = dict.fromkeys(keys, "old")
    state["uap_model_equations"] = {"old": "equation"}
    record_active_holdout(state)
    assert all(state[key] is None for key in keys)
    assert state["uap_model_equations"] == {}
