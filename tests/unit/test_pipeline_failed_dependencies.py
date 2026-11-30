"""Verify that partial DAG execution preserves declared dependencies."""

from __future__ import annotations

from pathlib import Path

from omniforge.pipelines.base import FunctionStep, PipelineContext
from omniforge.pipelines.dag import PipelineDAG
from omniforge.pipelines.executor import PipelineExecutor


def test_failure_blocks_descendants_and_leaves_independent_work_available(tmp_path: Path) -> None:
    dag = PipelineDAG("validation")
    calls: list[str] = []

    def validate(context: PipelineContext) -> str:
        if context.params["invalid"]:
            raise ValueError("fixture outside accepted range")
        return "valid"

    def compute(context: PipelineContext) -> int:
        calls.append("compute")
        return 27

    dag.add_step(FunctionStep("validate", validate, retries=1))
    dag.add_step(FunctionStep("independent", lambda context: 9))
    dag.add_step(FunctionStep("compute", compute, depends_on=["validate"], cacheable=True, implementation_version="1"))
    dag.add_step(FunctionStep("publish", lambda context: 42, depends_on=["compute", "independent"]))
    executor = PipelineExecutor(cache_dir=tmp_path, fail_fast=False, track_carbon=False)
    result = executor.execute(dag, params={"invalid": True})
    assert result.status == "failed"
    records = {record.step_id: record for record in result.step_records}
    assert records["validate"].status == "failed"
    assert records["independent"].status == "success"
    assert records["compute"].status == "skipped"
    assert records["publish"].status == "skipped"
    assert records["publish"].metadata["blocked_by"] == ["compute"]
    assert result.context.step_outputs == {"independent": 9}
    assert calls == []
    assert not list(tmp_path.glob("*.cache-v4"))

    recovered = executor.execute(dag, params={"invalid": False})
    assert recovered.status == "success"
    assert recovered.context.step_outputs["publish"] == 42
    assert calls == ["compute"]
