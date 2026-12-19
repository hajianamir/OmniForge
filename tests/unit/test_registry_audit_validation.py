from __future__ import annotations

import pytest

from omniforge.core.exceptions import MLOpsError
from omniforge.mlops.registry import ModelRegistry


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -float("inf"), "0.9"])
def test_invalid_metrics_are_rejected_before_artifact_creation(tmp_path, value):
    registry = ModelRegistry(db_path=tmp_path / "registry.db", artifact_dir=tmp_path / "artifacts")
    with pytest.raises(MLOpsError, match="finite numeric"):
        registry.register_model(object(), "candidate", metrics={"score": value})
    assert registry.list_versions() == []
    assert list((tmp_path / "artifacts").iterdir()) == []


@pytest.mark.parametrize("operation", ["transition", "rollback"])
def test_registry_decision_reads_hold_write_reservation(tmp_path, monkeypatch, operation):
    import sqlite3

    from sklearn.dummy import DummyRegressor

    from omniforge.core.types import ModelStage

    registry = ModelRegistry(tmp_path / "registry.db", tmp_path / "artifacts")
    model = DummyRegressor().fit([[1], [2]], [1, 2])
    registry.register_model(model, "candidate", stage=ModelStage.PRODUCTION)
    registry.register_model(model, "candidate", stage=ModelStage.PRODUCTION)
    connect = sqlite3.connect
    statements = []
    def traced_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection
    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    if operation == "transition":
        registry.transition_stage("candidate", 1, ModelStage.PRODUCTION)
    else:
        registry.rollback_production("candidate")
    assert statements[0] == "BEGIN IMMEDIATE"
    assert statements[1].startswith("SELECT ")
    versions = registry.list_versions("candidate")
    assert [v.version for v in versions if v.stage == ModelStage.PRODUCTION] == [1]
