"""Guard storage settings that are consumed rather than merely declared."""

from __future__ import annotations

from pathlib import Path

import pytest

from omniforge.config.settings import get_settings
from omniforge.mlops.registry import ModelRegistry
from omniforge.mlops.tracking import ExperimentTracker


def test_sdk_store_defaults_consume_environment_and_explicit_arguments_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "workspace"
    artifacts = tmp_path / "shared-artifacts"
    tracking_db = tmp_path / "tracking" / "tracker.sqlite"
    monkeypatch.setenv("OMNIFORGE_PATHS__WORKSPACE_DIR", str(root))
    monkeypatch.setenv("OMNIFORGE_PATHS__ARTIFACT_STORE_DIR", str(artifacts))
    monkeypatch.setenv("OMNIFORGE_PATHS__TRACKING_DB_PATH", str(tracking_db))
    monkeypatch.delenv("OMNIFORGE_PATHS__REGISTRY_DB_PATH", raising=False)
    get_settings.cache_clear()
    try:
        tracker = ExperimentTracker()
        registry = ModelRegistry()
        assert tracker.db_path == tracking_db and tracker.db_path.is_file()
        assert tracker.artifact_root == artifacts
        assert registry.db_path == root / "model_registry.db" and registry.db_path.is_file()
        assert registry.artifact_dir == artifacts / "registry"

        override_db = tmp_path / "explicit" / "registry.sqlite"
        override_artifacts = tmp_path / "explicit" / "artifacts"
        explicit = ModelRegistry(db_path=override_db, artifact_dir=override_artifacts)
        assert explicit.db_path == override_db and override_db.is_file()
        assert explicit.artifact_dir == override_artifacts and override_artifacts.is_dir()
    finally:
        get_settings.cache_clear()
