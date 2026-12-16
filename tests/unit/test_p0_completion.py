from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from omniforge.copilot.agent import OmniForgeCopilotAgent
from omniforge.core.exceptions import CopilotError, MLOpsError, SecurityError
from omniforge.core.logging import _RedactingTextFormatter, redact_sensitive_value
from omniforge.core.types import Principal
from omniforge.mlops.registry import ModelRegistry
from omniforge.mlops.serving import ModelServingEngine


def test_redaction_keeps_json_numbers_and_masks_cards():
    payload = {"value": 4.123456789012345, "nested": ["4111 1111 1111 1111", 4111111111111111]}
    record = logging.makeLogRecord({"msg": json.dumps(payload)})
    result = json.loads(_RedactingTextFormatter().format(record))
    assert result["value"] == payload["value"]
    assert result["nested"] == ["***REDACTED***"] * 2
    assert redact_sensitive_value("1234-5678-9012-3456") == "1234-5678-9012-3456"


@pytest.mark.parametrize(
    "secret",
    [
        "sk-ant-example",
        "sk-proj-example",
        "github_pat_example",
        "xoxb-example",
        "AKIAEXAMPLE",
        "eyJheader.payload.signature",
        "user:pass@",
    ],
)
def test_redact_embedded_credentials(secret):
    assert secret not in redact_sensitive_value(f"https://{secret}example.org")


def test_tenant_storage_and_governance(tmp_path):
    one = ModelRegistry.for_tenant("a-b", tmp_path)
    two = ModelRegistry.for_tenant("a_b", tmp_path)
    model = DummyRegressor().fit([[1], [2]], [0, 1])
    with pytest.raises(SecurityError):
        one.register_model(model, "demo", principal=Principal(subject="alice", tenant_id="a_b"))
    with pytest.raises(MLOpsError, match="documented"):
        one.register_model(model, "demo", fairness_passed=False, override_reason="x")
    one.register_model(model, "demo")
    assert len(one.list_versions()) == 1
    assert two.list_versions() == []
    assert one.artifact_dir != two.artifact_dir


def test_concurrent_batches_pin_one_model_and_account_for_all_chunks(tmp_path):
    engine = ModelServingEngine(ModelRegistry.for_tenant("test", tmp_path))

    def model(value):
        stub = Mock(feature_names_=["x"], _cat_columns_=[])
        stub.predict.side_effect = lambda df: np.full(len(df), value)
        return stub

    engine.deploy_model("demo", model(0), canary_model=model(1), canary_traffic_ratio=0.5)

    def predict(_):
        return engine.predict_batch("demo", pd.DataFrame({"x": range(20)}), batch_size=2)["prediction"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(predict, range(20)))
    assert all(series.nunique() == 1 for series in results)
    assert {series.iloc[0] for series in results} == {0, 1}
    assert engine.list_endpoints()[0]["requests"] == 200


def test_provider_failure_never_replays_locally(monkeypatch):
    agent = OmniForgeCopilotAgent(provider="ollama")
    monkeypatch.setattr(agent, "_call_llm_provider", Mock(side_effect=TimeoutError))
    planner = Mock()
    monkeypatch.setattr(agent, "_chat_local_planner", planner)
    with pytest.raises(CopilotError, match="provider failed"):
        agent.chat("profile")
    planner.assert_not_called()


def test_custom_provider_targets_preserve_local_ollama_and_pin_remote_tls(monkeypatch):
    from omniforge.copilot.agent import _provider_target

    assert _provider_target("http://localhost:11434/api/chat", local=True)[0].host == "127.0.0.1"
    with pytest.raises(SecurityError):
        _provider_target("http://localhost:11434/api/chat", local=False)
    with pytest.raises(SecurityError):
        _provider_target("https://127.0.0.1/chat", local=False)
    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("8.8.8.8", 443))])
    url, headers, extensions = _provider_target("https://provider.example/chat", local=False)
    assert url.host == "8.8.8.8"
    assert headers["Host"] == extensions["sni_hostname"] == "provider.example"
