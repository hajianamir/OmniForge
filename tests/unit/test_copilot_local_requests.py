"""Offline chat intent must not infer permission to change data or train models."""
from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from omniforge.copilot.agent import OmniForgeCopilotAgent
from omniforge.core.exceptions import CopilotError


@pytest.mark.parametrize("message", [
    "What is AutoML?", "Explain AutoML", "Do not clean my data", "Don't train AutoML target=price",
    "Never run forecast target=price", "Predict price", "Can you clean my data?",
    "Run AutoML target=price and clean my data", "Summarize my dataset then train a model",
    "Run AutoML", "Run AutoML target=missing", "Run forecast", "Run forecast target=missing",
    "Explain model target=price", "Audit fairness target=price",
    "If quality is bad, clean data", "Show me how to train AutoML target=price",
])
def test_ambiguous_or_informational_requests_never_invoke_tools(
    monkeypatch: pytest.MonkeyPatch, message: str,
) -> None:
    agent = OmniForgeCopilotAgent()
    agent.load_dataframe(pd.DataFrame({"x": [1, 2, 3], "price": [2, 4, 6]}))
    allowed = [tool["name"] for tool in agent.tools.list_tools()]

    def unexpected(*args: Any, **kwargs: Any) -> dict[str, Any]:
        pytest.fail("A non-action request invoked a tool")

    monkeypatch.setattr(agent.tools, "invoke", unexpected)
    result = agent.chat(message, allowed_tools=allowed)
    assert result.tools_executed == []
    assert result.reply


@pytest.mark.parametrize("target", ["price", "clean", "sale price"])
def test_training_uses_explicit_target_and_never_routes_by_column_name(
    monkeypatch: pytest.MonkeyPatch, target: str,
) -> None:
    agent = OmniForgeCopilotAgent()
    agent.load_dataframe(pd.DataFrame({"x": [1, 2, 3], target: [2, 4, 6]}))
    calls: list[tuple[str, dict[str, Any]]] = []

    def train(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        calls.append((name, arguments))
        return {"task_type": "regression", "best_algorithm": "ridge", "primary_metric": "rmse",
                "best_score": 1, "carbon_g_co2eq": None}

    monkeypatch.setattr(agent.tools, "invoke", train)
    response = agent.chat(f'Run AutoML target="{target}"', allowed_tools=["train_automl"])
    assert calls == [("train_automl", {"target_column": target, "time_budget_seconds": 25.0})]
    assert "unavailable" in response.reply


def test_explicit_training_still_requires_tool_grant() -> None:
    agent = OmniForgeCopilotAgent()
    agent.load_dataframe(pd.DataFrame({"price": [1, 2, 3]}))
    with pytest.raises(CopilotError, match="not permitted"):
        agent.chat("Run AutoML target=price")


def test_status_question_is_read_only_and_reports_existing_context() -> None:
    agent = OmniForgeCopilotAgent()
    agent.load_dataframe(pd.DataFrame({"x": [1, 2, 3]}))
    response = agent.chat("What is the status of my model?")
    assert [item["tool"] for item in response.tools_executed] == ["workspace_status"]
    assert "0 trained model" in response.reply


def test_correlation_request_runs_eda_not_training(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = OmniForgeCopilotAgent()
    agent.load_dataframe(pd.DataFrame({"x": [1, 2, 3]}))
    calls = []

    def eda(name: str, arguments: dict[str, Any]) -> dict[str, str]:
        calls.append(name)
        return {"narrative": "EDA results"}

    monkeypatch.setattr(agent.tools, "invoke", eda)
    response = agent.chat("Show correlations")
    assert calls == ["run_eda"]
    assert response.reply == "EDA results"
