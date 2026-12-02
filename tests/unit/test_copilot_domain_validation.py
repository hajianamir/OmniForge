"""Domain validation and study summaries should report measured rules and coverage."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.copilot import OmniForgeCopilotAgent
from omniforge.data.validation import ValidationRule
from omniforge.domains.finance import FinanceDomainPlugin
from omniforge.domains.plugin_sdk import DomainMetadata, DomainPluginRegistry, default_domain_registry


def test_finance_registered_rules_report_observed_and_missing_rows() -> None:
    frame = pd.DataFrame({
        "income": [100, -10, None, "malformed", np.inf],
        "credit_score": [700, 690, 200, "760", 720],
    }, index=list("abcde"))
    plugin = default_domain_registry.get("finance")
    evidence = plugin.validate_rules(frame)
    assert evidence.status == "failed"
    assert (evidence.registered_rules, evidence.tested_rules, evidence.passed_rules, evidence.failed_rules) == (2, 2, 0, 2)
    income, credit = evidence.rules
    assert income.rule_id == f"finance:{plugin.metadata.version}:income_positive"
    assert (income.tested_rows, income.skipped_rows, income.failed_rows) == (2, 3, 1)
    assert (credit.tested_rows, credit.skipped_rows, credit.failed_rows) == (5, 0, 1)
    assert "malformed" not in evidence.model_dump_json()
    assert "sample_failing_indices" not in evidence.model_dump_json()

    partial = plugin.validate_rules(pd.DataFrame({"income": [200, None, 750]}))
    assert partial.status == "partial"
    assert (partial.tested_rules, partial.passed_rules, partial.failed_rules, partial.skipped_rules) == (1, 1, 0, 1)
    assert partial.rules[1].reason == "required_columns_unavailable"
    absent = plugin.validate_rules(pd.DataFrame({"income": [np.inf, "bad", None]}))
    assert absent.status == "not_evaluated"
    assert (absent.tested_rules, absent.skipped_rules) == (0, 2)


def test_external_registry_plugin_uses_validation_contract() -> None:
    class UnitsPlugin(FinanceDomainPlugin):
        metadata = DomainMetadata(name="units", display_name="Units", description="Controlled fixture", version="2.1.0")

        def get_validation_rules(self) -> list[ValidationRule]:
            return [
                ValidationRule(name="label", rule_type="in_set", column="unit", params={"values": ["kg", "m"]}),
                ValidationRule(name="required", rule_type="column_exists", column="instrument"),
            ]

    registry = DomainPluginRegistry()
    registry.register(UnitsPlugin())
    result = registry.get("UNITS").validate_rules(pd.DataFrame({"unit": ["kg", None, "wrong"]}))
    assert result.status == "failed"
    assert result.domain_version == "2.1.0"
    assert result.rules[0].rule_id == "units:2.1.0:label"
    assert (result.rules[0].tested_rows, result.rules[0].skipped_rows, result.rules[0].failed_rows) == (2, 1, 1)
    assert result.rules[1].status == "failed" and result.rules[1].failed_rows is None
    assert default_domain_registry.get("agriculture").validate_rules(pd.DataFrame({"other": [1]})).status == "no_rules"


def test_sdk_planner_uses_explicit_domain_and_returns_aggregate_summary() -> None:
    agent = OmniForgeCopilotAgent()
    no_data = agent.chat("Summarize my active dataset")
    assert not no_data.tools_executed
    assert "No dataset is loaded" in no_data.reply

    agent.load_dataframe(pd.DataFrame({"income": [100.0, 200], "credit_score": [700, 725]}), name="loans")
    direct = agent.tools.invoke("domain_validate", {"dataset_name": "loans", "domain": "finance"})
    assert direct["status"] == "passed"
    assert direct["passed_rules"] == 2
    assert direct["compliance_frameworks"]
    validation = agent.chat('Validate domain "Finance"')
    assert validation.tools_executed[0]["arguments"] == {"domain": "finance"}
    assert validation.tools_executed[0]["result"] == direct
    assert "2 passed" in validation.reply and "0 failed" in validation.reply
    unknown = agent.chat("Validate domain invalid")
    assert not unknown.tools_executed and "Choose a registered domain" in unknown.reply

    summary = agent.chat("Summarize my active dataset")
    assert summary.tools_executed[0]["tool"] == "summarize_dataset"
    assert summary.tools_executed[0]["result"] == {
        "dataset": "loans", "rows": 2, "columns": 2, "numeric_columns": 2, "missing_cells": 0,
    }


def test_workbench_natural_language_uses_current_study_scope() -> None:
    sid = uuid4().hex
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": sid}) as client:
        response = client.post("/api/workbench/s01/upload", files={
            "file": ("loans.csv", "income,credit_score,segment\n100,650,a\n-10,250,b\n200,,b\n", "text/csv"),
        })
        assert response.status_code == 200, response.text
        response = client.post("/api/workbench/exclusions", json={"excluded_columns": ["income"]})
        assert response.status_code == 200, response.text

        response = client.post("/api/workbench/s13/chat", json={"message": "Summarize my active dataset"})
        assert response.status_code == 200, response.text
        summary = response.json()
        assert summary["provider_used"] == "local_deterministic_planner"
        assert summary["tool_calls"][0]["result"] == {
            "dataset": "loans", "rows": 3, "columns": 2, "numeric_columns": 1, "missing_cells": 1,
        }

        response = client.post("/api/workbench/s13/chat", json={"message": "Validate domain finance"})
        assert response.status_code == 200, response.text
        payload = response.json()
        tool = payload["tool_calls"][0]["result"]
        assert tool["status"] == "failed"
        assert (tool["rows"], tool["tested_rules"], tool["failed_rules"], tool["skipped_rules"]) == (3, 1, 1, 1)
        rules = {rule["rule_name"]: rule for rule in tool["rules"]}
        assert rules["income_positive"]["status"] == "skipped"
        assert rules["credit_score_bounds"]["tested_rows"] == 2
        assert rules["credit_score_bounds"]["failed_rows"] == 1
        assert payload["history"][-1]["text"] == payload["reply"]
