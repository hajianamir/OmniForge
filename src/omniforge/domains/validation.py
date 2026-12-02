"""Run declared industry expectations with explicit row and rule coverage."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from omniforge.core.exceptions import DataValidationError, DomainPluginError
from omniforge.core.types import ValidationSeverity
from omniforge.data.validation import _BUILTIN_EXPECTATION_TYPES, DataValidator, ValidationRule

_NUMERIC_ROWS = frozenset({"expect_column_values_to_be_between", "expect_column_distribution_ks_test"})
_NON_NULL_ROWS = frozenset({
    "expect_column_values_to_be_unique", "expect_column_values_to_be_in_set",
    "expect_column_values_to_match_regex", "expect_column_values_to_be_increasing",
    "expect_column_pair_values_a_to_be_greater_than_b",
})
_ROW_OUTCOMES = frozenset({
    "expect_column_values_to_not_be_null", "expect_column_null_ratio_to_be_below",
    "expect_column_values_to_be_between", "expect_column_values_to_be_unique",
    "expect_column_values_to_be_in_set", "expect_column_values_to_match_regex",
    "expect_column_pair_values_a_to_be_greater_than_b",
})


class DomainRuleEvidence(BaseModel):
    rule_id: str
    rule_name: str
    expectation: str
    status: Literal["passed", "failed", "skipped"]
    severity: ValidationSeverity
    columns: list[str]
    tested_rows: int
    skipped_rows: int
    failed_rows: int | None = None
    reason: str | None = None


class DomainValidationEvidence(BaseModel):
    domain: str
    domain_version: str
    compliance_frameworks: list[str]
    status: Literal["no_rules", "not_evaluated", "partial", "passed", "failed"]
    rows: int
    registered_rules: int
    tested_rules: int
    passed_rules: int
    failed_rules: int
    skipped_rules: int
    rules: list[DomainRuleEvidence]


def _validate_rule(frame: pd.DataFrame, rule: ValidationRule, suite: str) -> DomainRuleEvidence:
    rule_id = f"{suite}:{rule.name}"

    def skipped(expectation: str, columns: list[str], reason: str) -> DomainRuleEvidence:
        return DomainRuleEvidence(
            rule_id=rule_id, rule_name=rule.name, expectation=expectation, status="skipped",
            severity=rule.severity, columns=columns, tested_rows=0, skipped_rows=len(frame), reason=reason,
        )

    try:
        expectation = rule.to_expectation()
    except (DataValidationError, TypeError, ValueError):
        return skipped(rule.rule_type, [rule.column] if rule.column else [], "invalid_rule_definition")
    kind, column = expectation.expectation_type, expectation.column
    columns = [column] if column is not None else []
    pair = kind == "expect_column_pair_values_a_to_be_greater_than_b"
    if pair:
        columns.append(str(expectation.kwargs.get("column_b", "")))
    if kind not in _BUILTIN_EXPECTATION_TYPES:
        return skipped(kind, columns, "validator_unavailable")
    if kind != "expect_column_to_exist" and any(name not in frame.columns for name in columns):
        return skipped(kind, columns, "required_columns_unavailable")
    if (kind in _NUMERIC_ROWS or kind in _NON_NULL_ROWS) and column is None:
        return skipped(kind, columns, "invalid_rule_definition")

    eligible = frame
    if kind in _NUMERIC_ROWS and column is not None:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if pd.api.types.is_complex_dtype(numeric.dtype):
            return skipped(kind, columns, "no_eligible_observations")
        finite = np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))
        eligible = frame.loc[finite]
    elif kind in _NON_NULL_ROWS:
        eligible = frame.loc[frame[columns].notna().all(axis=1)]
    if (kind in _NUMERIC_ROWS or kind in _NON_NULL_ROWS) and (
        eligible.empty or (kind == "expect_column_values_to_be_increasing" and len(eligible) < 2)
    ):
        return skipped(kind, columns, "no_eligible_observations")

    try:
        result = DataValidator([expectation], suite_name=suite).validate(eligible.reset_index(drop=True)).results[0]
    except (DataValidationError, TypeError, ValueError, OverflowError):
        return skipped(kind, columns, "rule_evaluation_unavailable")
    return DomainRuleEvidence(
        rule_id=rule_id, rule_name=rule.name, expectation=kind,
        status="passed" if result.passed else "failed",
        severity=result.severity, columns=columns, tested_rows=len(eligible), skipped_rows=len(frame) - len(eligible),
        failed_rows=result.unexpected_count if kind in _ROW_OUTCOMES else None,
    )


def validate_domain_rules(
    frame: pd.DataFrame,
    *,
    domain: str,
    version: str,
    frameworks: list[str],
    rules: list[ValidationRule],
) -> DomainValidationEvidence:
    """Execute regular domain rules without emitting raw observations or record IDs."""
    if not frame.columns.is_unique:
        raise DomainPluginError("Domain validation requires unique dataset column names.")
    if len({rule.name for rule in rules}) != len(rules):
        raise DomainPluginError("Domain validation rule names must be unique.")
    results = [_validate_rule(frame, rule, f"{domain}:{version}") for rule in rules]
    passed = sum(item.status == "passed" for item in results)
    failed = sum(item.status == "failed" for item in results)
    tested = passed + failed
    skipped = len(results) - tested
    status: Literal["no_rules", "not_evaluated", "partial", "passed", "failed"]
    if not results:
        status = "no_rules"
    elif not tested:
        status = "not_evaluated"
    elif failed:
        status = "failed"
    elif skipped or any(item.skipped_rows for item in results):
        status = "partial"
    else:
        status = "passed"
    return DomainValidationEvidence(
        domain=domain, domain_version=version, compliance_frameworks=frameworks,
        status=status, rows=len(frame), registered_rules=len(results), tested_rules=tested,
        passed_rules=passed, failed_rules=failed, skipped_rules=skipped, rules=results,
    )
