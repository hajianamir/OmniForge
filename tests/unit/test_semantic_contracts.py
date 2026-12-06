"""Contract enforcement and the schema-compatibility matrix.

Every cell of the matrix is asserted here, so an accidental edit to a verdict fails a test
rather than shipping a silent compatibility change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omniforge.core.exceptions import DataValidationError
from omniforge.data.validation import ColumnContract, DataContract
from omniforge.semantics.contracts import (
    DEFAULT_COMPATIBILITY_MATRIX,
    ColumnRole,
    CompatibilityMatrix,
    CompatibilityVerdict,
    ContractViolationError,
    SchemaChange,
    SchemaChangeKind,
    contract_digest,
    enforce_contract,
    evaluate_schema_change,
    register_contract,
)


def _contract(*, allow_extra: bool = True) -> DataContract:
    return DataContract(
        name="orders",
        columns=[
            ColumnContract(name="order_id", required=True, dtype="numeric", unique=True),
            ColumnContract(name="amount", required=True, dtype="numeric", min_value=0.0, max_value=10_000.0),
            ColumnContract(name="status", required=True, dtype="string", allowed_values=["new", "paid"]),
            ColumnContract(name="note", required=False, dtype="string", max_missing_ratio=1.0),
        ],
        allow_extra_columns=allow_extra,
    )


def _valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [1.0, 2.0, 3.0],
            "amount": [10.0, 20.0, 30.0],
            "status": ["new", "paid", "new"],
            "note": ["a", None, "c"],
        }
    )


# --------------------------------------------------------------------------------------------
# Enforcement
# --------------------------------------------------------------------------------------------


def test_valid_data_passes_and_records_digest() -> None:
    report = enforce_contract(_valid_frame(), _contract())
    assert report.passed is True
    assert report.errors == ()
    assert report.rows == 3
    assert len(report.digest) == 64
    assert report.to_dict()["passed"] is True


@pytest.mark.parametrize(
    ("mutate", "fragment"),
    [
        (lambda frame: frame.drop(columns=["order_id"]), "Missing required column"),
        (lambda frame: frame.assign(amount=[-1.0, 20.0, 30.0]), "min -1.0 < 0.0"),
        (lambda frame: frame.assign(amount=[1.0, 2.0, 99_999.0]), "max 99999.0 > 10000.0"),
        (lambda frame: frame.assign(status=["new", "paid", "refunded"]), "disallowed values"),
        (lambda frame: frame.assign(order_id=[1.0, 1.0, 3.0]), "uniqueness"),
        (lambda frame: frame.assign(amount=["x", "y", "z"]), "expected numeric dtype"),
        (lambda frame: frame.assign(note=[None, None, None]), None),  # optional all-null is fine
    ],
)
def test_enforcement_findings(mutate, fragment) -> None:
    frame = mutate(_valid_frame())
    if fragment is None:
        # An optional column may be absent or entirely null without failing the contract.
        assert enforce_contract(frame, _contract()).passed is True
        return
    with pytest.raises(ContractViolationError) as excinfo:
        enforce_contract(frame, _contract())
    assert any(fragment in error for error in excinfo.value.context["errors"])


def test_required_column_that_is_entirely_null_is_a_hard_error() -> None:
    frame = _valid_frame().assign(amount=[None, None, None])
    report = enforce_contract(frame, _contract(), strict=False)
    assert report.passed is False
    assert any("entirely null" in error for error in report.errors)


def test_strict_false_returns_every_violation_without_raising() -> None:
    frame = _valid_frame().assign(amount=[-1.0, 2.0, 3.0], status=["new", "paid", "bad"])
    report = enforce_contract(frame, _contract(), strict=False)
    assert report.passed is False
    assert len(report.errors) >= 2


def test_extra_columns_respect_allow_extra_columns() -> None:
    frame = _valid_frame().assign(unexpected=1)
    assert enforce_contract(frame, _contract(allow_extra=True)).passed is True
    report = enforce_contract(frame, _contract(allow_extra=False), strict=False)
    assert report.passed is False
    assert any("Unexpected columns" in error for error in report.errors)


def test_contract_registration_validates_coherence() -> None:
    registered = register_contract(_contract())
    assert registered.name == "orders"
    with pytest.raises(DataValidationError):
        register_contract(
            DataContract(name="dup", columns=[ColumnContract(name="a"), ColumnContract(name="a")])
        )
    with pytest.raises(DataValidationError):
        register_contract(DataContract(name="", columns=[]))
    # The shared model already constrains dtype and missing ratio, so those are rejected there.
    with pytest.raises(ValueError):
        ColumnContract(name="a", dtype="weird")
    with pytest.raises(ValueError):
        ColumnContract(name="a", max_missing_ratio=2.0)


def test_contract_digest_is_stable_and_content_addressed() -> None:
    assert contract_digest(_contract()) == contract_digest(_contract())
    widened = DataContract(
        name="orders",
        columns=[
            ColumnContract(name="order_id", required=True, dtype="numeric", unique=True),
            ColumnContract(name="amount", required=True, dtype="numeric", min_value=0.0, max_value=20_000.0),
            ColumnContract(name="status", required=True, dtype="string", allowed_values=["new", "paid"]),
            ColumnContract(name="note", required=False, dtype="string", max_missing_ratio=1.0),
        ],
        allow_extra_columns=True,
    )
    assert contract_digest(widened) != contract_digest(_contract())


# --------------------------------------------------------------------------------------------
# Compatibility matrix: every cell asserted
# --------------------------------------------------------------------------------------------


def test_matrix_is_complete_and_digest_is_stable() -> None:
    matrix = CompatibilityMatrix.default()
    for kind in SchemaChangeKind:
        for role in ColumnRole:
            assert isinstance(matrix.verdict(kind, role), CompatibilityVerdict)
    assert matrix.digest() == CompatibilityMatrix.default().digest()
    assert len(matrix.digest()) == 64


def test_incomplete_matrix_is_rejected() -> None:
    broken = {kind: dict(row) for kind, row in DEFAULT_COMPATIBILITY_MATRIX.items()}
    del broken[SchemaChangeKind.COLUMN_ADDED][ColumnRole.OPTIONAL]
    with pytest.raises(DataValidationError, match="incomplete"):
        CompatibilityMatrix(table=broken)


EXPECTED_MATRIX = {
    SchemaChangeKind.COLUMN_ADDED: ("breaking", "non_breaking", "non_breaking"),
    SchemaChangeKind.COLUMN_DROPPED: ("breaking", "non_breaking", "non_breaking"),
    SchemaChangeKind.DTYPE_WIDENED: ("non_breaking", "non_breaking", "non_breaking"),
    SchemaChangeKind.DTYPE_NARROWED: ("breaking", "breaking", "non_breaking"),
    SchemaChangeKind.DTYPE_CHANGED: ("breaking", "requires_review", "non_breaking"),
    SchemaChangeKind.NULLABILITY_LOOSENED: ("breaking", "non_breaking", "non_breaking"),
    SchemaChangeKind.NULLABILITY_TIGHTENED: ("non_breaking", "non_breaking", "non_breaking"),
    SchemaChangeKind.UNIQUENESS_ADDED: ("requires_review", "requires_review", "non_breaking"),
    SchemaChangeKind.UNIQUENESS_REMOVED: ("breaking", "non_breaking", "non_breaking"),
    SchemaChangeKind.RANGE_NARROWED: ("breaking", "requires_review", "non_breaking"),
    SchemaChangeKind.RANGE_LOOSENED: ("non_breaking", "non_breaking", "non_breaking"),
    SchemaChangeKind.CATEGORY_ADDED: ("requires_review", "non_breaking", "non_breaking"),
    SchemaChangeKind.CATEGORY_REMOVED: ("breaking", "requires_review", "non_breaking"),
}


def test_every_matrix_cell_matches_the_declared_expectation() -> None:
    produced = {
        kind: (
            DEFAULT_COMPATIBILITY_MATRIX[kind][ColumnRole.REQUIRED].value,
            DEFAULT_COMPATIBILITY_MATRIX[kind][ColumnRole.OPTIONAL].value,
            DEFAULT_COMPATIBILITY_MATRIX[kind][ColumnRole.UNDECLARED].value,
        )
        for kind in SchemaChangeKind
    }
    assert produced == EXPECTED_MATRIX
    assert set(produced) == set(SchemaChangeKind)


# --------------------------------------------------------------------------------------------
# Change evaluation against a named contract
# --------------------------------------------------------------------------------------------


def test_role_resolution_drives_the_verdict() -> None:
    contract = _contract()
    required = evaluate_schema_change(contract, [SchemaChange(SchemaChangeKind.COLUMN_DROPPED, "amount")])
    optional = evaluate_schema_change(contract, [SchemaChange(SchemaChangeKind.COLUMN_DROPPED, "note")])
    undeclared = evaluate_schema_change(contract, [SchemaChange(SchemaChangeKind.COLUMN_DROPPED, "mystery")])
    assert required.overall is CompatibilityVerdict.BREAKING
    assert optional.overall is CompatibilityVerdict.NON_BREAKING
    assert undeclared.overall is CompatibilityVerdict.NON_BREAKING


def test_overall_verdict_escalates_breaking_over_review_and_clean() -> None:
    contract = _contract()
    report = evaluate_schema_change(
        contract,
        [
            SchemaChange(SchemaChangeKind.COLUMN_DROPPED, "note"),           # non-breaking
            SchemaChange(SchemaChangeKind.CATEGORY_ADDED, "status"),          # requires review
        ],
    )
    assert report.overall is CompatibilityVerdict.REQUIRES_REVIEW
    assert report.is_compatible is False
    escalated = evaluate_schema_change(
        contract,
        [
            SchemaChange(SchemaChangeKind.CATEGORY_ADDED, "status"),
            SchemaChange(SchemaChangeKind.COLUMN_DROPPED, "amount"),
        ],
    )
    assert escalated.overall is CompatibilityVerdict.BREAKING


def test_extra_column_is_breaking_when_contract_forbids_it() -> None:
    strict = evaluate_schema_change(
        _contract(allow_extra=False), [SchemaChange(SchemaChangeKind.COLUMN_ADDED, "surprise")]
    )
    lenient = evaluate_schema_change(
        _contract(allow_extra=True), [SchemaChange(SchemaChangeKind.COLUMN_ADDED, "surprise")]
    )
    assert strict.overall is CompatibilityVerdict.BREAKING
    assert "forbids columns" in strict.verdicts[0].rationale
    assert lenient.overall is CompatibilityVerdict.NON_BREAKING


def test_report_is_deterministic_and_carries_both_digests() -> None:
    contract = _contract()
    changes = [SchemaChange(SchemaChangeKind.DTYPE_CHANGED, "note", detail="string -> numeric")]
    first = evaluate_schema_change(contract, changes)
    second = evaluate_schema_change(contract, changes)
    assert first.to_dict() == second.to_dict()
    payload = first.to_dict()
    assert payload["contract_digest"] == contract_digest(contract)
    assert payload["matrix_digest"] == CompatibilityMatrix.default().digest()
    assert payload["verdicts"][0]["rationale"]


def test_invalid_change_objects_are_rejected() -> None:
    with pytest.raises(DataValidationError):
        SchemaChange(kind="column_dropped", column="amount")  # type: ignore[arg-type]
    with pytest.raises(DataValidationError):
        SchemaChange(kind=SchemaChangeKind.COLUMN_DROPPED, column="")
    with pytest.raises(DataValidationError):
        evaluate_schema_change(_contract(), ["not a change"])  # type: ignore[list-item]
    with pytest.raises(DataValidationError):
        evaluate_schema_change("not a contract", [])  # type: ignore[arg-type]


def test_null_handling_is_dtype_aware() -> None:
    """A numeric required column with NaN must not crash the min/max checks."""
    frame = _valid_frame().assign(amount=[np.nan, 2.0, 3.0])
    report = enforce_contract(frame, _contract(), strict=False)
    assert report.passed is True
