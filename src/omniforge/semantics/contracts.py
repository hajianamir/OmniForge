"""Enforceable data contracts and an explicit schema-compatibility matrix.

Two distinct questions are answered here, and they must not be conflated:

1. **Is the data valid under a contract now?** :func:`enforce_contract` evaluates a
   :class:`DataContract`, returning hard errors separately from warnings and refusing to
   pass when any hard error fires.
2. **Is this schema change compatible with that contract?** :func:`evaluate_schema_change`
   classifies each change against a declared matrix and returns one verdict per change plus
   an overall verdict. Compatibility is a *contract-relative* property: dropping an optional
   column is non-breaking for one contract and breaking for another, so the verdict is always
   computed against a named contract, never asserted globally.

The compatibility matrix is data, not prose: :data:`DEFAULT_COMPATIBILITY_MATRIX` maps each
:class:`SchemaChangeKind` to a verdict per *column role* (required, optional, or
contract-free). That table is what the tests assert against, and what a reviewer can diff.

Not provided: automatic migration, backfills, or a guarantee that a "compatible" verdict
means downstream *semantics* are unchanged. Widening a numeric column to float is compatible
with a contract and can still change a metric's rounding; the matrix covers structural
compatibility and column constraints only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import pandas as pd

from omniforge.core.exceptions import DataValidationError, OmniForgeError
from omniforge.core.logging import get_logger
from omniforge.data.validation import DataContract

logger = get_logger(__name__)


class ContractViolationError(OmniForgeError):
    """Raised when data fails a contract's hard requirements."""

    default_error_code = "OmniForge-CONTRACT-001"


class SchemaChangeKind(StrEnum):
    """Kinds of schema change the matrix classifies."""

    COLUMN_ADDED = "column_added"
    COLUMN_DROPPED = "column_dropped"
    DTYPE_NARROWED = "dtype_narrowed"
    DTYPE_WIDENED = "dtype_widened"
    DTYPE_CHANGED = "dtype_changed"
    NULLABILITY_LOOSENED = "nullability_loosened"
    NULLABILITY_TIGHTENED = "nullability_tightened"
    UNIQUENESS_ADDED = "uniqueness_added"
    UNIQUENESS_REMOVED = "uniqueness_removed"
    RANGE_NARROWED = "range_narrowed"
    RANGE_LOOSENED = "range_loosened"
    CATEGORY_ADDED = "category_added"
    CATEGORY_REMOVED = "category_removed"


class CompatibilityVerdict(StrEnum):
    """Verdict for one schema change against one contract."""

    BREAKING = "breaking"
    NON_BREAKING = "non_breaking"
    #: Needs a human decision; the matrix refuses to guess.
    REQUIRES_REVIEW = "requires_review"


class ColumnRole(StrEnum):
    """How a contract treats the affected column, which changes the verdict."""

    REQUIRED = "required"
    OPTIONAL = "optional"
    UNDECLARED = "undeclared"


#: The compatibility matrix, as data. Rows are change kinds, columns are column roles.
DEFAULT_COMPATIBILITY_MATRIX: Mapping[SchemaChangeKind, Mapping[ColumnRole, CompatibilityVerdict]] = {
    SchemaChangeKind.COLUMN_ADDED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.BREAKING,        # contract requires a column the data lacks
        ColumnRole.OPTIONAL: CompatibilityVerdict.NON_BREAKING,    # optional column may appear
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,  # extra columns are tolerated when allowed
    },
    SchemaChangeKind.COLUMN_DROPPED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.BREAKING,
        ColumnRole.OPTIONAL: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.DTYPE_WIDENED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.OPTIONAL: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.DTYPE_NARROWED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.BREAKING,
        ColumnRole.OPTIONAL: CompatibilityVerdict.BREAKING,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.DTYPE_CHANGED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.BREAKING,
        ColumnRole.OPTIONAL: CompatibilityVerdict.REQUIRES_REVIEW,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.NULLABILITY_LOOSENED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.BREAKING,
        ColumnRole.OPTIONAL: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.NULLABILITY_TIGHTENED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.OPTIONAL: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.UNIQUENESS_ADDED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.REQUIRES_REVIEW,
        ColumnRole.OPTIONAL: CompatibilityVerdict.REQUIRES_REVIEW,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.UNIQUENESS_REMOVED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.BREAKING,        # a required unique key is no longer enforced
        ColumnRole.OPTIONAL: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.RANGE_NARROWED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.BREAKING,
        ColumnRole.OPTIONAL: CompatibilityVerdict.REQUIRES_REVIEW,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.RANGE_LOOSENED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.OPTIONAL: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.CATEGORY_ADDED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.REQUIRES_REVIEW,
        ColumnRole.OPTIONAL: CompatibilityVerdict.NON_BREAKING,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
    SchemaChangeKind.CATEGORY_REMOVED: {
        ColumnRole.REQUIRED: CompatibilityVerdict.BREAKING,
        ColumnRole.OPTIONAL: CompatibilityVerdict.REQUIRES_REVIEW,
        ColumnRole.UNDECLARED: CompatibilityVerdict.NON_BREAKING,
    },
}


@dataclass(frozen=True, slots=True)
class CompatibilityMatrix:
    """A declared table of verdicts. Validated so a missing cell cannot silently pass."""

    table: Mapping[SchemaChangeKind, Mapping[ColumnRole, CompatibilityVerdict]]

    def __post_init__(self) -> None:
        missing: list[str] = []
        for kind in SchemaChangeKind:
            row = self.table.get(kind)
            if row is None:
                missing.append(f"{kind.value}:<row>")
                continue
            for role in ColumnRole:
                if role not in row:
                    missing.append(f"{kind.value}:{role.value}")
        if missing:
            raise DataValidationError(
                "The compatibility matrix is incomplete.",
                suggestions=["Every change kind must declare a verdict for every column role."],
                context={"missing_cells": missing},
            )

    def verdict(self, kind: SchemaChangeKind, role: ColumnRole) -> CompatibilityVerdict:
        return self.table[kind][role]

    @classmethod
    def default(cls) -> CompatibilityMatrix:
        return cls(table=DEFAULT_COMPATIBILITY_MATRIX)

    def digest(self) -> str:
        payload = {
            kind.value: {role.value: self.table[kind][role].value for role in ColumnRole}
            for kind in SchemaChangeKind
        }
        return hashlib.sha256(
            b"omniforge-compat-matrix-v1|" + json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True, slots=True)
class SchemaChange:
    """One proposed change to a column, relative to the contract's expectation."""

    kind: SchemaChangeKind
    column: str
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.kind, SchemaChangeKind):
            raise DataValidationError("SchemaChange.kind must be a SchemaChangeKind.")
        if not isinstance(self.column, str) or not self.column.strip():
            raise DataValidationError("SchemaChange.column must be a non-empty column name.")


def column_role(contract: DataContract, column: str) -> ColumnRole:
    """Resolve how ``contract`` treats ``column``.

    Reuses :class:`omniforge.data.validation.DataContract` unchanged so there is exactly one
    contract model in the codebase; this module adds compatibility analysis on top of it.
    """
    for spec in contract.columns:
        if spec.name == column:
            return ColumnRole.REQUIRED if spec.required else ColumnRole.OPTIONAL
    return ColumnRole.UNDECLARED


def contract_digest(contract: DataContract) -> str:
    """Content digest over the contract's *semantics*, not its declaration order.

    Columns are sorted by name so a reordered declaration is the same contract.
    """
    if not isinstance(contract, DataContract):
        raise DataValidationError("contract_digest expects a DataContract.")
    payload = {
        "name": contract.name,
        "allow_extra_columns": contract.allow_extra_columns,
        "columns": [
            {
                "name": spec.name,
                "required": spec.required,
                "dtype": spec.dtype,
                "unique": spec.unique,
                "max_missing_ratio": spec.max_missing_ratio,
                "min_value": None if spec.min_value is None else repr(spec.min_value),
                "max_value": None if spec.max_value is None else repr(spec.max_value),
                "allowed_values": None
                if spec.allowed_values is None
                else sorted(str(value) for value in spec.allowed_values),
            }
            for spec in sorted(contract.columns, key=lambda spec: spec.name)
        ],
    }
    return hashlib.sha256(
        b"omniforge-contract-v1|" + json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ContractEnforcement:
    """Result of enforcing a contract against a frame.

    ``passed`` is true only when there are no hard errors; ``warnings`` never block.
    """

    contract: str
    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    rows: int
    digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "rows": self.rows,
            "digest": self.digest,
        }


def register_contract(contract: DataContract) -> DataContract:
    """Validate a contract is internally coherent and record its digest.

    Structural validation happens in the model; this adds the checks the matrix depends on
    (a resolvable role for every column) and logs the digest used by lineage.
    """
    if not isinstance(contract, DataContract):
        raise DataValidationError("register_contract expects a DataContract.")
    if not contract.name or not contract.name.strip():
        raise DataValidationError("A data contract needs a non-empty name.")
    names = [spec.name for spec in contract.columns]
    if len(set(names)) != len(names):
        raise DataValidationError(
            "A data contract may not declare the same column twice.",
            context={"columns": names},
        )
    if any(not name for name in names):
        raise DataValidationError("Every contract column needs a name.")
    digest = contract_digest(contract)
    logger.info("contract_registered", contract=contract.name, digest=digest, columns=len(contract.columns))
    return contract


def enforce_contract(frame: pd.DataFrame, contract: DataContract, *, strict: bool = True) -> ContractEnforcement:
    """Evaluate ``contract`` against ``frame`` and separate hard errors from warnings.

    Args:
        frame: Data to validate.
        contract: A :class:`omniforge.data.validation.DataContract`.
        strict: When true (default) a hard error raises :class:`ContractViolationError`
            after the complete report is built; when false the report is returned with
            ``passed=False`` so a caller can inspect every violation at once.

    This composes :meth:`DataContract.validate_dataframe` rather than reimplementing it, and
    adds only the semantics that model deliberately leaves soft:

    * a required column that is *entirely* null is a hard error (it satisfies no downstream
      contract), and
    * an extra column is a hard error when ``allow_extra_columns`` is false (the base model
      reports it as a warning).
    """
    if not isinstance(frame, pd.DataFrame):
        raise DataValidationError("enforce_contract expects a pandas DataFrame.")
    if not isinstance(contract, DataContract):
        raise DataValidationError("enforce_contract expects a DataContract.")
    base = contract.validate_dataframe(frame)
    errors = list(base["errors"])
    warnings = list(base["warnings"])

    if not contract.allow_extra_columns:
        declared = {spec.name for spec in contract.columns}
        unexpected = sorted(str(name) for name in frame.columns if str(name) not in declared)
        if unexpected:
            message = f"Unexpected columns are not allowed by this contract: {unexpected}."
            errors.append(message)
            warnings = [warning for warning in warnings if "Unexpected extra columns" not in warning]

    for spec in contract.columns:
        if not spec.required or spec.name not in frame.columns or len(frame) == 0:
            continue
        series = frame[spec.name]
        if len(series) and bool(series.isna().all()):
            errors.append(f"Required column '{spec.name}' is entirely null.")

    report = ContractEnforcement(
        contract=contract.name,
        passed=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        rows=int(len(frame)),
        digest=contract_digest(contract),
    )
    if strict and not report.passed:
        raise ContractViolationError(
            f"Data violates contract {contract.name!r}.",
            suggestions=["Fix the source data, or register a contract version that permits the change."],
            context={"contract": contract.name, "errors": list(report.errors), "rows": report.rows},
        )
    return report


@dataclass(frozen=True, slots=True)
class ChangeVerdict:
    """Verdict for one change against one contract."""

    change: SchemaChange
    role: ColumnRole
    verdict: CompatibilityVerdict
    rationale: str


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    """Overall compatibility verdict for a set of changes against one contract."""

    contract: str
    contract_digest: str
    matrix_digest: str
    verdicts: tuple[ChangeVerdict, ...]

    @property
    def overall(self) -> CompatibilityVerdict:
        values = {verdict.verdict for verdict in self.verdicts}
        if CompatibilityVerdict.BREAKING in values:
            return CompatibilityVerdict.BREAKING
        if CompatibilityVerdict.REQUIRES_REVIEW in values:
            return CompatibilityVerdict.REQUIRES_REVIEW
        return CompatibilityVerdict.NON_BREAKING

    @property
    def is_compatible(self) -> bool:
        return self.overall is CompatibilityVerdict.NON_BREAKING

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "contract_digest": self.contract_digest,
            "matrix_digest": self.matrix_digest,
            "overall": self.overall.value,
            "is_compatible": self.is_compatible,
            "verdicts": [
                {
                    "kind": verdict.change.kind.value,
                    "column": verdict.change.column,
                    "role": verdict.role.value,
                    "verdict": verdict.verdict.value,
                    "detail": verdict.change.detail,
                    "rationale": verdict.rationale,
                }
                for verdict in self.verdicts
            ],
        }


_MATRIX_RATIONALE: Mapping[tuple[SchemaChangeKind, ColumnRole], str] = {
    (SchemaChangeKind.COLUMN_ADDED, ColumnRole.REQUIRED): "the contract requires this column and the data does not have it",
    (SchemaChangeKind.COLUMN_ADDED, ColumnRole.OPTIONAL): "an optional column is present, which the contract permits",
    (SchemaChangeKind.COLUMN_ADDED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.COLUMN_DROPPED, ColumnRole.REQUIRED): "a required column disappeared",
    (SchemaChangeKind.COLUMN_DROPPED, ColumnRole.OPTIONAL): "an optional column disappeared",
    (SchemaChangeKind.COLUMN_DROPPED, ColumnRole.UNDECLARED): "an undeclared column disappeared",
    (SchemaChangeKind.DTYPE_WIDENED, ColumnRole.REQUIRED): "widening retains the declared value domain",
    (SchemaChangeKind.DTYPE_WIDENED, ColumnRole.OPTIONAL): "widening retains the declared value domain",
    (SchemaChangeKind.DTYPE_WIDENED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.DTYPE_NARROWED, ColumnRole.REQUIRED): "narrowing can truncate values the contract allows",
    (SchemaChangeKind.DTYPE_NARROWED, ColumnRole.OPTIONAL): "narrowing can truncate values the contract allows",
    (SchemaChangeKind.DTYPE_NARROWED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.DTYPE_CHANGED, ColumnRole.REQUIRED): "a required column changed kind",
    (SchemaChangeKind.DTYPE_CHANGED, ColumnRole.OPTIONAL): "an optional column changed kind and needs a decision",
    (SchemaChangeKind.DTYPE_CHANGED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.NULLABILITY_LOOSENED, ColumnRole.REQUIRED): "a required column may now be null",
    (SchemaChangeKind.NULLABILITY_LOOSENED, ColumnRole.OPTIONAL): "an optional column may be null",
    (SchemaChangeKind.NULLABILITY_LOOSENED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.NULLABILITY_TIGHTENED, ColumnRole.REQUIRED): "fewer nulls cannot violate the contract",
    (SchemaChangeKind.NULLABILITY_TIGHTENED, ColumnRole.OPTIONAL): "fewer nulls cannot violate the contract",
    (SchemaChangeKind.NULLABILITY_TIGHTENED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.UNIQUENESS_ADDED, ColumnRole.REQUIRED): "a new uniqueness rule needs a data review",
    (SchemaChangeKind.UNIQUENESS_ADDED, ColumnRole.OPTIONAL): "a new uniqueness rule needs a data review",
    (SchemaChangeKind.UNIQUENESS_ADDED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.UNIQUENESS_REMOVED, ColumnRole.REQUIRED): "a required unique key is no longer enforced",
    (SchemaChangeKind.UNIQUENESS_REMOVED, ColumnRole.OPTIONAL): "an optional unique key is no longer enforced",
    (SchemaChangeKind.UNIQUENESS_REMOVED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.RANGE_NARROWED, ColumnRole.REQUIRED): "narrowing the allowed range rejects previously valid data",
    (SchemaChangeKind.RANGE_NARROWED, ColumnRole.OPTIONAL): "narrowing an optional range needs a data review",
    (SchemaChangeKind.RANGE_NARROWED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.RANGE_LOOSENED, ColumnRole.REQUIRED): "loosening the range admits more values the contract already permits",
    (SchemaChangeKind.RANGE_LOOSENED, ColumnRole.OPTIONAL): "loosening an optional range is permitted",
    (SchemaChangeKind.RANGE_LOOSENED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.CATEGORY_ADDED, ColumnRole.REQUIRED): "a new category in a required column needs a data review",
    (SchemaChangeKind.CATEGORY_ADDED, ColumnRole.OPTIONAL): "an optional column gained a category",
    (SchemaChangeKind.CATEGORY_ADDED, ColumnRole.UNDECLARED): "the column is outside the contract",
    (SchemaChangeKind.CATEGORY_REMOVED, ColumnRole.REQUIRED): "a category required downstream disappeared",
    (SchemaChangeKind.CATEGORY_REMOVED, ColumnRole.OPTIONAL): "an optional category disappeared and needs a decision",
    (SchemaChangeKind.CATEGORY_REMOVED, ColumnRole.UNDECLARED): "the column is outside the contract",
}


def evaluate_schema_change(
    contract: DataContract,
    changes: Sequence[SchemaChange],
    *,
    matrix: CompatibilityMatrix | None = None,
) -> CompatibilityReport:
    """Classify each change against ``contract`` using the compatibility matrix.

    An extra column is judged ``BREAKING`` when the contract sets
    ``allow_extra_columns=False``; otherwise the matrix's undeclared row applies.
    """
    if not isinstance(contract, DataContract):
        raise DataValidationError("evaluate_schema_change expects a DataContract.")
    table = matrix or CompatibilityMatrix.default()
    verdicts: list[ChangeVerdict] = []
    for change in changes:
        if not isinstance(change, SchemaChange):
            raise DataValidationError("Every entry in changes must be a SchemaChange.")
        role = column_role(contract, change.column)
        if change.kind is SchemaChangeKind.COLUMN_ADDED and not contract.allow_extra_columns and role is ColumnRole.UNDECLARED:
            verdicts.append(
                ChangeVerdict(
                    change=change,
                    role=role,
                    verdict=CompatibilityVerdict.BREAKING,
                    rationale="the contract forbids columns outside its declaration",
                )
            )
            continue
        verdict = table.verdict(change.kind, role)
        rationale = _MATRIX_RATIONALE.get((change.kind, role), "the declared matrix has no rationale for this cell")
        verdicts.append(ChangeVerdict(change=change, role=role, verdict=verdict, rationale=rationale))
    return CompatibilityReport(
        contract=contract.name,
        contract_digest=contract_digest(contract),
        matrix_digest=table.digest(),
        verdicts=tuple(verdicts),
    )
