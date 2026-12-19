"""k-anonymity by quasi-identifier generalization and small-class suppression.

``k``-anonymity (Sweeney, 2002) bounds the size of every equivalence class of
quasi-identifiers to at least ``k`` rows. It is a **disclosure-risk control**, not a
differential privacy guarantee:

* it is not ``epsilon``-DP for any ``epsilon``; there is no noise and no budget;
* it constrains class *size*, not the adversary's posterior about any individual;
* homogeneous-attribute leakage and background knowledge can still identify a row, and a
  ``k``-anonymous table attacked with more auxiliary information does not stay anonymous.

The implementation below is intentionally narrow and auditable:

* generalization is *hierarchical* -- numeric values are binned by a fixed width, and
  categorical values are mapped to an explicit, caller-provided generalization hierarchy;
* any class that remains smaller than ``k`` after generalization is **suppressed**
  (removed) rather than published, and the number of suppressed rows is reported so the
  disclosure cannot be silent;
* no suppression of a single row in a class of size one, and no truncation of a class:
  a class is kept whole or dropped whole.

This module does not attempt optimal generalization (that is a search problem) and does
not implement ``l``-diversity, ``t``-closeness, or differential privacy. Callers that need
a formal privacy guarantee must use :mod:`omniforge.privacy.differential_privacy`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from omniforge.core.exceptions import DataValidationError

#: Default replacement token for suppressed cells. Suppressed rows are removed, so this is
#: only used when a caller asks for a masked frame instead of a filtered frame.
SUPPRESSED = "*"


@dataclass(frozen=True, slots=True)
class KAnonymityResult:
    """Outcome of a ``k``-anonymity release attempt.

    ``table`` holds only the surviving rows, with quasi-identifiers replaced by their
    generalized labels. ``suppressed_rows`` counts rows dropped because their class stayed
    below ``k``. ``min_class_size`` describes the *released* table.
    """

    k: int
    table: pd.DataFrame
    quasi_identifiers: tuple[str, ...]
    released_rows: int
    suppressed_rows: int
    min_class_size: int
    equivalence_classes: int

    @property
    def satisfies_k_anonymity(self) -> bool:
        return self.equivalence_classes > 0 and self.min_class_size >= self.k


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise DataValidationError("k must be an integer of at least 2.")
    return k


def _generalize_numeric(series: pd.Series, width: float, column: str) -> pd.Series:
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not math.isfinite(width) or width <= 0:
        raise DataValidationError(f"Generalization width for {column!r} must be a finite positive number.")
    values = pd.to_numeric(series, errors="raise")
    if values.isna().any():
        raise DataValidationError(
            f"Quasi-identifier {column!r} contains missing values, which cannot be generalized.",
            suggestions=["Impute, drop, or add an explicit missing-value category before releasing."],
        )
    if not values.map(math.isfinite).all():
        raise DataValidationError("Numeric quasi-identifiers must be finite.")
    lower = (values // width) * width
    upper = lower + width
    if not (upper > lower).all() or not upper.map(math.isfinite).all() or not lower.map(math.isfinite).all():
        raise DataValidationError("Numeric bin boundaries cannot be represented at this precision.")

    def label(value: float) -> str:
        return str(int(value)) if value == int(value) else repr(float(value))

    return lower.map(label) + "-" + upper.map(label)


def _generalize_categorical(series: pd.Series, hierarchy: Mapping[str, str], column: str) -> pd.Series:
    if series.isna().any():
        raise DataValidationError(
            f"Quasi-identifier {column!r} contains missing values, which cannot be generalized.",
            suggestions=["Impute, drop, or add an explicit missing-value category before releasing."],
        )
    unmapped = sorted({str(value) for value in series.unique()} - set(hierarchy))
    if unmapped:
        raise DataValidationError(
            f"Quasi-identifier {column!r} has categories without a declared generalization.",
            suggestions=[f"Extend the hierarchy for {column!r} rather than releasing raw categories."],
            context={"column": column, "unmapped_count": len(unmapped)},
        )
    return series.astype(str).map(hierarchy)


def k_anonymity(
    frame: pd.DataFrame,
    *,
    quasi_identifiers: Sequence[str],
    k: int,
    numeric_widths: Mapping[str, float] | None = None,
    hierarchies: Mapping[str, Mapping[str, str]] | None = None,
) -> KAnonymityResult:
    """Generalize quasi-identifiers and suppress classes smaller than ``k``.

    Args:
        frame: The microdata to prepare for release. Every column in ``quasi_identifiers``
            must be present, non-null, and fully covered by a generalization rule.
        quasi_identifiers: Columns treated as quasi-identifiers. Order is preserved.
        k: Minimum released class size; at least ``2``.
        numeric_widths: Bin width per numeric quasi-identifier.
        hierarchies: Per-column mapping from each observed category to its generalized
            label. Every observed category must be mapped; an unmapped category fails the
            release instead of leaking through.

    Returns:
        A :class:`KAnonymityResult`. Rows in classes that remain below ``k`` after
        generalization are removed from ``table`` and counted in ``suppressed_rows``.

    Raises:
        DataValidationError: On an invalid ``k``, a missing/duplicated quasi-identifier, a
            missing generalization rule, or null quasi-identifier values.
    """
    k = _validate_k(k)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataValidationError("k-anonymity requires a non-empty DataFrame.")
    if frame.index.has_duplicates:
        raise DataValidationError("k-anonymity requires a uniquely indexed frame so row identity is unambiguous.")
    qi = tuple(quasi_identifiers)
    if not qi or len(set(qi)) != len(qi):
        raise DataValidationError("Quasi-identifiers must be a non-empty list of distinct column names.")
    missing = [column for column in qi if column not in frame.columns]
    if missing:
        raise DataValidationError(
            "Every quasi-identifier must be a column of the frame.",
            context={"missing_columns": missing},
        )
    widths = dict(numeric_widths or {})
    levels = dict(hierarchies or {})
    overlap = set(widths) & set(levels)
    if overlap:
        raise DataValidationError(
            "A quasi-identifier must have exactly one generalization rule.",
            context={"conflicting_columns": sorted(overlap)},
        )
    generalized = pd.DataFrame(index=frame.index)
    for column in qi:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series) and column in widths:
            generalized[column] = _generalize_numeric(series, widths[column], column)
        elif column in levels:
            generalized[column] = _generalize_categorical(series, levels[column], column)
        else:
            raise DataValidationError(
                f"Quasi-identifier {column!r} has no declared generalization rule.",
                suggestions=["Provide a numeric width or an explicit category hierarchy for every quasi-identifier."],
            )
    sizes = generalized.groupby(list(qi), dropna=False, observed=True)[qi[0]].transform("size")
    keep = sizes >= k
    released = frame.loc[keep, list(frame.columns)].reset_index(drop=True)
    if released.empty:
        return KAnonymityResult(
            k=k,
            table=released,
            quasi_identifiers=qi,
            released_rows=0,
            suppressed_rows=int(len(frame)),
            min_class_size=0,
            equivalence_classes=0,
        )
    # Replace quasi-identifiers with their generalized labels by building new columns rather
    # than assigning strings into a numeric column in place (pandas refuses that upcast).
    for column in qi:
        released[column] = generalized.loc[keep, column].to_numpy()
    released_qi = released.loc[:, list(qi)]
    class_sizes = released_qi.groupby(list(qi), dropna=False, observed=True).size()
    return KAnonymityResult(
        k=k,
        table=released,
        quasi_identifiers=qi,
        released_rows=int(len(released)),
        suppressed_rows=int(len(frame) - len(released)),
        min_class_size=int(class_sizes.min()),
        equivalence_classes=int(class_sizes.size),
    )


def generalize_and_suppress(
    frame: pd.DataFrame,
    *,
    quasi_identifiers: Sequence[str],
    k: int,
    numeric_widths: Mapping[str, float] | None = None,
    hierarchies: Mapping[str, Mapping[str, str]] | None = None,
) -> KAnonymityResult:
    """Alias of :func:`k_anonymity` naming both steps of the release explicitly."""
    return k_anonymity(
        frame,
        quasi_identifiers=quasi_identifiers,
        k=k,
        numeric_widths=numeric_widths,
        hierarchies=hierarchies,
    )
