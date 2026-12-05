"""Shared Workbench validation for design membership columns."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from omniforge.core.exceptions import DataValidationError


def category_labels(series: pd.Series, role: Literal["Group membership", "Cluster membership"]) -> pd.Series:
    if series.isna().any():
        raise DataValidationError(f"{role} is missing for active rows; no rows were removed automatically.")
    # A homogeneous type keeps the textual conversion one-to-one. In
    # particular, mixed 1 / "1" must never be counted as one cluster.
    if pd.api.types.infer_dtype(series.astype(object), skipna=False) not in {"string", "unicode", "integer", "boolean"}:
        raise DataValidationError(f"{role} must be homogeneous text, integer, or Boolean labels.")
    labels = series.astype("string")
    if labels.str.strip().eq("").any():
        raise DataValidationError(f"{role} contains blank labels; no rows were removed automatically.")
    return labels
