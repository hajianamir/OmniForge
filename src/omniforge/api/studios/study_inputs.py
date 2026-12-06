"""Shared Workbench validation and cohort checks for fixed-horizon inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from omniforge.core.exceptions import DataValidationError
from omniforge.core.performance import compute_df_fingerprint
from omniforge.ui.state import StudySnapshot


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


@dataclass(frozen=True, slots=True)
class InferenceCohort:
    """Bind ordered input cells and row identities under the study lock.

    Identity/revision alone cannot detect an in-place edit of the active
    frame. Only columns used by the design are hashed; the study projection
    check still covers changes to analysis eligibility and roles.
    """

    study: StudySnapshot
    columns: tuple[str, ...]
    fingerprint: str
    row_count: int
    row_ids: pd.Index
    membership: str | None
    row_mask: NDArray[np.bool_] | None

    @classmethod
    def capture(
        cls, study: StudySnapshot, columns: Sequence[str], *, membership: str | None = None,
        row_mask: NDArray[np.bool_] | None = None,
    ) -> InferenceCohort:
        names = tuple(columns)
        fingerprint = cls._fingerprint(study.frame, names, membership, row_mask)
        return cls(study, names, fingerprint, len(study.frame), study.frame.index.copy(deep=True), membership, row_mask)

    @staticmethod
    def _fingerprint(
        frame: pd.DataFrame, columns: tuple[str, ...], membership: str | None, row_mask: NDArray[np.bool_] | None,
    ) -> str:
        selected = frame.loc[:, list(columns)]
        if row_mask is not None:
            selected = selected.iloc[row_mask]
        measurements = compute_df_fingerprint(selected)
        if membership is None:
            return measurements
        # Validate the complete membership vector before hashing it. Pandas'
        # object hashing can conflate integer 1 with string "1"; such a mixed
        # vector is invalid and must not be treated as the original design.
        role: Literal["Group membership", "Cluster membership"] = (
            "Cluster membership" if row_mask is None else "Group membership"
        )
        labels = category_labels(frame[membership], role)
        return measurements + compute_df_fingerprint(labels.to_frame())

    def is_current(self, state: dict[str, Any]) -> bool:
        if not self.study.is_current(state):
            return False
        # The current analysis projection drops columns, not rows; once it
        # is verified by the study snapshot these are the same named inputs.
        active = self.study.active
        if len(active) != self.row_count:
            return False
        # Ordered Index equality distinguishes mixed object identities such
        # as integer 1 and text "1", which can have the same Pandas hash.
        if not self.row_ids.equals(active.index):
            return False
        try:
            return self._fingerprint(active, self.columns, self.membership, self.row_mask) == self.fingerprint
        except DataValidationError:
            return False
