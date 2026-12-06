"""Independent tests of the ordered inputs bound to a Studio 04 calculation."""

from __future__ import annotations

import pandas as pd
import pytest

from omniforge.api.studios.study_inputs import InferenceCohort
from omniforge.ui.state import StudySnapshot, default_workspace_dict, set_audit_only_columns, study_lock


@pytest.mark.parametrize("change", ["none", "used-cell", "unused-cell", "row-order", "row-identities", "replacement", "scope"])
def test_inference_cohort_preserves_ordered_cells_and_study_scope(change: str) -> None:
    state = default_workspace_dict()
    frame = pd.DataFrame({"measure": [3.5, 7., 8.], "group": ["B", "A", "B"], "note": ["x", "y", "z"]},
                         index=[65, 17, 91])
    state["uap_df"] = frame
    with study_lock(state):
        cohort = InferenceCohort.capture(StudySnapshot.capture(state, frame), ["measure", "group"])
        assert cohort.columns == ("measure", "group") and cohort.is_current(state)
        match change:
            case "used-cell":
                frame.loc[65, "group"] = "A"
            case "unused-cell":
                frame.loc[65, "note"] = "note changed"
            case "row-order":
                ordered = frame.sort_index()
                frame.index = ordered.index
                for column in frame:
                    frame[column] = ordered[column]
            case "row-identities":
                frame.index = [4, 5, 6]
            case "replacement":
                state["uap_df"] = frame.copy(deep=True)
            case "scope":
                set_audit_only_columns(frame, ["group"])
        assert cohort.is_current(state) is (change in {"none", "unused-cell"})



def test_group_scope_binds_all_memberships_but_only_participating_measurements() -> None:
    state = default_workspace_dict()
    frame = pd.DataFrame({"value": [7, 6, 5], "group": pd.Series([1, 2, 3], dtype=object)})
    state["uap_df"] = frame
    with study_lock(state):
        mask = frame.group.isin([1, 2]).to_numpy(dtype=bool)
        cohort = InferenceCohort.capture(StudySnapshot.capture(state, frame), ["value"], membership="group", row_mask=mask)
        assert cohort.is_current(state)
        frame.loc[2, "value"] = 10
        assert cohort.is_current(state)
        # Mixed object labels with the same text are not a valid new design.
        frame.loc[0, "group"] = "1"
        assert not cohort.is_current(state)
        frame.loc[0, "group"] = 1
        frame.loc[2, "group"] = 4
        assert not cohort.is_current(state)
        frame.loc[2, "group"] = 3
        assert cohort.is_current(state)
        frame.loc[3] = [4, 3]
        assert not cohort.is_current(state)



def test_mixed_object_row_identity_cannot_be_replaced_by_identical_text() -> None:
    state = default_workspace_dict()
    frame = pd.DataFrame({"value": [5, 8]}, index=pd.Index([1, "unit 2"], dtype=object))
    state["uap_df"] = frame
    with study_lock(state):
        cohort = InferenceCohort.capture(StudySnapshot.capture(state, frame), ["value"])
        assert cohort.is_current(state)
        frame.index = pd.Index(["1", "unit 2"], dtype=object)
        assert not cohort.is_current(state)
