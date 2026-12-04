"""Independent fit-identity and report-diff oracles for a built Phase 1–3 wheel."""

from __future__ import annotations

import random

import pandas as pd

from omniforge.reporting.sections import compute_raw_vs_processed_diff
from omniforge.ui import state


def verify_fit_identity(rng: random.Random) -> None:
    removed_fits = 0
    for _ in range(150):
        row_ids = rng.sample(range(1000), 20)
        fitted_ids = set(rng.sample(row_ids, rng.randint(1, 10)))
        keep = rng.sample(row_ids, rng.randint(10, 20))
        previous = pd.DataFrame({"source": row_ids, "fit_feature": row_ids, "other_feature": row_ids}, index=row_ids)
        state.set_engineered_feature_sources(previous, previous, {"fit_feature": ("source",), "other_feature": ("source",)})
        previous.attrs["omniforge.feature_fit_positions"] = {
            "fit_feature": [i for i, key in enumerate(row_ids) if key in fitted_ids], "other_feature": [],
        }
        updated = previous.loc[keep].drop(columns="other_feature").rename(columns={"fit_feature": "other_feature"})
        state._carry_feature_fit_scopes(
            previous, updated, index_preserved=True,
            renamed={"source": "source", "fit_feature": "other_feature"}, new_scopes=None,
        )
        if fitted_ids.difference(keep):
            expected = None
            removed_fits += 1
        else:
            expected = [i for i, key in enumerate(keep) if key in fitted_ids]
        assert state.feature_fit_scopes(updated) == {"other_feature": expected}
    assert 0 < removed_fits < 150
    print(f"150 remapped feature ledgers matched identity-set oracle ({removed_fits} deliberately uncertified).", flush=True)


def verify_report_diff(rng: random.Random) -> None:
    for _ in range(100):
        low = rng.randrange(-400, 400)
        span = rng.randrange(3, 500)
        raw = pd.DataFrame({"original": [low, low + span], "replacement_label": [0, 42], "stable": [5, 9]})
        # A surviving source is renamed to the label of a deleted column, and
        # a generated output now reuses the surviving source's former label.
        active = pd.DataFrame({"replacement_label": [low + 1, low + span - 1], "original": [100, 200], "stable": [5, 9]})
        diff = compute_raw_vs_processed_diff(raw, active, column_sources={"replacement_label": "original", "stable": "stable"})
        assert diff["removed_columns"] == ["replacement_label"]
        assert diff["added_columns"] == ["original"]
        assert diff["renamed_columns"] == {"original": "replacement_label"}
        shift, = diff["numeric_range_shifts"]
        assert shift["column"] == "replacement_label"
        assert (shift["raw_min"], shift["raw_max"]) == (low, low + span)
        assert (shift["processed_min"], shift["processed_max"]) == (low + 1, low + span - 1)
    print("100 report diffs matched independently constructed column identities and numeric ranges.", flush=True)


if __name__ == "__main__":
    generator = random.Random(12343)
    verify_fit_identity(generator)
    verify_report_diff(generator)
