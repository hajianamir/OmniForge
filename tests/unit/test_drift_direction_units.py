"""The observational drift graph cannot acquire a direction from measurement units."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omniforge.api.studios.root_cause import analyze_study_cohorts
from omniforge.api.studios.schemas import RootCauseReq
from omniforge.mlops.root_cause import CausalDiscovery


@pytest.mark.parametrize("factor", [1e-14, 1.0, 100.0])
def test_association_is_preserved_without_imputing_direction(factor: float) -> None:
    rng = np.random.default_rng(17)
    x = rng.normal(size=120)
    y = 0.8 * x + rng.normal(scale=0.03, size=len(x))
    frame = pd.DataFrame({"upstream_sensor": x * factor, "derived_score": y})
    graph, undirected = CausalDiscovery().discover_structure(frame)
    assert graph == {"upstream_sensor": set(), "derived_score": set()}
    assert undirected == [["derived_score", "upstream_sensor"]]
    corr, _ = CausalDiscovery._partial_corr(frame, *frame.columns, [])
    assert corr == pytest.approx(np.corrcoef(x, y)[0, 1])


def test_excluded_clock_remains_available_only_for_cohort_ordering() -> None:
    ref = pd.DataFrame({"clock": list(map(str, range(20))), "a": range(20), "b": np.arange(20) * 3})
    cur = pd.DataFrame({"clock": list(map(str, range(20, 40))), "a": range(20, 40), "b": np.arange(20, 40) * 3})
    ref["target"] = 0
    cur["target"] = 1
    state = {"uap_df": ref, "uap_supervisory_input_df": cur, "uap_excluded_columns": ["clock"]}
    report = analyze_study_cohorts(state, RootCauseReq(time_col="clock"))["root_cause_report"]
    assert {f["column"] for f in report["drifted_features"]} == {"a", "b"}
    assert report["attribution_rows_per_cohort"] == 0
    assert all(f["delta_prediction"] is None for f in report["drifted_features"])
