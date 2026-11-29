"""Source-level evidence for the Workbench baseline significance screen."""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.feature_selection import f_classif

from omniforge.features.screening import screen_marginal_features


def test_classification_screen_adjusts_all_encoded_terms_and_keeps_whole_sources() -> None:
    X = pd.DataFrame({
        "status_a": [1, 1, 1, 1, 0, 0, 0, 0, 1, 0] * 6,
        "status_b": [0, 0, 0, 0, 1, 1, 1, 1, 0, 1] * 6,
        "weak": [0, 1, 0, 1, 0, 1, 0, 1, 0, 0] * 6,
        "constant": [1] * 60,
    })
    y = pd.Series(["ok"] * 4 + ["fault"] * 4 + ["fault", "ok"])
    y = pd.concat([y] * 6, ignore_index=True)
    sources = {"status_a": "status", "status_b": "status", "weak": "weak", "constant": "constant"}
    screen = screen_marginal_features(X, y, sources, classification=True, alpha=0.05)
    _, p_values = f_classif(X.drop(columns="constant"), y)
    assert screen.n_tests == 3
    assert screen.retained == ["status"]
    assert screen.adjusted_p_values["status"] == pytest.approx(min(p_values[:2]) * 3)
    assert screen.adjusted_p_values["weak"] == 1.0
    assert screen.to_dict()["not_evaluable"] == ["constant"]


def test_screen_marks_singleton_class_as_not_evaluable() -> None:
    X = pd.DataFrame({"measurement": [1, 2, 3, 4]})
    y = pd.Series(["ok", "ok", "ok", "fault"])
    screen = screen_marginal_features(X, y, {"measurement": "measurement"}, classification=True, alpha=0.05)
    assert not screen.retained and screen.n_tests == 0
    assert screen.adjusted_p_values == {"measurement": None}


def test_exactly_redundant_predictors_have_a_stable_tie_break() -> None:
    levels = list(range(-5, 5))
    X = pd.DataFrame({
        "proxy": [v for v in levels for _ in levels],
        "signal": [v for v in levels for _ in levels],
        "independent": levels * len(levels),
    })
    y = 2.0 * X["signal"] + X["independent"]
    sources = {name: name for name in X}
    for columns in (X.columns, X.columns[::-1]):
        screen = screen_marginal_features(X[columns], y, sources, classification=False, alpha=0.05)
        assert set(screen.retained) == {"proxy", "independent"}
        assert screen.correlated_with["signal"].kept == "proxy"
        assert screen.correlated_with["signal"].absolute_correlation == pytest.approx(1.0)
