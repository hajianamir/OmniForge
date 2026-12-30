"""Executed estimators and soft scheduling limits remain visible to API consumers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from omniforge.automl import pipeline_search
from omniforge.automl.backends import AutoMLBackendHub
from omniforge.automl.pipeline_search import AutoMLPipelineSearch, _execution_details
from omniforge.core.exceptions import AutoMLError
from omniforge.core.types import TaskType
from omniforge.models import classical
from omniforge.models.classical import ClassicalMLModel
from omniforge.models.ensemble import VotingEnsembleModel


@pytest.mark.parametrize("budget", [0, -1, np.nan, np.inf, -np.inf])
def test_native_budget_requires_finite_positive_value(budget: float) -> None:
    with pytest.raises(AutoMLError, match="finite and positive"):
        AutoMLPipelineSearch(time_budget_seconds=budget)


def test_exhausted_budget_skips_new_ensemble_but_completes_holdout(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = 0.0
    fits = 0
    original = AutoMLPipelineSearch._fit_measured

    def measured(self: AutoMLPipelineSearch, model, X, y) -> float:
        nonlocal clock, fits
        carbon = original(self, model, X, y)
        fits += 1
        if fits == 2:
            clock = 31.0
        return carbon

    monkeypatch.setattr(pipeline_search, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(AutoMLPipelineSearch, "_fit_measured", measured)
    data = pd.DataFrame({"x": np.linspace(-2, 2, 60)})
    data["outcome"] = data.x ** 2 + np.sin(data.x)
    result = AutoMLBackendHub.run(
        data, "outcome", backend="omniforge_native", time_budget_seconds=30, cv_folds=2,
    )
    evaluation = result.extra["evaluation"]
    assert fits == 2  # No post-deadline tuning, deep fit, or ensemble fit.
    assert "automl_top3_ensemble" not in {row["model"] for row in result.leaderboard}
    assert evaluation["best_score_partition"] == "test"
    assert evaluation["time_budget"]["mode"] == "soft_scheduling"
    assert evaluation["time_budget"]["scheduling_overrun_seconds"] == 1
    timing = evaluation["timing"]
    assert sum(value for key, value in timing.items() if key != "total_seconds") == pytest.approx(timing["total_seconds"])
    assert timing["total_seconds"] == result.elapsed_seconds == 31
    champion = evaluation["champion_execution"]
    assert champion == next(row["execution"] for row in result.leaderboard if row["model"] == result.best_model_name)
    assert champion["framework"] == "scikit-learn"
    assert not champion["used_fallback"]


@pytest.mark.parametrize("algorithm", ["lightgbm", "xgboost", "catboost"])
def test_fallback_evidence_names_fitted_estimator_and_ensemble_member(
    monkeypatch: pytest.MonkeyPatch, algorithm: str,
) -> None:
    monkeypatch.setattr(classical, "is_package_available", lambda _: False)
    X = pd.DataFrame({"x": np.arange(30, dtype=float)})
    model = ClassicalMLModel(algorithm, task_type=TaskType.REGRESSION, n_estimators=2, track_carbon=False)
    model.fit(X, X.x ** 2)
    details = _execution_details(model)
    assert details["requested_algorithm"] == algorithm
    assert details["used_fallback"]
    assert details["framework"].startswith("scikit-learn")
    assert details["estimator_class"] == f"{type(model._estimator).__module__}.{type(model._estimator).__qualname__}"
    assert algorithm in details["fallback_reason"]
    ensemble = VotingEnsembleModel(estimators=[model], task_type=TaskType.REGRESSION, track_carbon=False)
    ensemble.fit(X, X.x ** 2)
    assert _execution_details(ensemble)["used_fallback"]
    assert _execution_details(ensemble)["members"] == [details]
