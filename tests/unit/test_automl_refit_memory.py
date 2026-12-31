"""Refits preserve predictions and screening evidence without duplicating fitted trees."""
from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from omniforge.automl import pipeline_search
from omniforge.automl.pipeline_search import AutoMLPipelineSearch, _candidate_for_refit
from omniforge.core.types import TaskType
from omniforge.models.base import BaseOmniForgeModel
from omniforge.models.classical import ClassicalMLModel
from omniforge.models.ensemble import VotingEnsembleModel


@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("ensemble", [False, True])
def test_refit_matches_previous_predictions_without_mutating_screening(
    classification: bool, ensemble: bool,
) -> None:
    X = pd.DataFrame({"x": np.linspace(-2, 2, 80), "category": ["a", "b"] * 40})
    y = (X.x > 0).astype(str) if classification else X.x ** 2
    task = TaskType.BINARY_CLASSIFICATION if classification else TaskType.REGRESSION
    member = ClassicalMLModel("random_forest", n_estimators=5, max_depth=3,
                              random_seed=173, task_type=task, track_carbon=False)
    model = VotingEnsembleModel(estimators=[member], weights=[2.0], task_type=task,
                                random_seed=173, track_carbon=False) if ensemble else member
    model.fit(X.iloc[:60], y.iloc[:60])
    screening_predictions = model.predict(X)
    old_refit = copy.deepcopy(model).fit(X, y)
    new_refit = _candidate_for_refit(model)
    assert not new_refit.is_fitted_
    assert new_refit.metadata_.training_rows == 0
    assert new_refit.random_seed == 173
    if ensemble:
        assert new_refit.weights == model.weights
        assert new_refit.weights is not model.weights
        assert new_refit.estimators[0]._estimator is None
        assert new_refit.estimators[0].get_params() == member.get_params()
    else:
        assert new_refit._estimator is None
        assert new_refit.get_params() == model.get_params()
    new_refit.fit(X, y)
    if classification:
        np.testing.assert_array_equal(new_refit.predict(X), old_refit.predict(X))
        np.testing.assert_allclose(new_refit.predict_proba(X), old_refit.predict_proba(X))
        np.testing.assert_array_equal(model.predict(X), screening_predictions)
    else:
        # Parallel forest reductions can differ at floating-point roundoff.
        np.testing.assert_allclose(new_refit.predict(X), old_refit.predict(X), rtol=0, atol=1e-12)
        np.testing.assert_allclose(model.predict(X), screening_predictions, rtol=0, atol=1e-12)
    assert model.metadata_.training_rows == 60


def test_native_search_does_not_deepcopy_fitted_classical_models(monkeypatch: pytest.MonkeyPatch) -> None:
    original_copy = copy.deepcopy
    original_fit = AutoMLPipelineSearch._fit_measured
    clock = 0.0
    fits = 0

    def guarded_copy(value: Any, memo: dict[int, Any] | None = None) -> Any:
        if type(value) is ClassicalMLModel and value.is_fitted_:
            pytest.fail("AutoML copied a fitted classical model before refitting")
        return original_copy(value, memo)

    def measured(self: AutoMLPipelineSearch, model: BaseOmniForgeModel,
                 X: pd.DataFrame, y: pd.Series | np.ndarray) -> float:
        nonlocal clock, fits
        value = original_fit(self, model, X, y)
        fits += 1
        if fits == 2:
            clock = 27.0  # Skip further screening/HPO, allow the voting ensemble.
        return value

    monkeypatch.setattr(pipeline_search.copy, "deepcopy", guarded_copy)
    monkeypatch.setattr(pipeline_search, "time", SimpleNamespace(perf_counter=lambda: clock))
    monkeypatch.setattr(AutoMLPipelineSearch, "_fit_measured", measured)
    X = pd.DataFrame({"x": np.linspace(-3, 3, 60)})
    result = AutoMLPipelineSearch(time_budget_seconds=30, include_deep=False, use_cv_pipeline=False).fit(X, X.x ** 2)
    assert fits == 3
    assert "automl_top3_ensemble" in result.metadata["fitted_models"]
    assert result.metadata["fitted_models"][result.best_model_name] is result.best_model
    assert result.metadata["evaluation"]["n_champion_fit"] == result.best_model.metadata_.training_rows
    assert result.metadata["evaluation"]["best_score_partition"] == "test"
