"""Reusable Workbench feature ranking and fold-local supervised selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from omniforge.core.exceptions import AutoMLError, FeatureEngineeringError
from omniforge.core.logging import get_logger
from omniforge.features.inference import WorkbenchInputPreprocessor, nonconstant_predictors
from omniforge.features.screening import screen_marginal_features
from omniforge.features.selection import FeatureSelector

logger = get_logger(__name__)


class PreparedSelectionRecipe(BaseModel):
    """Parameters, not the learned support, for replay inside an AutoML fold."""

    mode: str
    method: str
    top_k: int = Field(ge=1)
    significant_only: bool
    alpha: float = Field(gt=0, lt=0.5)


def rank_workbench_features(
    X_fit: pd.DataFrame, y_fit: pd.Series, *, task_str: str, mode: str, method: str,
    top_k: int, fixed_hyperparameters: bool = False,
) -> tuple[list[str], dict[str, float], list[dict[str, Any]], list[dict[str, Any]]]:
    methods = ["mutual_info", "f_test", "importance", "l1"] if mode in ("complete", "auto") else [method]

    consensus: dict[str, list[float]] = {c: [] for c in X_fit.columns}
    method_breakdown: list[dict[str, Any]] = []
    selected: list[str] = []
    scores: dict[str, float] = {}

    for m_name in methods:
        try:
            selector = FeatureSelector(
                method=m_name, task=task_str, max_features=min(top_k, X_fit.shape[1]),
                fixed_l1_alpha=0.1 if fixed_hyperparameters else None,
            )
            selector.fit(X_fit, y_fit)
            s_dict = dict(selector.scores_)
            perfect = [key for key, value in s_dict.items() if np.isposinf(value)]
            max_v = max((abs(value) for value in s_dict.values() if np.isfinite(value)), default=1.0) or 1.0
            for key, value in s_dict.items():
                if key in consensus:
                    magnitude = abs(value)
                    if perfect:
                        normalized = 1.0 if key in perfect else magnitude / (1.0 + magnitude)
                    else:
                        normalized = magnitude / max_v
                    consensus[key].append(normalized)
            method_breakdown.append({"method": selector.method, "top_5": list(selector.selected_features_)[:5], "perfect_features": perfect})
            if not selected:
                selected = list(selector.selected_features_)
                scores = {k: float(v) for k, v in s_dict.items()}
        except Exception as exc:
            logger.warning("feature_selection_failed", method=m_name, error_type=type(exc).__name__)
            if len(methods) == 1:
                raise FeatureEngineeringError("The feature selection method could not evaluate this study.") from exc
            continue

    if not method_breakdown:
        raise FeatureEngineeringError("No feature selection method could evaluate this study.")

    if len(methods) > 1:
        scores = {k: round(float(np.mean(vs)), 6) if vs else 0.0 for k, vs in consensus.items()}
        selected = [k for k, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: min(top_k, len(scores))]]

    ranked = [
        {
            "feature": key, "score": round(value, 6) if np.isfinite(value) else None,
            "score_status": "perfect_separation" if np.isposinf(value) else "finite",
            "normalized_score": float(np.mean(consensus[key])) if consensus[key] else 0.0,
            "selected": key in selected,
        }
        for key, value in sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    ]
    return selected, scores, ranked, method_breakdown


class PreparedSelectionFoldTransform:
    """Fit significance, ranking and encoding using only one fit population."""

    def __init__(self, *, recipe: PreparedSelectionRecipe, classification: bool) -> None:
        self.recipe = recipe
        self.classification = classification
        self.selected_columns: list[str] = []

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        if len(y) != len(X) or y.ndim != 1:
            raise AutoMLError("Studio 05 requires one aligned outcome per fit row.")
        columns = nonconstant_predictors(X)
        if not columns:
            raise AutoMLError("Studio 05 found no varying predictors in a training fold.")
        outcomes = pd.Series(y, index=X.index)
        preprocessor = WorkbenchInputPreprocessor(mode="numeric").fit(X.loc[:, columns])
        encoded = preprocessor.transform(X.loc[:, columns])
        sources = preprocessor.feature_sources()
        if self.recipe.significant_only:
            screened = screen_marginal_features(
                encoded, outcomes, sources, classification=self.classification, alpha=self.recipe.alpha,
            )
            keep = set(screened.retained)
            encoded = encoded.loc[:, [name for name in encoded.columns if sources[name] in keep]]
        if encoded.empty:
            raise AutoMLError(
                "No predictors passed Studio 05 screening in a training fold.",
                suggestions=["Use an unscreened run or prepare a different Studio 05 recipe."],
            )
        try:
            selected, _, _, _ = rank_workbench_features(
                encoded, outcomes, task_str="classification" if self.classification else "regression",
                mode=self.recipe.mode, method=self.recipe.method, top_k=self.recipe.top_k, fixed_hyperparameters=True,
            )
        except FeatureEngineeringError as exc:
            raise AutoMLError(f"Studio 05 could not rank predictors in a training fold: {exc.message}") from exc
        self.selected_columns = list(dict.fromkeys(sources[name] for name in selected))
        if not self.selected_columns:
            raise AutoMLError("Studio 05 selected no predictors in a training fold.")
        return self.transform(X)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X.loc[:, self.selected_columns]
