"""Independent probability-score oracles across SDK, pipelines and reporting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from omniforge.core.exceptions import EvaluationError
from omniforge.evaluation.metrics import MetricsEvaluator
from omniforge.evaluation.validation import CrossValidator
from omniforge.models.base import BaseOmniForgeModel
from omniforge.pipelines.base import PipelineContext
from omniforge.pipelines.builder import PipelineBuilder
from omniforge.reporting.live_charts import _build_classifier_calibration, _resolve_model_eval

PROBABILITY_METRICS = {"auc_roc", "auc_roc_ovr", "log_loss", "brier_score", "ece", "mce"}


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["zero", "negative", "infinite", "bad_sum", "length", "duplicate", "unseen", "width"])
def test_invalid_probability_contract_preserves_label_metrics(kind: str) -> None:
    y = np.array(["accept", "reject"] * 2)
    probs = np.array([[0.9, 0.1], [0.2, 0.8]] * 2)
    classes = ["accept", "reject"]
    if kind == "zero":
        probs[1] = [0.0, 0.0]
    elif kind == "negative":
        probs[1] = [-0.1, 1.1]
    elif kind == "infinite":
        probs[1] = [np.inf, 0.0]
    elif kind == "bad_sum":
        probs[1] = [0.2, 0.3]
    elif kind == "length":
        probs = probs[:-1]
    elif kind == "duplicate":
        classes = ["accept", "accept"]
    elif kind == "unseen":
        classes = ["accept", "unknown"]
    else:
        probs = np.column_stack((probs, np.zeros(len(y))))

    metrics = MetricsEvaluator.classification_metrics(y, y, probs, classes=classes)
    for name, value in MetricsEvaluator.classification_metrics(y, y).items():
        assert metrics[name] == value
    assert not PROBABILITY_METRICS.intersection(metrics)
    assert metrics["probability_error"]
    with pytest.raises(EvaluationError):
        MetricsEvaluator.calibration_metrics(y, probs, classes=classes)


@pytest.mark.unit
def test_binary_probability_scores_match_reference_under_column_reordering() -> None:
    y = np.array(["accept", "accept", "reject", "accept", "reject"])
    p_reject = np.array([0.15, 0.44, 0.65, 0.51, 0.49])
    y_pred = np.where(p_reject >= 0.5, "reject", "accept")
    proba = np.column_stack((1.0 - p_reject, p_reject))
    canonical = MetricsEvaluator.classification_metrics(y, y_pred, proba)
    reversed_columns = MetricsEvaluator.classification_metrics(y, y_pred, proba[:, ::-1], classes=["reject", "accept"])
    vector = MetricsEvaluator.classification_metrics(y, y_pred, proba[:, 0], classes=["reject", "accept"])
    assert reversed_columns == vector == canonical
    positive = y == "reject"
    assert canonical["auc_roc"] == pytest.approx(roc_auc_score(positive, p_reject), abs=5e-7)
    assert canonical["auc_pr"] == pytest.approx(average_precision_score(positive, p_reject), abs=5e-7)
    assert canonical["brier_score"] == pytest.approx(brier_score_loss(positive, p_reject), abs=5e-7)
    assert canonical["log_loss"] == pytest.approx(log_loss(y, proba), abs=5e-7)


@pytest.mark.unit
def test_multiclass_probability_scores_keep_fitted_classes_missing_from_holdout() -> None:
    y = np.array(["a", "b", "c", "a", "b", "c"])
    p = np.array([[.7, .1, .2], [.3, .5, .2], [.5, .2, .3], [.4, .4, .2], [.4, .3, .3], [.2, .3, .5]])
    order = [2, 1, 0]
    reference = MetricsEvaluator.classification_metrics(y, y, p)
    result = MetricsEvaluator.classification_metrics(y, y, p[:, order], classes=["c", "b", "a"])
    assert reference == result
    expected_auc = roc_auc_score(y, p, multi_class="ovr", average="weighted")
    assert result["auc_roc_ovr"] == pytest.approx(expected_auc, abs=5e-7)
    assert result["log_loss"] == pytest.approx(log_loss(y, p), abs=5e-7)

    holdout = y != "b"
    sub = MetricsEvaluator.classification_metrics(y[holdout], y[holdout], p[holdout][:, order], classes=["c", "b", "a"])
    assert sub["log_loss"] == pytest.approx(log_loss(y[holdout], p[holdout], labels=["a", "b", "c"]), abs=5e-7)
    assert "auc_roc" not in sub and "auc_roc_ovr" not in sub


class _LabelClassifier(BaseOmniForgeModel):
    def _fit(self, X: np.ndarray, y: np.ndarray | None, **kwargs: Any) -> None:
        assert self.classes_ is not None
        self.classes_ = self.classes_[::-1]

    def _predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        return np.where(X[:, 0] == 1.0, "reject", "accept")


class _ProbabilityClassifier(_LabelClassifier):
    def __init__(self, *, invalid: bool = False) -> None:
        super().__init__(track_carbon=False)
        self.invalid = invalid

    def _predict_proba(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        if self.invalid:
            return np.zeros((len(X), 2))
        p = np.where(X[:, 0] == 1.0, 0.9, 0.1)
        return np.column_stack((p, 1.0 - p))


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["valid", "invalid", "hard_labels"])
def test_sdk_cv_pipeline_and_report_grade_only_emitted_probabilities(kind: str) -> None:
    X = pd.DataFrame({"x": [0.0, 1.0] * 8})
    y = pd.Series(["accept", "reject"] * 8, name="target")

    def factory() -> BaseOmniForgeModel:
        if kind == "hard_labels":
            return _LabelClassifier(track_carbon=False)
        return _ProbabilityClassifier(invalid=kind == "invalid")

    cv = CrossValidator(n_splits=2).cross_validate(factory, X, y)
    model = factory().fit(X, y)
    if kind == "hard_labels":
        # Existing callers can still request the compatibility projection.
        np.testing.assert_array_equal(model.predict_proba(X[:2]), [[0.0, 1.0], [1.0, 0.0]])
    data = X.assign(target=y)
    ctx = PipelineContext(artifacts={"test_data": data, "trained_model": model})
    dag = PipelineBuilder().add_step("scores", "evaluate").build()
    pipe = dag.get_step("scores").run(ctx)
    assert ctx.artifacts["evaluation_split"] == "test_holdout"
    assert pipe["accuracy"] == cv["summary"]["accuracy"]["mean"] == 1.0

    state = {"uap_active_model": model, "uap_active_X_test": X, "uap_active_y_test": y, "uap_targets": ["target"]}
    chart_eval = _resolve_model_eval(state, data)
    assert chart_eval is not None
    if kind == "valid":
        assert not cv["probability_errors"]
        assert pipe["auc_roc"] == cv["summary"]["auc_roc"]["mean"] == 1.0
        assert pipe["log_loss"] == cv["summary"]["log_loss"]["mean"] == 0.105361
        assert _build_classifier_calibration(chart_eval)["data"]["positive_class"] == "reject"
    else:
        assert set(cv["probability_errors"]) == {0, 1}
        assert "probability_error" in pipe
        assert not PROBABILITY_METRICS.intersection(cv["summary"])
        assert not PROBABILITY_METRICS.intersection(pipe)
        with pytest.raises(ValueError, match="valid class probabilities"):
            _build_classifier_calibration(chart_eval)
