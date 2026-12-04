"""Comprehensive evaluation metrics suite for classification, regression, forecasting, clustering, and finance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    calinski_harabasz_score,
    cohen_kappa_score,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)

from omniforge.core.exceptions import EvaluationError
from omniforge.core.numeric_metrics import (
    compounded_log_wealth,
    seasonal_mean_absolute_scaled_error,
    symmetric_mean_absolute_percentage_error,
)
from omniforge.core.tail_risk import empirical_tail_risk
from omniforge.core.types import TaskType
from omniforge.core.utils import model_supports_class_probabilities

_EULER_MASCHERONI = 0.5772156649015329


def _validate_probabilities(proba: np.ndarray | pd.Series | pd.DataFrame) -> tuple[np.ndarray, int, bool]:
    try:
        raw = np.asarray(proba)
        if np.iscomplexobj(raw):
            raise EvaluationError("Probabilities must be real numbers.")
        values = raw.astype(float, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EvaluationError("Probabilities must be real numbers.") from exc
    if values.ndim not in (1, 2) or (values.ndim == 2 and values.shape[1] == 0) or len(values) == 0:
        raise EvaluationError("Expected a non-empty probability vector or matrix.")
    binary_vector = values.ndim == 1 or values.shape[1] == 1
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise EvaluationError("Probabilities must be finite and in [0, 1].")
    if not binary_vector and not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise EvaluationError("Each probability row must sum to one.")
    return values, 2 if binary_vector else values.shape[1], binary_vector


def _probability_label_indices(
    y_true: np.ndarray, n_rows: int, n_classes: int, classes: np.ndarray | list[Any] | None,
) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(y_true)
    if observed.ndim != 1 or len(observed) != n_rows or pd.isna(observed).any():
        raise EvaluationError("Supply one observed label per probability row.")
    try:
        class_order = np.unique(observed) if classes is None else np.asarray(classes)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("Supply valid estimator classes in probability-column order.") from exc
    if class_order.ndim != 1 or len(class_order) != n_classes:
        raise EvaluationError("Supply one class label per probability column in the estimator's order.")
    labels = pd.Index(class_order)
    if not labels.is_unique or labels.hasnans:
        raise EvaluationError("Probability-column class labels must be unique and observed.")
    observed_indices = labels.get_indexer(observed)
    if (observed_indices < 0).any():
        raise EvaluationError("The evaluation labels include a class outside the estimator's class order.")
    return class_order, observed_indices


def _align_labeled_rows(
    values: Any, expected_index: pd.Index | None, expected_rows: int,
) -> Any:
    """Align a labeled permutation; reject ambiguous, missing or foreign row identities."""
    if isinstance(values, (pd.Series, pd.DataFrame)) and expected_index is not None:
        actual = values.index
        if not actual.is_unique or not expected_index.is_unique or len(actual) != len(expected_index):
            raise EvaluationError("Evaluation row identities must be unique and match the requested observations.")
        if not actual.equals(expected_index):
            positions = actual.get_indexer(expected_index)
            if (positions < 0).any():
                raise EvaluationError("Evaluation row identities do not match the requested observations.")
            values = values.iloc[positions]
    try:
        row_count = len(values)
    except TypeError as exc:
        raise EvaluationError("Supply one result per evaluation observation.") from exc
    if row_count != expected_rows:
        raise EvaluationError("Supply one result per evaluation observation.")
    return values


def validate_class_probabilities(
    y_true: np.ndarray | pd.Series, y_proba: np.ndarray | pd.DataFrame | pd.Series, *,
    classes: np.ndarray | list[Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return valid probability columns, their class labels, and the true class indices."""
    observed = np.asarray(y_true)
    if observed.ndim != 1:
        raise EvaluationError("Supply a one-dimensional series of observed classes.")
    y_proba = _align_labeled_rows(y_proba, y_true.index if isinstance(y_true, pd.Series) else None, len(observed))
    proba, n_classes, binary_vector = _validate_probabilities(y_proba)
    if isinstance(y_proba, pd.DataFrame) and classes is None and not binary_vector:
        classes = y_proba.columns.to_numpy()
    class_order, observed_indices = _probability_label_indices(observed, len(proba), n_classes, classes)
    if isinstance(y_proba, pd.DataFrame):
        labels = y_proba.columns
        desired = pd.Index(class_order[-1:] if binary_vector else class_order)
        if not labels.is_unique or len(labels) != len(desired):
            raise EvaluationError("Probability column labels must identify the fitted classes exactly once.")
        positions = labels.get_indexer(desired)
        if (positions < 0).any():
            raise EvaluationError("Probability column labels do not match the fitted classes.")
        proba = proba[:, positions]
    if binary_vector:
        positive = proba.ravel()
        proba = np.column_stack((1.0 - positive, positive))
    return proba, class_order, observed_indices


def is_classification_model(model: Any) -> bool:
    """Determine whether a fitted supervised model produces class labels."""
    task = getattr(model, "task_type", None)
    if task is not None:
        return task in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION)
    return getattr(model, "classes_", None) is not None or model_supports_class_probabilities(model)


def _validate_model_rows(values: Any, expected_rows: int, expected_index: pd.Index | None) -> None:
    if isinstance(values, (pd.Series, pd.DataFrame)) and expected_index is not None and not values.index.equals(expected_index):
        raise EvaluationError("Model output row identities do not match the requested row order.")
    if len(values) != expected_rows:
        raise EvaluationError("Model output must contain exactly one result per requested row.")


def _observed_label_vector(values: Any) -> np.ndarray:
    try:
        labels = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("Model labels must form a one-dimensional vector.") from exc
    if labels.ndim != 1 or len(labels) == 0:
        raise EvaluationError("Model labels must form a non-empty vector with no missing values.")
    if labels.dtype.kind in "US":
        text_type = str if labels.dtype.kind == "U" else bytes
        if not all(isinstance(label, text_type) for label in np.asarray(values, dtype=object)):
            raise EvaluationError("Text class labels cannot be mixed with other label types.")
    if any(
        not pd.api.types.is_scalar(label) or isinstance(label, (complex, np.complexfloating))
        or (isinstance(label, (float, np.floating)) and not np.isfinite(label))
        for label in labels
    ):
        raise EvaluationError("Model labels must be finite scalar values.")
    if pd.isna(labels).any():
        raise EvaluationError("Model labels cannot be missing.")
    return labels


def validate_model_classes(classes: Any) -> np.ndarray:
    """Return the non-empty, unique label sequence fitted by the classifier."""
    if classes is None:
        raise EvaluationError("The fitted classifier does not expose its class labels.")
    order = _observed_label_vector(classes)
    try:
        unique = pd.Index(order).is_unique
    except TypeError as exc:
        raise EvaluationError("Fitted class labels must be scalar values.") from exc
    if not unique:
        raise EvaluationError("Fitted class labels must be unique.")
    return order


def validate_predicted_labels(
    values: Any, *, expected_rows: int, classes: Any, expected_index: pd.Index | None = None,
) -> np.ndarray:
    """Require one observed label from the fitted class support for each requested row."""
    labels = _observed_label_vector(values)
    _validate_model_rows(values, expected_rows, expected_index)
    order = validate_model_classes(classes)
    try:
        label_indices = pd.Index(order).get_indexer(labels)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("Predicted labels must be scalar fitted class labels.") from exc
    if (label_indices < 0).any():
        raise EvaluationError("The predictions contain a label outside the fitted class support.")
    return labels


def validate_model_probabilities(
    prediction: Any, *, expected_rows: int, classes: Any, expected_index: pd.Index | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Require a normalized predict_proba matrix in the fitted class-column order."""
    values, _, _ = _validate_probabilities(prediction)
    _validate_model_rows(prediction, expected_rows, expected_index)
    if isinstance(prediction, pd.DataFrame):
        numeric = all(pd.api.types.is_numeric_dtype(dtype) for dtype in prediction.dtypes)
    else:
        numeric = np.asarray(prediction).dtype.kind in "biuf"
    if not numeric:
        raise EvaluationError("Model probabilities must be real numeric values.")
    order = validate_model_classes(classes)
    if values.ndim != 2 or values.shape[1] != len(order):
        raise EvaluationError("Model probabilities must have one column per fitted class.")
    if len(order) == 1 and not np.allclose(values[:, 0], 1.0, atol=1e-6, rtol=0):
        raise EvaluationError("Each probability row must sum to one.")
    if isinstance(prediction, pd.DataFrame) and not prediction.columns.equals(pd.Index(order)):
        raise EvaluationError("Probability column labels do not match the fitted class order.")
    return values, order


def validate_numeric_predictions(
    values: Any, *, expected_rows: int, expected_index: pd.Index | None = None,
) -> np.ndarray:
    """Require one finite real-valued regression prediction per requested row."""
    raw = _observed_label_vector(values)
    _validate_model_rows(values, expected_rows, expected_index)
    try:
        numeric = np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise EvaluationError("Regression predictions must be finite numbers.") from exc
    if not np.isfinite(numeric).all():
        raise EvaluationError("Regression predictions must be finite numbers.")
    return numeric


class MetricsEvaluator:
    """Computes task-appropriate enterprise evaluation metrics with numerical edge-case safety."""

    @staticmethod
    def classification_metrics(
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
        y_proba: np.ndarray | pd.Series | pd.DataFrame | None = None,
        *,
        classes: np.ndarray | list[Any] | None = None,
    ) -> dict[str, Any]:
        """Score labels and valid probabilities in the supplied estimator class order.

        Pandas predictions are aligned to unique outcome row labels when both
        inputs are labeled. Labeled probability columns are matched by class;
        unlabeled arrays use supplied class order or sorted observed labels.
        A probability vector or single column denotes the second class in
        that order. Binary scores use the greater class label as positive.
        """
        yt = np.asarray(y_true)
        aligned = _align_labeled_rows(y_pred, y_true.index if isinstance(y_true, pd.Series) else None, len(y_true))
        yp = np.asarray(aligned)
        observed_labels = np.unique(yt)
        all_labels = np.unique(np.concatenate([yt, yp])) if len(yt) > 0 else observed_labels

        acc = float(accuracy_score(yt, yp))
        if len(all_labels) >= 2:
            bal_acc = float(balanced_accuracy_score(yt, yp))
            mcc_val = float(matthews_corrcoef(yt, yp))
            kappa_raw = float(cohen_kappa_score(yt, yp))
            kappa_val = kappa_raw if np.isfinite(kappa_raw) else 0.0
            cm_list = confusion_matrix(yt, yp, labels=all_labels).tolist()
        else:
            bal_acc = acc
            mcc_val = 0.0
            kappa_val = 0.0
            cm_list = [[int(len(yt))]]

        metrics: dict[str, Any] = {
            "accuracy": round(acc, 6),
            "balanced_accuracy": round(bal_acc, 6),
            "precision_weighted": round(float(precision_score(yt, yp, average="weighted", zero_division=0)), 6),
            "recall_weighted": round(float(recall_score(yt, yp, average="weighted", zero_division=0)), 6),
            "f1_weighted": round(float(f1_score(yt, yp, average="weighted", zero_division=0)), 6),
            "f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 6),
            "mcc": round(mcc_val, 6),
            "cohen_kappa": round(kappa_val, 6),
            "confusion_matrix": cm_list,
        }

        if y_proba is None:
            return metrics
        try:
            proba, class_order, observed = validate_class_probabilities(y_true, y_proba, classes=classes)
        except EvaluationError as exc:
            metrics["probability_error"] = exc.message
            return metrics

        # Match scikit-learn's float64 log-loss boundary treatment, using each
        # observed label's emitted probability without renormalizing its row.
        eps = np.finfo(proba.dtype).eps
        assigned = proba[np.arange(len(observed)), observed]
        metrics["log_loss"] = round(float(-np.log(np.clip(assigned, eps, 1.0 - eps)).mean()), 6)

        if len(class_order) == 2:
            pos_idx = int(np.argmax(class_order))
            y_bin = (observed == pos_idx).astype(int)
            pos_p = proba[:, pos_idx]
            metrics["brier_score"] = round(float(brier_score_loss(y_bin, pos_p)), 6)
            if len(observed_labels) == 2:
                auc = float(roc_auc_score(y_bin, pos_p))
                metrics["auc_roc"] = round(auc, 6)
                metrics["gini_coefficient"] = round(2.0 * auc - 1.0, 6)
                metrics["auc_pr"] = round(float(average_precision_score(y_bin, pos_p)), 6)
                pos_scores = np.sort(pos_p[y_bin == 1])
                neg_scores = np.sort(pos_p[y_bin == 0])
                grid = np.unique(pos_p)
                cdf_pos = np.searchsorted(pos_scores, grid, side="right") / len(pos_scores)
                cdf_neg = np.searchsorted(neg_scores, grid, side="right") / len(neg_scores)
                metrics["ks_statistic"] = round(float(np.max(np.abs(cdf_pos - cdf_neg))), 6)
        elif len(observed_labels) == len(class_order):
            metrics["auc_roc_ovr"] = round(
                float(roc_auc_score(observed, proba, multi_class="ovr", average="weighted")), 6
            )

        cal = MetricsEvaluator._calibration_summary(proba, class_order, observed, n_bins=10, strategy="uniform")
        for name in ("ece", "mce", "brier_reliability", "brier_resolution"):
            metrics[name] = cal[name]
        return metrics

    @staticmethod
    def evaluate_classifier(
        model: Any, X: pd.DataFrame | np.ndarray, y_true: np.ndarray | pd.Series,
    ) -> dict[str, Any]:
        """Score rows in feature order; labeled outputs must cover that cohort exactly."""
        index = X.index if isinstance(X, pd.DataFrame) else y_true.index if isinstance(y_true, pd.Series) else None
        y_true = _align_labeled_rows(y_true, index, len(X))
        y_pred = _align_labeled_rows(model.predict(X), index, len(X))
        probabilities = None
        try:
            classes = getattr(model, "classes_", None)
            if not model_supports_class_probabilities(model):
                reason = "The estimator provides hard labels without class probabilities."
            elif classes is None:
                reason = "The estimator does not expose a fitted probability-column class order."
            else:
                prediction = model.predict_proba(X)
                if prediction is not None:
                    probabilities = _align_labeled_rows(prediction, index, len(X))
                reason = "The estimator did not emit class probabilities."
        except EvaluationError as exc:
            reason = exc.message
        except Exception:
            reason = "The estimator could not supply class probabilities for these observations."
        if probabilities is not None:
            return MetricsEvaluator.classification_metrics(y_true, y_pred, probabilities, classes=classes)
        metrics = MetricsEvaluator.classification_metrics(y_true, y_pred)
        metrics["probability_error"] = reason
        return metrics

    @staticmethod
    def calibration_metrics(
        y_true: np.ndarray | pd.Series,
        y_proba: np.ndarray | pd.DataFrame | pd.Series,
        *,
        n_bins: int = 10,
        strategy: str = "uniform",
        classes: np.ndarray | list[Any] | None = None,
    ) -> dict[str, Any]:
        """Compute ECE, MCE (Naeini et al. 2015; Guo et al. 2017), and Murphy (1973) Brier decomposition.

        For binary classification, evaluates calibration against the greater class label.
        A vector or single column denotes the second label in ``classes`` order.
        For multiclass ``(N, K)`` probabilities,
        evaluates top-label confidence ``f_i = max_k p_{ik}`` against ``o_i = 1[argmax_k p_{ik} == y_i]``.
        """
        proba, class_order, observed = validate_class_probabilities(y_true, y_proba, classes=classes)
        return MetricsEvaluator._calibration_summary(proba, class_order, observed, n_bins=n_bins, strategy=strategy)

    @staticmethod
    def _calibration_summary(
        proba: np.ndarray, class_order: np.ndarray, observed: np.ndarray, *, n_bins: int, strategy: str,
    ) -> dict[str, Any]:
        n = len(observed)
        if len(class_order) == 2:
            pos_idx = int(np.argmax(class_order))
            conf = proba[:, pos_idx]
            outcomes = (observed == pos_idx).astype(float)
        else:
            # Canonical class order resolves exact probability ties independently
            # of how the estimator orders its columns.
            order = np.argsort(class_order)
            pred_idx = order[np.argmax(proba[:, order], axis=1)]
            conf = proba[np.arange(n), pred_idx]
            outcomes = (pred_idx == observed).astype(float)

        b_cnt = max(2, int(n_bins))
        if strategy == "quantile" and n >= b_cnt:
            edges = np.quantile(conf, np.linspace(0.0, 1.0, b_cnt + 1))
            edges[0] = 0.0
            edges[-1] = 1.0
            edges = np.unique(edges)
            if len(edges) < 2:
                edges = np.array([0.0, 1.0], dtype=float)
        else:
            edges = np.linspace(0.0, 1.0, b_cnt + 1)

        # Assign observations cleanly into [edges[b], edges[b+1]], including 0.0 in bin 0
        bin_ids = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, len(edges) - 2)
        base_rate = float(np.mean(outcomes))
        uncertainty = base_rate * (1.0 - base_rate)
        ece = 0.0
        mce = 0.0
        reliability = 0.0
        resolution = 0.0
        bins_out: list[dict[str, float | int]] = []

        for b in range(len(edges) - 1):
            mask = bin_ids == b
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            avg_conf = float(np.mean(conf[mask]))
            avg_acc = float(np.mean(outcomes[mask]))
            gap = abs(avg_acc - avg_conf)
            weight = cnt / n
            ece += weight * gap
            mce = max(mce, gap)
            reliability += weight * ((avg_conf - avg_acc) ** 2)
            resolution += weight * ((avg_acc - base_rate) ** 2)
            bins_out.append(
                {
                    "bin": int(b),
                    "lower": round(float(edges[b]), 6),
                    "upper": round(float(edges[b + 1]), 6),
                    "count": cnt,
                    "mean_confidence": round(avg_conf, 6),
                    "empirical_accuracy": round(avg_acc, 6),
                    "calibration_gap": round(gap, 6),
                }
            )

        binned_bs = reliability - resolution + uncertainty
        return {
            "ece": round(float(ece), 6),
            "mce": round(float(mce), 6),
            "brier_reliability": round(float(reliability), 6),
            "brier_resolution": round(float(resolution), 6),
            "brier_uncertainty": round(float(uncertainty), 6),
            "binned_brier_score": round(float(binned_bs), 6),
            "reliability_bins": bins_out,
        }

    @staticmethod
    def regression_metrics(
        y_true: np.ndarray, y_pred: np.ndarray, *, n_features: int | None = None
    ) -> dict[str, float]:
        """Compute comprehensive continuous regression metrics."""
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_pred, dtype=float).ravel()
        mse = float(mean_squared_error(yt, yp))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(yt, yp))
        r2 = float(r2_score(yt, yp)) if len(yt) >= 2 else float("nan")
        expl_var = float(explained_variance_score(yt, yp)) if len(yt) >= 2 else float("nan")
        non_zero = yt != 0
        mape = float(np.mean(np.abs((yt[non_zero] - yp[non_zero]) / yt[non_zero])) * 100.0) if np.any(non_zero) else float("nan")
        smape = symmetric_mean_absolute_percentage_error(yt, yp)

        out = {
            "rmse": round(rmse, 6),
            "mae": round(mae, 6),
            "mse": round(mse, 6),
            "median_ae": round(float(median_absolute_error(yt, yp)), 6),
            "r2": round(r2, 6) if np.isfinite(r2) else float("nan"),
            "explained_variance": round(expl_var, 6) if np.isfinite(expl_var) else float("nan"),
            "mape": round(mape, 4),
            "smape": round(smape, 4),
            "max_error": round(float(np.max(np.abs(yt - yp))) if len(yt) > 0 else 0.0, 6),
        }
        if n_features is not None and len(yt) > n_features + 1:
            n = len(yt)
            adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - n_features - 1, 1)
            out["adjusted_r2"] = round(float(adj_r2), 6)
        return out

    @staticmethod
    def forecasting_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        *,
        y_train: np.ndarray | None = None,
        y_lower: np.ndarray | None = None,
        y_upper: np.ndarray | None = None,
        alpha: float = 0.05,
        seasonal_period: int = 1,
    ) -> dict[str, float]:
        """Compute point and probabilistic forecasting metrics (RMSE, MAE, sMAPE, MASE, Winkler)."""
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_pred, dtype=float).ravel()
        mae = float(mean_absolute_error(yt, yp))
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        smape = symmetric_mean_absolute_percentage_error(yt, yp)
        res: dict[str, float] = {"rmse": round(rmse, 6), "mae": round(mae, 6), "smape": round(smape, 4)}

        if y_train is not None:
            res["mase"] = seasonal_mean_absolute_scaled_error(mae, y_train, seasonal_period)

        if (y_lower is None) != (y_upper is None):
            raise EvaluationError("Supply both lower and upper interval bounds.")
        if y_lower is not None and y_upper is not None:
            if not 0 < alpha < 1:
                raise EvaluationError("Interval alpha must be strictly between zero and one.")
            lo = np.asarray(y_lower, dtype=float).ravel()
            hi = np.asarray(y_upper, dtype=float).ravel()
            if len(lo) != len(yt) or len(hi) != len(yt):
                raise EvaluationError(
                    f"y_lower and y_upper must have same length as y_true "
                    f"({len(yt)}), got {len(lo)} and {len(hi)}.",
                    suggestions=['Supply one ordered pair of interval bounds per true observation.'],
                )
            usable = np.isfinite(lo) & np.isfinite(hi)
            inverted = usable & (lo > hi)
            if np.any(inverted):
                n_inv = int(inverted.sum())
                raise EvaluationError(
                    f"Inverted prediction intervals: {n_inv} sample(s) have y_lower > y_upper.",
                    suggestions=["Supply one ordered pair of interval bounds per true observation."],
                )
            res["interval_coverage_n"] = int(np.count_nonzero(usable))
            if usable.any():
                actual, lo, hi = yt[usable], lo[usable], hi[usable]
                res["interval_coverage"] = float(np.mean((actual >= lo) & (actual <= hi)))
                excess = np.maximum(lo - actual, 0.0) + np.maximum(actual - hi, 0.0)
                res["winkler_score"] = float(np.mean(hi - lo + 2.0 * excess / alpha))
            else:
                res["interval_coverage"] = res["winkler_score"] = float("nan")
        return res

    @staticmethod
    def clustering_metrics(
        X: np.ndarray, labels: np.ndarray, *, max_silhouette_samples: int = 4000,
    ) -> dict[str, float | None]:
        """Compute Euclidean internal validity on assigned rows; label -1 is noise."""
        keep = labels != -1
        X, labels = X[keep], labels[keep]
        groups, codes = np.unique(labels, return_inverse=True)
        if not 2 <= len(groups) < len(X) or not np.any(np.ptp(X, axis=0) > 0):
            return {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None}
        sample_size = min(len(X), max_silhouette_samples)
        silhouette = None
        if sample_size > len(groups):
            if sample_size < len(X):
                # Keep at least one member of every group so rare clusters do not
                # disappear from the measured geometry of a random subsample.
                rng = np.random.default_rng(42)
                perm = rng.permutation(len(X))
                _, first_random = np.unique(labels[perm], return_index=True)
                first = perm[first_random]
                other = perm[~np.isin(perm, first)]
                sample = np.concatenate([first, other[:sample_size - len(first)]])
            else:
                sample = np.arange(len(X))
            silhouette = round(float(silhouette_score(X[sample], labels[sample])), 6)
        counts = np.bincount(codes)
        centers = np.zeros((len(groups), X.shape[1]))
        np.add.at(centers, codes, X)
        centers /= counts[:, None]
        distances = np.linalg.norm(X - centers[codes], axis=1)
        ch = round(float(calinski_harabasz_score(X, labels)), 6) if np.any(distances > 0) else None
        center_distances = cdist(centers, centers)
        np.fill_diagonal(center_distances, np.inf)
        db = None
        if np.all(center_distances > 0):
            scatter = np.bincount(codes, weights=distances) / counts
            ratios = (scatter[:, None] + scatter) / center_distances
            db = round(float(np.max(ratios, axis=1).mean()), 6)
        return {
            "silhouette": silhouette,
            "davies_bouldin": db,
            "calinski_harabasz": ch,
        }

    @staticmethod
    def financial_metrics(
        returns: np.ndarray,
        periods_per_year: int = 252,
        *,
        mar: float = 0.0,
        _log_equity: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Compute risk-adjusted financial performance metrics from periodic returns.

        VaR and expected shortfall use signed one-period loss (negative return).

        Uses the authoritative Target Downside Deviation (TDD = sqrt(LPM_2(MAR)))
        defined by Sortino & Price (1994) and Rollinger & Hoffman (2013), dividing
        squared shortfalls below ``mar`` by the full observation count ``N`` rather
        than only the count of losing periods.
        """
        r = np.asarray(returns, dtype=float).ravel()
        r = r[np.isfinite(r)]
        if len(r) == 0:
            return {
                "annualized_return": 0.0,
                "cagr": 0.0,
                "annualized_volatility": 0.0,
                "annualized_downside_deviation": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "calmar_ratio": 0.0,
                "max_drawdown": 0.0,
                "var_95": 0.0,
                "cvar_95": 0.0,
                "probabilistic_sharpe_ratio": 0.0,
            }
        mean_r = float(np.mean(r))
        excess = r - float(mar)
        mean_excess = float(np.mean(excess))
        std_r = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0

        # Target Downside Deviation (Sortino & Price 1994): sqrt((1/N) * sum(min(0, r_i - MAR)^2))
        shortfall = np.minimum(0.0, excess)
        tdd = float(np.sqrt(np.mean(shortfall**2)))

        p_yr = max(int(periods_per_year), 1)
        ann_scale = float(np.sqrt(p_yr))
        sharpe = (mean_excess / std_r) * ann_scale if std_r > 1e-12 else 0.0
        if tdd > 1e-12:
            sortino = (mean_excess / tdd) * ann_scale
        elif mean_excess > 1e-12:
            sortino = float("inf")
        else:
            sortino = 0.0

        # Log-space cumulative equity starting at initial wealth W_0 = 1.0 (log W_0 = 0.0)
        # Trading can supply its equivalent, price-derived path to preserve tiny
        # positive growth factors which round to a simple return of -1.
        log_equity = compounded_log_wealth(r) if _log_equity is None else _log_equity
        log_peaks = np.maximum.accumulate(log_equity)
        max_dd = float(np.min(np.expm1(log_equity - log_peaks)))
        ann_log_growth = float(log_equity[-1]) * (p_yr / len(r))
        with np.errstate(over="ignore"):
            cagr = float(np.expm1(ann_log_growth))

        # Young (1991) Calmar Ratio: CAGR / |MaxDD|
        if abs(max_dd) > 1e-12:
            calmar = cagr / abs(max_dd)
        elif cagr > 1e-12:
            calmar = float("inf")
        else:
            calmar = 0.0

        # Signed loss = negative periodic return. Positive values represent losses.
        _, _, var_95, cvar_95 = empirical_tail_risk(-r)

        psr_info = MetricsEvaluator.deflated_sharpe_ratio(r, benchmark_sr=0.0, n_trials=1, mar=mar)
        return {
            "annualized_return": round(mean_r * p_yr, 6),
            "cagr": round(cagr, 6),
            "annualized_volatility": round(std_r * ann_scale, 6),
            "annualized_downside_deviation": round(tdd * ann_scale, 6),
            "sharpe_ratio": round(float(sharpe), 4) if np.isfinite(sharpe) else float(sharpe),
            "sortino_ratio": round(float(sortino), 4) if np.isfinite(sortino) else float(sortino),
            "calmar_ratio": round(float(calmar), 4) if np.isfinite(calmar) else float(calmar),
            "max_drawdown": round(max_dd, 6),
            "var_95": round(var_95, 6),
            "cvar_95": round(cvar_95, 6),
            "probabilistic_sharpe_ratio": psr_info["probabilistic_sharpe_ratio"],
        }

    @staticmethod
    def deflated_sharpe_ratio(
        returns: np.ndarray,
        *,
        benchmark_sr: float = 0.0,
        n_trials: int = 1,
        trials_sr_std: float | None = None,
        mar: float = 0.0,
    ) -> dict[str, float]:
        """Compute Mertens (2002) Probabilistic Sharpe Ratio & Bailey–López de Prado (2014) Deflated Sharpe Ratio.

        Accounts for non-normal skewness ``gamma_3``, Pearson kurtosis ``gamma_4``, finite sample
        length ``T``, and multiple-testing selection bias across ``n_trials`` candidate strategies.
        ``benchmark_sr`` and ``trials_sr_std`` are expressed in non-annualized per-period Sharpe units.
        """
        r = np.asarray(returns, dtype=float).ravel()
        r = r[np.isfinite(r)]
        t_obs = len(r)
        if t_obs < 3:
            return {
                "non_annualized_sharpe": 0.0,
                "sharpe_std_error": 1.0,
                "expected_max_null_sharpe": float(benchmark_sr),
                "probabilistic_sharpe_ratio": 0.5,
                "deflated_sharpe_ratio": 0.5,
            }
        excess = r - float(mar)
        std_r = float(np.std(excess, ddof=1))
        if std_r <= 1e-12:
            sr_hat = 0.0
            skew_val = 0.0
            kurt_pearson = 3.0
        else:
            sr_hat = float(np.mean(excess) / std_r)
            skew_val = float(stats.skew(excess, bias=False)) if t_obs >= 3 else 0.0
            kurt_pearson = float(stats.kurtosis(excess, fisher=False, bias=False)) if t_obs >= 4 else 3.0
            if not np.isfinite(skew_val):
                skew_val = 0.0
            if not np.isfinite(kurt_pearson):
                kurt_pearson = 3.0

        # Mertens (2002) / Opdyke (2007) exact asymptotic variance of sample Sharpe ratio:
        # Var(SR_hat) = [1 - gamma_3 * SR_hat + ((gamma_4 - 1) / 4) * SR_hat^2] / (T - 1)
        var_num = max(1e-12, 1.0 - skew_val * sr_hat + ((kurt_pearson - 1.0) / 4.0) * (sr_hat**2))
        se_sr = float(np.sqrt(var_num / max(t_obs - 1, 1)))

        z_psr = (sr_hat - float(benchmark_sr)) / max(se_sr, 1e-12)
        psr = float(stats.norm.cdf(z_psr))

        k_trials = max(1, int(n_trials))
        if k_trials <= 1:
            sr_zero = float(benchmark_sr)
            dsr = psr
        else:
            sigma_trials = (
                float(trials_sr_std)
                if (trials_sr_std is not None and trials_sr_std > 0.0)
                else float(np.sqrt(1.0 / max(t_obs - 1, 1)))
            )
            # Bailey & López de Prado (2014, Eq. 8) expected maximum Sharpe under null across K trials
            q1 = float(stats.norm.ppf(1.0 - 1.0 / k_trials))
            q2 = float(stats.norm.ppf(1.0 - 1.0 / (k_trials * np.e)))
            sr_zero = float(benchmark_sr) + sigma_trials * ((1.0 - _EULER_MASCHERONI) * q1 + _EULER_MASCHERONI * q2)
            z_dsr = (sr_hat - sr_zero) / max(se_sr, 1e-12)
            dsr = float(stats.norm.cdf(z_dsr))

        return {
            "non_annualized_sharpe": round(sr_hat, 6),
            "sharpe_std_error": round(se_sr, 6),
            "expected_max_null_sharpe": round(sr_zero, 6),
            "probabilistic_sharpe_ratio": round(psr, 6),
            "deflated_sharpe_ratio": round(dsr, 6),
        }


def evaluate_anomaly_adbench(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    *,
    k: int = 50,
) -> dict[str, float]:
    """Evaluate anomaly detection using ADBench (NeurIPS 2022) standard: AUC-ROC, AUC-PR, and Precision@K."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    yt = np.asarray(y_true, dtype=int)
    sc = np.asarray(anomaly_scores, dtype=float)
    mask = np.isfinite(sc)
    yt = yt[mask]
    sc = sc[mask]
    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return {"auc_roc": float("nan"), "auc_pr": float("nan"), "precision_at_k": float("nan"), "k": float(k)}
    k_eff = max(1, min(k, len(yt)))
    top_k_idx = np.argsort(sc)[::-1][:k_eff]
    p_at_k = float(np.mean(yt[top_k_idx] == 1))
    return {
        "auc_roc": round(float(roc_auc_score(yt, sc)), 6),
        "auc_pr": round(float(average_precision_score(yt, sc)), 6),
        "precision_at_k": round(p_at_k, 6),
        "k": float(k_eff),
    }


class ProbabilityCalibrator:
    """Post-hoc probability calibration via Temperature Scaling (Guo et al. 2017), Platt Scaling, or Isotonic Regression.

    Fit on held-out validation predictions. Probability columns follow the
    estimator's class order. For a vector or single column, values denote the
    probability of the second class. Temperature scaling preserves ordering
    within a probability row, up to clipping and numerical precision.
    """

    def __init__(self, method: str = "temperature") -> None:
        m = method.lower().strip()
        if m not in ("temperature", "platt", "isotonic"):
            raise EvaluationError(f"Unsupported calibration method '{method}'. Choose temperature, platt, or isotonic.")
        self.method = m
        self.temperature_: float = 1.0
        self._classes: np.ndarray = np.empty(0)
        self._is_binary_1d: bool = False
        self._platt: LogisticRegression | None = None
        self._isotonic_models: list[IsotonicRegression] = []
        self._is_fitted: bool = False

    @staticmethod
    def _to_logits(proba: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(proba, dtype=float), 1e-12, 1.0 - 1e-12)
        if p.ndim == 1:
            log_odds = np.log(p / (1.0 - p))
            return np.column_stack([-0.5 * log_odds, 0.5 * log_odds])
        if p.ndim == 2 and p.shape[1] == 1:
            p1 = p.ravel()
            log_odds = np.log(p1 / (1.0 - p1))
            return np.column_stack([-0.5 * log_odds, 0.5 * log_odds])
        row_sums = np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        p_norm = np.clip(p / row_sums, 1e-12, 1.0)
        logits = np.log(p_norm)
        return np.asarray(logits - np.mean(logits, axis=1, keepdims=True))

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return np.asarray(exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-12), dtype=float)

    @property
    def classes_(self) -> np.ndarray:
        """Class labels in the fitted probability-column order."""
        if not self._is_fitted:
            raise EvaluationError("ProbabilityCalibrator must be fitted before reading its class order.")
        return self._classes.copy()

    def fit(
        self, y_val: np.ndarray, proba_val: np.ndarray, *, classes: np.ndarray | list[Any] | None = None,
    ) -> ProbabilityCalibrator:
        """Fit on validation data, using explicit class order when supplied.

        Without `classes`, use the usual sorted estimator order only when
        validation labels cover every probability column. Temperature scaling
        can fit with an absent class if at least two classes are observed and
        the caller supplies the full class order. Platt and isotonic require
        observations for every class.
        """
        pv, n_cols, binary_vector = _validate_probabilities(proba_val)
        class_order, y_idx = _probability_label_indices(y_val, pv.shape[0], n_cols, classes)
        n_observed = len(np.unique(y_idx))
        if n_observed < 2 or (self.method != "temperature" and n_observed != n_cols):
            raise EvaluationError(f"Insufficient validation class coverage for {self.method} calibration.")

        logits = self._to_logits(pv)
        temperature = 1.0
        platt = None
        isotonic_models = []
        if self.method == "temperature":
            def _nll(log_t: float) -> float:
                scaled = logits / np.exp(log_t)
                return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(y_idx)), y_idx]))

            opt = optimize.minimize_scalar(_nll, bounds=(-3.0, 3.5), method="bounded")
            if not opt.success or not np.isfinite(opt.fun):
                raise EvaluationError("Temperature optimization did not converge to a finite solution.")
            temperature = float(np.exp(opt.x))
        elif self.method == "platt":
            platt = LogisticRegression(C=1e4, max_iter=500, random_state=42)
            feat = (logits[:, 1] - logits[:, 0]).reshape(-1, 1) if n_cols == 2 else logits
            platt.fit(feat, y_idx)
        else:
            probs_2d = self._softmax(logits)
            for k in range(n_cols):
                iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
                iso.fit(probs_2d[:, k], (y_idx == k).astype(float))
                isotonic_models.append(iso)

        self._classes = class_order.copy()
        self._is_binary_1d = binary_vector
        self.temperature_ = temperature
        self._platt = platt
        self._isotonic_models = isotonic_models
        self._is_fitted = True
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        """Transform probabilities in the class order and representation used during fit."""
        if not self._is_fitted:
            raise EvaluationError("ProbabilityCalibrator must be fitted before transform().")
        pv, n_cols, binary_vector = _validate_probabilities(proba)
        if n_cols != len(self._classes) or binary_vector != self._is_binary_1d:
            raise EvaluationError("The probability schema differs from the fitted calibration input.")
        logits = self._to_logits(pv)

        if self.method == "temperature":
            cal_2d = self._softmax(logits / self.temperature_)
        elif self.method == "platt":
            assert self._platt is not None
            feat = (logits[:, 1] - logits[:, 0]).reshape(-1, 1) if n_cols == 2 else logits
            cal_2d = np.asarray(self._platt.predict_proba(feat), dtype=float)
        else:
            probs_2d = self._softmax(logits)
            stacked = np.column_stack([iso.transform(probs_2d[:, k]) for k, iso in enumerate(self._isotonic_models)])
            cal_2d = stacked / stacked.sum(axis=1, keepdims=True)

        return np.asarray(cal_2d[:, 1] if binary_vector else cal_2d, dtype=float)

    def fit_transform(
        self, y_val: np.ndarray, proba_val: np.ndarray, *, classes: np.ndarray | list[Any] | None = None,
    ) -> np.ndarray:
        """Fit on validation predictions and return calibrated validation probabilities."""
        return self.fit(y_val, proba_val, classes=classes).transform(proba_val)
