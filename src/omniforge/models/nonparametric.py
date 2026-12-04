"""Publication-grade Non-Parametric Analytical Models with explicit mathematical representations.

Provides distribution-free, non-parametric analytical estimators that complement parametric
linear/logistic models and black-box ensembles:

1. :class:`PenalizedSplineGAMModel` — Penalized Natural B-Spline Generalized Additive Model
   ``y_hat = b0 + sum_j f_j(x_j)``, where each smooth non-parametric function ``f_j(x_j)`` is
   represented as an explicit cubic B-spline basis expansion over data-driven quantile knots.
2. :class:`NadarayaWatsonKernelModel` — Gaussian Kernel Nadaraya-Watson local non-parametric
   smoother with cross-validated bandwidth ``h`` and exact analytical kernel ratio formula.
3. :class:`RBFKernelRidgeModel` — Closed-form RKHS Radial Basis Function Kernel Ridge model
   ``y_hat(x) = sum_i alpha_i * exp(-gamma * ||x - c_i||^2)`` with automatic hyperparameter selection.
4. :class:`DistanceWeightedKNNModel` — Inverse-distance weighted local non-parametric estimator
   with cross-validated neighborhood size ``k``.
5. :class:`IsotonicMonotonicModel` — Non-parametric piecewise-constant monotonic regression
   fitted on the strongest Spearman-correlated predictor with explicit step thresholds.
6. :class:`NonParametricAnalyticalSuite` — Head-to-head benchmark comparing all non-parametric
   analytical models against a parametric linear/logistic reference with descriptive CV lift.
"""

from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, root_mean_squared_error
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import SplineTransformer, StandardScaler

from omniforge.core.exceptions import DataValidationError, EvaluationError, FeatureEngineeringError
from omniforge.core.logging import get_logger
from omniforge.core.types import TaskType
from omniforge.data.splitting import LeakageSafeSplitter, SplitConfig, SplitStrategyType
from omniforge.features.inference import WorkbenchInputPreprocessor, nonconstant_predictors
from omniforge.models.base import BaseOmniForgeModel

logger = get_logger(__name__)


def _leak_free_val_split(
    n_samples: int,
    y: np.ndarray,
    *,
    is_clf: bool,
    random_seed: int,
    val_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic shuffled (stratified for classification) train/validation indices."""
    rng = np.random.default_rng(random_seed)
    n_val = max(2, int(round(n_samples * val_fraction)))
    if is_clf:
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) >= 2 and int(np.min(counts)) >= 2:
            tr_parts: list[np.ndarray] = []
            va_parts: list[np.ndarray] = []
            for cls_v in classes:
                cls_idx = np.where(y == cls_v)[0]
                rng.shuffle(cls_idx)
                n_c_val = max(1, min(len(cls_idx) - 1, int(round(len(cls_idx) * val_fraction))))
                va_parts.append(cls_idx[:n_c_val])
                tr_parts.append(cls_idx[n_c_val:])
            return np.concatenate(tr_parts), np.concatenate(va_parts)
    perm = rng.permutation(n_samples)
    cut = max(2, n_samples - n_val)
    return perm[:cut], perm[cut:]


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    val = 1.0 - ss_res / ss_tot
    return float(val) if math.isfinite(val) else 0.0


def _clean_matrix(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return np.asarray(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), dtype=float)


@dataclass(slots=True)
class _ValidationData:
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_validation: pd.DataFrame
    y_validation: np.ndarray


def _tuning_arrays(
    model: BaseOmniForgeModel, X: np.ndarray, y: np.ndarray, kwargs: dict[str, Any], *,
    classification: bool, max_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Use the suite's independently prepared validation scope or standalone defaults."""
    if "tuning_data" not in kwargs:
        train, valid = _leak_free_val_split(len(X), y, is_clf=classification, random_seed=model.random_seed)
        return X[train], y[train], X[valid], y[valid]
    scope = kwargs["tuning_data"]
    if scope is None:
        return None

    trainer = copy(model)
    X_train, names = trainer._prepare_X(scope.X_train, fitting=True)
    trainer.feature_names_ = names
    X_valid, _ = trainer._prepare_X(scope.X_validation, fitting=False)
    y_train, y_valid = scope.y_train, scope.y_validation
    if max_rows is not None:
        rng = np.random.default_rng(model.random_seed)
        if len(X_train) > max_rows:
            sample = rng.choice(len(X_train), size=max_rows, replace=False)
            X_train, y_train = X_train[sample], y_train[sample]
        if len(X_valid) > max_rows:
            sample = rng.choice(len(X_valid), size=max_rows, replace=False)
            X_valid, y_valid = X_valid[sample], y_valid[sample]
    return X_train, y_train, X_valid, y_valid


class PenalizedSplineGAMModel(BaseOmniForgeModel):
    """Non-parametric Penalized B-Spline Generalized Additive Model (GAM) for regression & classification.

    Decomposes predictions into transparent smooth non-linear per-feature functions:
        ``f(x) = beta_0 + f_1(x_1) + f_2(x_2) + ... + f_p(x_p)``
    where each ``f_j(x_j) = sum_{m=1}^{M} w_{jm} B_{jm}(x_j)`` uses penalized B-spline basis
    functions over quantile knots with explicit per-feature effect ranges and non-linearity metrics.
    """

    model_family = "nonparametric_analytical"

    def __init__(
        self,
        *,
        task_type: TaskType = TaskType.REGRESSION,
        n_knots: int = 5,
        degree: int = 3,
        alpha: float = 2.0,
        random_seed: int = 42,
        **kwargs: Any,
    ) -> None:
        is_clf = task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION)
        super().__init__(
            name="NonParametric_SplineGAM_Clf" if is_clf else "NonParametric_SplineGAM",
            task_type=task_type,
            random_seed=random_seed,
            n_knots=n_knots,
            degree=degree,
            alpha=alpha,
            **kwargs,
        )
        self.n_knots = max(3, int(n_knots))
        self.degree = max(1, min(3, int(degree)))
        self.alpha = float(max(1e-4, alpha))
        self._is_clf = is_clf
        self._scaler = StandardScaler()
        self._spline: SplineTransformer | None = None
        self._estimator: Any = None
        self.spline_component_summary_: list[dict[str, Any]] = []
        self.effective_df_: float = 0.0
        self.classes_: np.ndarray = np.array([])

    def _fit(self, X: np.ndarray, y: np.ndarray | None, **kwargs: Any) -> None:
        assert y is not None
        arr = _clean_matrix(X)
        n_samples, n_features = arr.shape
        # Guard knot count on small datasets
        effective_knots = min(self.n_knots, max(3, n_samples // 10))
        effective_degree = min(self.degree, max(1, effective_knots - 1))

        # Select smoothing penalty alpha using the independent tuning partition
        # (StandardScaler and quantile B-spline knots fit strictly on inner training fold)
        best_a = self.alpha
        tuning = None
        if not self._is_clf and n_samples >= 25:
            tuning = _tuning_arrays(self, arr, np.asarray(y, dtype=float), kwargs, classification=False)
        if tuning is not None:
            X_train, y_train, X_valid, y_valid = tuning
            inner_knots = min(self.n_knots, max(3, len(X_train) // 10))
            inner_deg = min(self.degree, max(1, inner_knots - 1))
            sc_in = StandardScaler()
            sp_in = SplineTransformer(
                n_knots=inner_knots,
                degree=inner_deg,
                knots="quantile",
                extrapolation="linear",
                include_bias=False,
            )
            B_tr = np.nan_to_num(sp_in.fit_transform(sc_in.fit_transform(X_train)), nan=0.0, posinf=0.0, neginf=0.0)
            B_va = np.nan_to_num(sp_in.transform(sc_in.transform(X_valid)), nan=0.0, posinf=0.0, neginf=0.0)
            best_mse = float("inf")
            for cand_a in (0.2, 1.0, 5.0, 20.0):
                m_try = Ridge(alpha=cand_a, random_state=self.random_seed)
                m_try.fit(B_tr, y_train)
                pred_v = m_try.predict(B_va)
                mse = float(np.mean((y_valid - pred_v) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_a = cand_a
        self.alpha = best_a

        X_scaled = self._scaler.fit_transform(arr)
        self._spline = SplineTransformer(
            n_knots=effective_knots,
            degree=effective_degree,
            knots="quantile",
            extrapolation="linear",
            include_bias=False,
        )
        B = np.nan_to_num(self._spline.fit_transform(X_scaled), nan=0.0, posinf=0.0, neginf=0.0)
        n_basis_per_feat = B.shape[1] // max(n_features, 1)

        if self._is_clf:
            self._estimator = LogisticRegression(
                C=1.0 / max(self.alpha, 0.05),
                max_iter=1000,
                random_state=self.random_seed,
            )
            self._estimator.fit(B, y)
            self.classes_ = np.asarray(self._estimator.classes_)
            coef_vec = (
                np.mean(np.abs(self._estimator.coef_), axis=0)
                if self._estimator.coef_.ndim > 1
                else np.asarray(self._estimator.coef_, dtype=float).ravel()
            )
            signed_coef = (
                self._estimator.coef_[0]
                if self._estimator.coef_.ndim > 1
                else np.asarray(self._estimator.coef_, dtype=float).ravel()
            )
        else:
            self._estimator = Ridge(alpha=self.alpha, random_state=self.random_seed)
            self._estimator.fit(B, np.asarray(y, dtype=float))
            signed_coef = np.asarray(self._estimator.coef_, dtype=float).ravel()
            coef_vec = np.abs(signed_coef)

        # Effective degrees of freedom: tr(B (B^T B + alpha I)^-1 B^T)
        try:
            bt_b = B.T @ B
            reg = bt_b + self.alpha * np.eye(bt_b.shape[0])
            hat_diag = np.trace(np.linalg.solve(reg, bt_b))
            self.effective_df_ = round(float(max(1.0, hat_diag)), 3)
        except Exception:
            self.effective_df_ = float(B.shape[1])

        # Compute exact per-feature additive spline contribution f_j(x_j)
        feat_names = list(self.feature_names_) if self.feature_names_ else [f"x_{i}" for i in range(n_features)]
        comp_stds: list[float] = []
        raw_summaries: list[dict[str, Any]] = []
        bsplines = getattr(self._spline, "bsplines_", [])

        for j in range(n_features):
            start = j * n_basis_per_feat
            end = min(B.shape[1], (j + 1) * n_basis_per_feat)
            if start >= end:
                continue
            B_j = B[:, start:end]
            w_j = signed_coef[start:end]
            f_j = B_j @ w_j
            f_std = float(np.std(f_j))
            comp_stds.append(f_std)

            # Measure non-linearity via 1 - R^2 of linear fit to f_j(x_j)
            xj = arr[:, j]
            if float(np.std(xj)) > 1e-12 and f_std > 1e-12:
                corr = float(np.corrcoef(xj, f_j)[0, 1])
                corr = corr if math.isfinite(corr) else 0.0
                nonlin_idx = max(0.0, min(1.0, 1.0 - corr * corr))
                direction = "positive" if corr > 0.15 else ("negative" if corr < -0.15 else "non-monotonic / curved")
            else:
                nonlin_idx = 0.0
                direction = "flat"

            # Recover interior knots in original feature scale
            knots_orig: list[float] = []
            if j < len(bsplines):
                raw_t = np.asarray(bsplines[j].t, dtype=float)
                uniq_t = np.unique(raw_t)
                mean_j = float(self._scaler.mean_[j]) if hasattr(self._scaler, "mean_") else 0.0
                scale_j = float(self._scaler.scale_[j]) if hasattr(self._scaler, "scale_") else 1.0
                knots_orig = [round(float(k * scale_j + mean_j), 4) for k in uniq_t]

            raw_summaries.append(
                {
                    "feature": feat_names[j] if j < len(feat_names) else f"x_{j}",
                    "n_basis": int(end - start),
                    "effect_std": round(f_std, 5),
                    "effect_min": round(float(np.min(f_j)), 4),
                    "effect_max": round(float(np.max(f_j)), 4),
                    "nonlinearity_index": round(nonlin_idx, 4),
                    "shape_direction": direction,
                    "basis_l2_norm": round(float(np.linalg.norm(coef_vec[start:end])), 4),
                    "knots": knots_orig[:7],
                }
            )

        total_var = sum(s * s for s in comp_stds) or 1.0
        for item, s in zip(raw_summaries, comp_stds, strict=False):
            item["variance_share_pct"] = round(float((s * s) / total_var * 100.0), 2)
        raw_summaries.sort(key=lambda r: float(r["variance_share_pct"]), reverse=True)
        self.spline_component_summary_ = raw_summaries

    def _predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        assert self._spline is not None and self._estimator is not None
        arr = _clean_matrix(X)
        B = np.nan_to_num(self._spline.transform(self._scaler.transform(arr)), nan=0.0, posinf=0.0, neginf=0.0)
        preds = self._estimator.predict(B)
        return np.asarray(preds) if self._is_clf else np.asarray(preds, dtype=float)

    def _predict_proba(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        if not self._is_clf or self._spline is None or self._estimator is None:
            raise NotImplementedError("predict_proba is only available for classification GAM.")
        arr = _clean_matrix(X)
        B = np.nan_to_num(self._spline.transform(self._scaler.transform(arr)), nan=0.0, posinf=0.0, neginf=0.0)
        return np.asarray(self._estimator.predict_proba(B), dtype=float)


class NadarayaWatsonKernelModel(BaseOmniForgeModel):
    """Non-parametric Nadaraya-Watson Gaussian Kernel Smoother (Regression & Classification).

    Exact analytical kernel estimator:
        ``y_hat(x) = sum_i K_h(x - x_i) * y_i / sum_i K_h(x - x_i)``
        ``K_h(u) = exp(-||u||_2^2 / (2 * h^2))``
    Automatically selects optimal bandwidth ``h`` via Silverman heuristic + holdout cross-validation
    and caps prototype anchors cleanly for fast O(N) inference on large datasets.
    """

    model_family = "nonparametric_analytical"

    def __init__(
        self,
        *,
        task_type: TaskType = TaskType.REGRESSION,
        bandwidth: float | str | None = None,
        max_anchors: int = 800,
        random_seed: int = 42,
        **kwargs: Any,
    ) -> None:
        is_clf = task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION)
        parsed_bw: float | None = None
        if isinstance(bandwidth, (int, float)) and not isinstance(bandwidth, bool) and float(bandwidth) > 0:
            parsed_bw = float(bandwidth)
        super().__init__(
            name="NonParametric_NadarayaWatson_Clf" if is_clf else "NonParametric_NadarayaWatson",
            task_type=task_type,
            random_seed=random_seed,
            bandwidth=parsed_bw,
            max_anchors=max_anchors,
            **kwargs,
        )
        self._is_clf = is_clf
        self._requested_bw: float | None = parsed_bw
        self.max_anchors = max(50, int(max_anchors))
        self._scaler = StandardScaler()
        self._X_anchors: np.ndarray = np.empty((0, 0), dtype=float)
        self._y_anchors: np.ndarray = np.array([])
        self.classes_: np.ndarray = np.array([])
        self.bandwidth_: float = 1.0
        self.effective_df_: float = 1.0
        self.n_anchors_: int = 0

    def _compute_kernel_preds(self, X_query: np.ndarray, X_ref: np.ndarray, y_ref: np.ndarray, bw: float) -> np.ndarray:
        # Pairwise squared Euclidean distance: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        q_norm = np.sum(X_query * X_query, axis=1, keepdims=True)
        r_norm = np.sum(X_ref * X_ref, axis=1, keepdims=True).T
        sq_dists = np.maximum(0.0, q_norm + r_norm - 2.0 * (X_query @ X_ref.T))
        denom = max(2.0 * bw * bw, 1e-8)
        # Log-sum-exp stabilized kernel weights
        logits = -sq_dists / denom
        logits -= np.max(logits, axis=1, keepdims=True)
        W = np.exp(logits)
        w_sum = np.sum(W, axis=1, keepdims=True)
        w_sum = np.where(w_sum <= 1e-12, 1.0, w_sum)
        W_norm = W / w_sum

        if self._is_clf:
            probs = np.zeros((len(X_query), len(self.classes_)), dtype=float)
            for idx_c, cls_v in enumerate(self.classes_):
                indicator = (y_ref == cls_v).astype(float)
                probs[:, idx_c] = W_norm @ indicator
            return probs
        return np.asarray(W_norm @ np.asarray(y_ref, dtype=float), dtype=float)

    def _fit(self, X: np.ndarray, y: np.ndarray | None, **kwargs: Any) -> None:
        assert y is not None
        arr = _clean_matrix(X)
        y_arr = np.asarray(y)
        n, d = arr.shape

        if self._is_clf:
            self.classes_ = np.unique(y_arr)

        # Deterministic subsampling of prototype anchors BEFORE scaling
        if n > self.max_anchors:
            rng = np.random.default_rng(self.random_seed)
            idx = rng.choice(n, size=self.max_anchors, replace=False)
            arr_use = arr[idx]
            y_use = y_arr[idx]
        else:
            arr_use = arr
            y_use = y_arr

        # Silverman-inspired multivariate rule of thumb on standardized features
        silverman = float(max(0.25, (len(arr_use) ** (-1.0 / (d + 4.0))) * math.sqrt(max(d, 1))))

        best_bw = self._requested_bw if self._requested_bw is not None else silverman
        tuning = None
        if self._requested_bw is None and len(arr_use) >= 20:
            tuning = _tuning_arrays(self, arr_use, y_use, kwargs, classification=self._is_clf, max_rows=self.max_anchors)
        if tuning is not None:
            X_train, y_tr, X_valid, y_va = tuning
            sc_in = StandardScaler()
            X_tr = sc_in.fit_transform(X_train)
            X_va = sc_in.transform(X_valid)
            inner_dim = X_train.shape[1]
            inner_bandwidth = max(0.25, (len(X_train) ** (-1.0 / (inner_dim + 4.0))) * math.sqrt(max(inner_dim, 1)))
            candidates = [inner_bandwidth * mult for mult in (0.35, 0.6, 1.0, 1.6, 2.5)]
            best_score = -float("inf")
            for bw in candidates:
                out = self._compute_kernel_preds(X_va, X_tr, y_tr, bw)
                if self._is_clf:
                    pred_cls = self.classes_[np.argmax(out, axis=1)]
                    sc = float(f1_score(y_va, pred_cls, average="weighted", zero_division=0))
                else:
                    sc = _safe_r2(np.asarray(y_va, dtype=float), out)
                if sc > best_score:
                    best_score = sc
                    best_bw = float(bw)

        # Fit final scaler on full training data and store standardized anchors
        X_s = self._scaler.fit_transform(arr)
        X_use = self._scaler.transform(arr_use) if n > self.max_anchors else X_s

        self.bandwidth_ = round(float(best_bw), 4)
        self._X_anchors = X_use
        self._y_anchors = y_use
        self.n_anchors_ = int(len(X_use))

        # Exact smoother matrix trace tr(S) = sum_i K_h(0) / sum_j K_h(x_i - x_j) over all anchors (<= max_anchors)
        try:
            q_n = np.sum(X_use * X_use, axis=1, keepdims=True)
            sq_d = np.maximum(0.0, q_n + q_n.T - 2.0 * (X_use @ X_use.T))
            W_all = np.exp(-sq_d / max(2.0 * best_bw * best_bw, 1e-8))
            row_sums = np.sum(W_all, axis=1)
            self.effective_df_ = round(float(np.sum(1.0 / np.maximum(row_sums, 1.0))), 2)
        except Exception:
            self.effective_df_ = float(max(1.0, math.sqrt(len(X_use))))

    def _predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        arr = _clean_matrix(X)
        X_s = self._scaler.transform(arr)
        out = self._compute_kernel_preds(X_s, self._X_anchors, self._y_anchors, self.bandwidth_)
        if self._is_clf:
            return np.asarray(self.classes_[np.argmax(out, axis=1)])
        return np.asarray(out, dtype=float)

    def _predict_proba(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        if not self._is_clf:
            raise NotImplementedError("predict_proba is only available for classification Nadaraya-Watson.")
        arr = _clean_matrix(X)
        X_s = self._scaler.transform(arr)
        return np.asarray(self._compute_kernel_preds(X_s, self._X_anchors, self._y_anchors, self.bandwidth_), dtype=float)


class RBFKernelRidgeModel(BaseOmniForgeModel):
    """Non-parametric RKHS RBF Kernel Ridge Analytical Model (closed-form dual kernel expansion)."""

    model_family = "nonparametric_analytical"

    def __init__(
        self,
        *,
        alpha: float = 0.5,
        gamma: float | None = None,
        max_anchors: int = 800,
        random_seed: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name="NonParametric_RBFKernelRidge",
            task_type=TaskType.REGRESSION,
            random_seed=random_seed,
            alpha=alpha,
            gamma=gamma,
            max_anchors=max_anchors,
            **kwargs,
        )
        self.alpha = float(max(1e-4, alpha))
        self.gamma = gamma
        self.max_anchors = max(50, int(max_anchors))
        self._scaler = StandardScaler()
        self._estimator: KernelRidge | None = None
        self.fitted_gamma_: float = 0.1
        self.fitted_alpha_: float = self.alpha
        self.n_support_anchors_: int = 0
        self.top_dual_weights_: list[dict[str, Any]] = []

    def _fit(self, X: np.ndarray, y: np.ndarray | None, **kwargs: Any) -> None:
        assert y is not None
        arr = _clean_matrix(X)
        y_arr = np.asarray(y, dtype=float)
        n, d = arr.shape
        if n > self.max_anchors:
            rng = np.random.default_rng(self.random_seed)
            idx = rng.choice(n, size=self.max_anchors, replace=False)
            arr_fit, y_fit = arr[idx], y_arr[idx]
        else:
            arr_fit, y_fit = arr, y_arr

        base_gamma = self.gamma if (self.gamma is not None and self.gamma > 0) else (1.0 / max(float(d), 1.0))
        best_g, best_a = base_gamma, self.alpha
        tuning = None
        if len(arr_fit) >= 25 and self.gamma is None:
            tuning = _tuning_arrays(self, arr_fit, y_fit, kwargs, classification=False, max_rows=self.max_anchors)
        if tuning is not None:
            X_train, y_train, X_valid, y_valid = tuning
            sc_in = StandardScaler()
            X_tr = sc_in.fit_transform(X_train)
            X_va = sc_in.transform(X_valid)
            inner_gamma = 1.0 / max(float(X_train.shape[1]), 1.0)
            best_mse = float("inf")
            for g_mult in (0.25, 1.0, 3.0):
                for a_val in (0.05, 0.5, 2.0):
                    g_try = inner_gamma * g_mult
                    kr = KernelRidge(alpha=a_val, kernel="rbf", gamma=g_try)
                    kr.fit(X_tr, y_train)
                    mse = float(np.mean((y_valid - kr.predict(X_va)) ** 2))
                    if mse < best_mse:
                        best_mse = mse
                        best_g = g_try
                        best_a = a_val

        X_s = self._scaler.fit_transform(arr)
        X_fit = self._scaler.transform(arr_fit) if n > self.max_anchors else X_s

        self.fitted_gamma_ = round(float(best_g), 6)
        self.fitted_alpha_ = round(float(best_a), 5)
        self._estimator = KernelRidge(alpha=best_a, kernel="rbf", gamma=best_g)
        self._estimator.fit(X_fit, y_fit)
        self.n_support_anchors_ = int(len(X_fit))

        dual = np.asarray(self._estimator.dual_coef_, dtype=float).ravel()
        top_idx = np.argsort(np.abs(dual))[::-1][:10]
        self.top_dual_weights_ = [
            {
                "anchor_index": int(i),
                "dual_weight_alpha": round(float(dual[i]), 5),
                "abs_weight": round(float(abs(dual[i])), 5),
                "anchor_target_y": round(float(y_fit[i]), 4),
            }
            for i in top_idx
        ]

    def _predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        assert self._estimator is not None
        arr = _clean_matrix(X)
        return np.asarray(self._estimator.predict(self._scaler.transform(arr)), dtype=float)


class DistanceWeightedKNNModel(BaseOmniForgeModel):
    """Non-parametric inverse-distance weighted k-Nearest Neighbors estimator with automatic k tuning."""

    model_family = "nonparametric_analytical"

    def __init__(
        self,
        *,
        task_type: TaskType = TaskType.REGRESSION,
        n_neighbors: int | None = None,
        random_seed: int = 42,
        **kwargs: Any,
    ) -> None:
        is_clf = task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION)
        super().__init__(
            name="NonParametric_WeightedKNN_Clf" if is_clf else "NonParametric_WeightedKNN",
            task_type=task_type,
            random_seed=random_seed,
            n_neighbors=n_neighbors,
            **kwargs,
        )
        self._is_clf = is_clf
        self._requested_k = n_neighbors
        self._scaler = StandardScaler()
        self._estimator: Any = None
        self.fitted_k_: int = 5

    def _fit(self, X: np.ndarray, y: np.ndarray | None, **kwargs: Any) -> None:
        assert y is not None
        arr = _clean_matrix(X)
        y_arr = np.asarray(y)
        n = len(arr)

        best_k = min(max(1, int(self._requested_k)) if self._requested_k is not None else 5, max(1, n - 1))
        tuning = None
        if self._requested_k is None and n >= 25:
            tuning = _tuning_arrays(self, arr, y_arr, kwargs, classification=self._is_clf)
        if tuning is not None:
            X_train, y_train, X_valid, y_valid = tuning
            sc_in = StandardScaler()
            X_tr = sc_in.fit_transform(X_train)
            X_va = sc_in.transform(X_valid)
            best_k = min(5, max(1, len(X_train) - 1))
            best_score = -float("inf")
            for k in (3, 5, 9, 15):
                if k >= len(X_train):
                    continue
                if self._is_clf:
                    m = KNeighborsClassifier(n_neighbors=k, weights="distance")
                    m.fit(X_tr, y_train)
                    sc = float(f1_score(y_valid, m.predict(X_va), average="weighted", zero_division=0))
                else:
                    m = KNeighborsRegressor(n_neighbors=k, weights="distance")
                    m.fit(X_tr, np.asarray(y_train, dtype=float))
                    sc = _safe_r2(np.asarray(y_valid, dtype=float), m.predict(X_va))
                if sc > best_score:
                    best_score = sc
                    best_k = k

        X_s = self._scaler.fit_transform(arr)
        self.fitted_k_ = int(best_k)
        if self._is_clf:
            self._estimator = KNeighborsClassifier(n_neighbors=best_k, weights="distance")
            self._estimator.fit(X_s, y_arr)
        else:
            self._estimator = KNeighborsRegressor(n_neighbors=best_k, weights="distance")
            self._estimator.fit(X_s, np.asarray(y_arr, dtype=float))

    def _predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        assert self._estimator is not None
        arr = _clean_matrix(X)
        preds = self._estimator.predict(self._scaler.transform(arr))
        return np.asarray(preds) if self._is_clf else np.asarray(preds, dtype=float)

    def _predict_proba(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        if not self._is_clf or self._estimator is None:
            raise NotImplementedError("predict_proba is only available for classification WeightedKNN.")
        arr = _clean_matrix(X)
        return np.asarray(self._estimator.predict_proba(self._scaler.transform(arr)), dtype=float)


class IsotonicMonotonicModel(BaseOmniForgeModel):
    """Non-parametric monotonic piecewise-constant regression on the strongest Spearman predictor."""

    model_family = "nonparametric_analytical"

    def __init__(self, *, random_seed: int = 42, **kwargs: Any) -> None:
        super().__init__(
            name="NonParametric_IsotonicMonotonic",
            task_type=TaskType.REGRESSION,
            random_seed=random_seed,
            **kwargs,
        )
        self._estimator: IsotonicRegression | None = None
        self.driver_index_: int = 0
        self.driver_feature_: str = "x_0"
        self.driver_spearman_rho_: float = 0.0
        self.increasing_: bool = True
        self.step_thresholds_: list[dict[str, float]] = []

    def _fit(self, X: np.ndarray, y: np.ndarray | None, **kwargs: Any) -> None:
        assert y is not None
        arr = _clean_matrix(X)
        y_arr = np.asarray(y, dtype=float)
        n_features = arr.shape[1]
        feat_names = list(self.feature_names_) if self.feature_names_ else [f"x_{i}" for i in range(n_features)]

        best_idx = 0
        best_rho = 0.0
        for j in range(n_features):
            col = arr[:, j]
            if float(np.std(col)) <= 1e-12:
                continue
            rho, _ = stats.spearmanr(col, y_arr)
            if math.isfinite(float(rho)) and abs(float(rho)) > abs(best_rho):
                best_rho = float(rho)
                best_idx = j

        self.driver_index_ = best_idx
        self.driver_feature_ = feat_names[best_idx] if best_idx < len(feat_names) else f"x_{best_idx}"
        self.driver_spearman_rho_ = round(float(best_rho), 4)
        self.increasing_ = best_rho >= 0.0

        self._estimator = IsotonicRegression(increasing=self.increasing_, out_of_bounds="clip")
        self._estimator.fit(arr[:, best_idx], y_arr)

        x_t = np.asarray(getattr(self._estimator, "X_thresholds_", []), dtype=float)
        y_t = np.asarray(getattr(self._estimator, "y_thresholds_", []), dtype=float)
        # Compact representative monotonic curve steps (max 12 knots)
        if len(x_t) > 12:
            pick = np.linspace(0, len(x_t) - 1, 12, dtype=int)
            x_t = x_t[pick]
            y_t = y_t[pick]
        self.step_thresholds_ = [
            {"x_threshold": round(float(xv), 4), "y_hat_step": round(float(yv), 4)}
            for xv, yv in zip(x_t, y_t, strict=False)
        ]

    def _predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        assert self._estimator is not None
        arr = _clean_matrix(X)
        return np.asarray(self._estimator.predict(arr[:, self.driver_index_]), dtype=float)


def _fit_input_schema(
    frame: pd.DataFrame, prepare_workbench_inputs: bool,
) -> tuple[pd.DataFrame, WorkbenchInputPreprocessor | None]:
    if not prepare_workbench_inputs:
        return frame, None
    columns = nonconstant_predictors(frame)
    if not columns:
        raise EvaluationError("No nonconstant predictors remain on a non-parametric training partition.")
    preprocessor = WorkbenchInputPreprocessor(mode="numeric").fit(frame.loc[:, columns])
    return preprocessor.transform(frame), preprocessor


def _selection_score(y: np.ndarray, predictions: np.ndarray, classification: bool) -> tuple[float, float]:
    if np.shape(predictions) != np.shape(y) or pd.isna(predictions).any():
        raise EvaluationError("Non-parametric scoring requires one observed prediction per target.")
    if classification:
        return (
            float(f1_score(y, predictions, average="weighted", zero_division=0)),
            float(accuracy_score(y, predictions)),
        )
    actual = np.asarray(y, dtype=float)
    prediction = np.asarray(predictions, dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise EvaluationError("Non-parametric scoring requires finite outcomes and predictions.")
    return _safe_r2(actual, prediction), float(root_mean_squared_error(actual, prediction))


def prepare_nonparametric_tuning(
    X: pd.DataFrame, controls: pd.DataFrame, y: np.ndarray, *, config: SplitConfig,
    classification: bool, prepare_workbench_inputs: bool,
) -> _ValidationData | None:
    """Fit a tuning input schema on the inner fit partition and apply it to validation."""
    if len(X) < 20:
        return None
    if config.strategy in ("group", "time_series"):
        try:
            split = LeakageSafeSplitter(config).split(controls, target_col="outcome")
        except DataValidationError:
            return None
        if split.audit_report is None or not split.audit_report.passed:
            return None
        train, valid = split.train_indices, split.test_indices
    else:
        train, valid = _leak_free_val_split(
            len(y), y, is_clf=classification and config.strategy == "stratified", random_seed=config.random_seed,
        )
    if len(train) < 2 or len(valid) < 2 or (
        classification and not np.array_equal(np.unique(y[train]), np.unique(y))
    ):
        return None
    if prepare_workbench_inputs and not nonconstant_predictors(X.iloc[train]):
        return None
    X_train, preprocessor = _fit_input_schema(X.iloc[train], prepare_workbench_inputs)
    X_valid = X.iloc[valid] if preprocessor is None else preprocessor.transform(X.iloc[valid])
    return _ValidationData(X_train, y[train], X_valid, y[valid])


class NonParametricAnalyticalSuite:
    """Benchmarks all Non-Parametric Analytical Models against a Parametric Linear/Logistic reference."""

    @staticmethod
    def run(
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        *,
        task_type: TaskType = TaskType.REGRESSION,
        target_name: str = "y",
        cv_folds: int = 5,
        random_seed: int = 42,
        models: list[str] | None = None,
        n_knots: int = 5,
        spline_degree: int = 3,
        bandwidth: float | None = None,
        n_neighbors: int | None = 11,
        rbf_gamma: float | None = None,
        X_test: pd.DataFrame | None = None,
        y_test: pd.Series | np.ndarray | None = None,
        split_strategy: SplitStrategyType = "auto",
        groups: np.ndarray | None = None,
        time_values: np.ndarray | None = None,
        gap: int = 0,
        prepare_workbench_inputs: bool = False,
    ) -> dict[str, Any]:
        """Fit, cross-validate, and extract mathematical equations for all non-parametric analytical models.

        Group and time controls describe development rows in predictor order.
        When ``prepare_workbench_inputs`` is set, each fit learns its own input
        schema and the final schema is returned with the fitted models.
        An external holdout is evaluated after CV selection has been frozen.

        A failed reference leaves successfully scored candidates inspectable, but produces no
        reference score, lift, or champion. A measured zero reference is still comparable.
        """
        import time as _time

        from omniforge.evaluation.equations import ModelEquationExtractor

        t0 = _time.perf_counter()
        is_clf = task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION)
        y_arr = np.asarray(y)
        n = len(X)
        if n < 5 or y_arr.shape != (n,) or pd.isna(y_arr).any():
            raise EvaluationError("Non-parametric evaluation needs at least five rows with observed targets.")
        if isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise EvaluationError("Non-parametric development predictors and targets must have aligned rows.")
        if (X_test is None) != (y_test is None):
            raise EvaluationError("Supply the predictor and outcome holdout together.")
        if X_test is not None and (
            not X_test.columns.equals(X.columns) or not len(X_test) or np.asarray(y_test).shape != (len(X_test),)
            or (isinstance(y_test, pd.Series) and not X_test.index.equals(y_test.index))
        ):
            raise EvaluationError("The holdout needs aligned observed outcomes and the development input schema.")
        k_folds = max(2, min(int(cv_folds), 5, n // 4)) if n >= 12 else 2
        controls = pd.DataFrame({"outcome": y_arr})
        design = split_strategy
        if design == "auto":
            design = "time_series" if time_values is not None else (
                "group" if groups is not None else ("stratified" if is_clf else "random")
            )
        if gap < 0 or (gap and design != "time_series"):
            raise EvaluationError("A nonnegative embargo is supported for chronological validation.")
        group_vector = None
        if design == "group":
            if groups is None or groups.shape != (n,):
                raise EvaluationError("Grouped non-parametric validation requires one group per development row.")
            controls["group"] = pd.Series(groups).astype("string").fillna("__MISSING_GROUP__")
            group_vector = controls["group"].to_numpy()
        if design == "time_series" and time_values is not None:
            if np.shape(time_values) != (n,):
                raise EvaluationError("Chronological non-parametric validation requires one time per development row.")
            controls["time"] = time_values
        config = SplitConfig(
            strategy=design, cv_folds=k_folds, random_seed=random_seed, gap=gap,
            group_col="group" if group_vector is not None else None,
            time_col="time" if "time" in controls else None,
        )
        try:
            splitter, split_groups = LeakageSafeSplitter(config).build_cv_splitter(
                controls, y_arr, is_classification=is_clf, groups=group_vector,
            )
            splits = list(splitter.split(controls, y_arr, split_groups))
        except (DataValidationError, ValueError) as exc:
            raise EvaluationError("The requested non-parametric validation split cannot be constructed.") from exc
        if len(splits) < 2 or any(
            len(tr_i) < 2 or len(va_i) < 2
            or (is_clf and (len(np.unique(y_arr[tr_i])) < 2 or not np.isin(y_arr[va_i], y_arr[tr_i]).all()))
            for tr_i, va_i in splits
        ):
            raise EvaluationError("The non-parametric folds need sufficient rows and training coverage of validation labels.")
        k_folds = len(splits)
        sel = {m.strip().lower() for m in models} if models else None
        bw_val: float | None = float(bandwidth) if bandwidth is not None and bandwidth > 0 else None
        gamma_val: float | None = float(rbf_gamma) if rbf_gamma is not None and rbf_gamma > 0 else None

        if is_clf:
            all_clf: list[tuple[str, str, str, Any]] = [
                ("parametric", "Parametric_LogisticLinear", "Parametric Linear", lambda: _ParametricRefWrapper(is_clf=True, random_seed=random_seed)),
                ("gam_spline", "NonParametric_SplineGAM_Clf", "Non-Parametric Analytical (B-Spline GAM)", lambda: PenalizedSplineGAMModel(task_type=task_type, n_knots=n_knots, degree=spline_degree, random_seed=random_seed)),
                ("nadaraya_watson", "NonParametric_NadarayaWatson_Clf", "Non-Parametric Analytical (Gaussian Kernel)", lambda: NadarayaWatsonKernelModel(task_type=task_type, bandwidth=bw_val, random_seed=random_seed)),
                ("weighted_knn", "NonParametric_WeightedKNN_Clf", "Non-Parametric Analytical (Local k-NN)", lambda: DistanceWeightedKNNModel(task_type=task_type, n_neighbors=n_neighbors, random_seed=random_seed)),
            ]
            candidates: list[tuple[str, str, Any]] = [
                (nm, pdg, fac) for key, nm, pdg, fac in all_clf if key == "parametric" or sel is None or key in sel
            ]
            if len(candidates) == 1:
                candidates = [(nm, pdg, fac) for _, nm, pdg, fac in all_clf]
        else:
            all_reg: list[tuple[str, str, str, Any]] = [
                ("parametric", "Parametric_RidgeLinear", "Parametric Linear", lambda: _ParametricRefWrapper(is_clf=False, random_seed=random_seed)),
                ("gam_spline", "NonParametric_SplineGAM", "Non-Parametric Analytical (B-Spline GAM)", lambda: PenalizedSplineGAMModel(task_type=TaskType.REGRESSION, n_knots=n_knots, degree=spline_degree, random_seed=random_seed)),
                ("nadaraya_watson", "NonParametric_NadarayaWatson", "Non-Parametric Analytical (Gaussian Kernel)", lambda: NadarayaWatsonKernelModel(task_type=TaskType.REGRESSION, bandwidth=bw_val, random_seed=random_seed)),
                ("kernel_ridge_rbf", "NonParametric_RBFKernelRidge", "Non-Parametric Analytical (RKHS Kernel Ridge)", lambda: RBFKernelRidgeModel(gamma=gamma_val, random_seed=random_seed)),
                ("weighted_knn", "NonParametric_WeightedKNN", "Non-Parametric Analytical (Local k-NN)", lambda: DistanceWeightedKNNModel(task_type=TaskType.REGRESSION, n_neighbors=n_neighbors, random_seed=random_seed)),
                ("isotonic", "NonParametric_IsotonicMonotonic", "Non-Parametric Analytical (Isotonic Step)", lambda: IsotonicMonotonicModel(random_seed=random_seed)),
            ]
            candidates = [
                (nm, pdg, fac) for key, nm, pdg, fac in all_reg if key == "parametric" or sel is None or key in sel
            ]
            if len(candidates) == 1:
                candidates = [(nm, pdg, fac) for _, nm, pdg, fac in all_reg]

        leaderboard: list[dict[str, Any]] = []
        fitted_models: dict[str, BaseOmniForgeModel] = {}
        equations: list[dict[str, Any]] = []
        param_score: float | None = None

        fold_inputs: list[tuple[_ValidationData, _ValidationData | None]] = []
        for tr_i, va_i in splits:
            X_tr, preprocessor = _fit_input_schema(X.iloc[tr_i], prepare_workbench_inputs)
            X_va = X.iloc[va_i] if preprocessor is None else preprocessor.transform(X.iloc[va_i])
            inner = prepare_nonparametric_tuning(
                X.iloc[tr_i], controls.iloc[tr_i], y_arr[tr_i], config=config, classification=is_clf,
                prepare_workbench_inputs=prepare_workbench_inputs,
            )
            fold_inputs.append((_ValidationData(X_tr, y_arr[tr_i], X_va, y_arr[va_i]), inner))
        X_fit, final_preprocessor = _fit_input_schema(X, prepare_workbench_inputs)
        final_tuning = prepare_nonparametric_tuning(
            X, controls, y_arr, config=config, classification=is_clf,
            prepare_workbench_inputs=prepare_workbench_inputs,
        )

        def fit_candidate(model: Any, frame: pd.DataFrame, target: np.ndarray, inner: _ValidationData | None) -> None:
            if isinstance(model, BaseOmniForgeModel):
                model.fit(frame, target, tuning_data=inner)
            else:
                model.fit(frame, target)

        for name, paradigm, factory in candidates:
            fold_primary: list[float] = []
            fold_sec: list[float] = []
            try:
                for scope, inner in fold_inputs:
                    m = factory()
                    fit_candidate(m, scope.X_train, scope.y_train, inner)
                    primary, secondary = _selection_score(scope.y_validation, m.predict(scope.X_validation), is_clf)
                    fold_primary.append(primary)
                    fold_sec.append(secondary)

                full_model = factory()
                fit_candidate(full_model, X_fit, y_arr, final_tuning)

                mean_p = round(float(np.mean(fold_primary)), 5)
                std_p = round(float(np.std(fold_primary, ddof=1) if len(fold_primary) > 1 else 0.0), 5)
                mean_s = round(float(np.mean(fold_sec)), 5)
                if not all(math.isfinite(score) for score in (mean_p, std_p, mean_s)):
                    raise EvaluationError(
                        "Non-finite cross-validation scores.",
                        suggestions=["Use finite numeric outcomes and verify that all folds can be evaluated."],
                    )

                row: dict[str, Any] = {
                    "model_name": name,
                    "paradigm": paradigm,
                    "is_nonparametric": not name.startswith("Parametric_"),
                    "primary_metric": "F1 (Weighted)" if is_clf else "R²",
                    "primary_score": mean_p,
                    "cv_std": std_p,
                    "secondary_metric": "Accuracy" if is_clf else "RMSE",
                    "secondary_score": mean_s,
                }
                if hasattr(full_model, "effective_df_"):
                    row["effective_df"] = float(full_model.effective_df_)
                if hasattr(full_model, "bandwidth_"):
                    row["bandwidth_h"] = float(full_model.bandwidth_)
                if hasattr(full_model, "fitted_k_"):
                    row["k_neighbors"] = int(full_model.fitted_k_)
                leaderboard.append(row)
                fitted_models[name] = full_model
                if not row["is_nonparametric"]:
                    param_score = mean_p
            except Exception as exc:
                logger.warning("nonparametric_candidate_failed", model=name, error_type=type(exc).__name__)
                continue

        leaderboard.sort(key=lambda r: float(r["primary_score"]), reverse=True)
        nonparam_best = next((r for r in leaderboard if r["is_nonparametric"]), None)
        comparison_available = param_score is not None and nonparam_best is not None
        X_holdout: pd.DataFrame | None = None
        if X_test is not None:
            try:
                X_holdout = X_test if final_preprocessor is None else final_preprocessor.transform(X_test)
            except (EvaluationError, FeatureEngineeringError, ValueError, TypeError) as exc:
                logger.warning("nonparametric_holdout_schema_failed", error_type=type(exc).__name__)
        if X_test is not None:
            holdout_outcomes = np.asarray(y_test)
            for row in leaderboard:
                try:
                    if X_holdout is None:
                        raise EvaluationError("The fitted input schema could not prepare the holdout.")
                    model = fitted_models[row["model_name"]]
                    first, second = _selection_score(holdout_outcomes, model.predict(X_holdout), is_clf)
                    row.update(holdout_primary_score=round(first, 5), holdout_secondary_score=round(second, 5))
                except Exception as exc:
                    row["holdout_status"] = "unavailable"
                    logger.warning("nonparametric_holdout_score_unavailable", model=row["model_name"], error_type=type(exc).__name__)
        for rank_i, row in enumerate(leaderboard, start=1):
            lift = round(float(row["primary_score"]) - param_score, 5) if param_score is not None else None
            row["rank"] = rank_i
            row["lift_vs_parametric"] = lift
            if param_score is None:
                row["acceptance_status"] = "NOT ASSESSED — PARAMETRIC REFERENCE UNAVAILABLE"
            elif not comparison_available:
                row["acceptance_status"] = "REFERENCE — PARAMETRIC LINEAR"
            elif rank_i == 1:
                row["acceptance_status"] = "ACCEPTED — CHAMPION ANALYTICAL MODEL"
            elif row["is_nonparametric"] and lift is not None and lift > 0.0:
                row["acceptance_status"] = "ACCEPTED — BEATS PARAMETRIC LINEAR"
            elif not row["is_nonparametric"]:
                row["acceptance_status"] = "REFERENCE — PARAMETRIC LINEAR"
            elif float(row["primary_score"]) > 0.0:
                row["acceptance_status"] = "VALIDATED — NON-PARAMETRIC CANDIDATE"
            else:
                row["acceptance_status"] = "REJECTED — BELOW LINEAR REFERENCE"

            m_obj = fitted_models.get(row["model_name"])
            if m_obj is not None:
                eq = ModelEquationExtractor.extract(
                    m_obj,
                    X_reference=X_fit.iloc[: min(len(X_fit), 400)],
                    feature_names=list(X_fit.columns),
                    target_name=target_name,
                )
                eq_d = eq.model_dump()
                eq_d["rank"] = rank_i
                eq_d["paradigm"] = row["paradigm"]
                eq_d["model_paradigm"] = row["paradigm"]
                eq_d["acceptance_status"] = row["acceptance_status"]
                eq_d["primary_metric"] = row["primary_metric"]
                eq_d["primary_score"] = row["primary_score"]
                eq_d["lift_over_naive"] = lift
                criterion = f"{k_folds}-fold CV {row['primary_metric']}"
                reasons = [f"{criterion} = {row['primary_score']:.4f} ± {row['cv_std']:.4f}"]
                if param_score is not None and lift is not None:
                    eq_d["naive_floor_score"] = param_score
                    eq_d["comparison_reference_label"] = "Parametric Linear Reference"
                    eq_d["selection_criterion"] = f"{criterion} vs. Parametric Linear Reference ({param_score:.4f})"
                    reasons.append(f"Lift vs. Parametric Linear Reference = {lift:+.4f}")
                else:
                    eq_d["selection_criterion"] = f"{criterion}; parametric reference unavailable"
                    reasons.append("Comparison not assessed: the parametric reference could not be evaluated.")
                if "effective_df" in row:
                    reasons.append(f"Effective Non-Parametric Degrees of Freedom (EDF) = {row['effective_df']}")
                if "bandwidth_h" in row:
                    reasons.append(f"Cross-Validated Gaussian Kernel Bandwidth h = {row['bandwidth_h']}")
                eq_d["acceptance_reasons"] = reasons
                equations.append(eq_d)

        champion = leaderboard[0] if comparison_available else {}
        best_np_score = float(nonparam_best["primary_score"]) if nonparam_best is not None else None
        lift_vs_param = round(best_np_score - param_score, 5) if best_np_score is not None and param_score is not None else None
        cv_lift_threshold = 0.015
        np_beats_param = lift_vs_param > cv_lift_threshold if lift_vs_param is not None else None
        primary_metric_name = str(leaderboard[0]["primary_metric"]) if leaderboard else ("f1_weighted" if is_clf else "r2")
        if param_score is None:
            linearity_verdict = "Comparison unavailable: the parametric reference could not be evaluated."
        elif lift_vs_param is None:
            linearity_verdict = "Comparison unavailable: no non-parametric candidate could be evaluated."
        else:
            threshold_result = "exceeds" if np_beats_param else "does not exceed"
            linearity_verdict = (
                f"Observed CV lift of {lift_vs_param:+.5f} {primary_metric_name} "
                f"{threshold_result} the heuristic threshold of {cv_lift_threshold:.3f}. "
                "This is a descriptive model comparison, not a statistical test of nonlinearity."
            )

        # Return champion fitted non-parametric model + full dict for Studio 14 supervisory registration
        return {
            "target": target_name,
            "task_type": task_type.value,
            "cv_folds": k_folds,
            "n_samples": int(n),
            "primary_metric": primary_metric_name,
            "elapsed_seconds": round(float(_time.perf_counter() - t0), 3),
            "parametric_reference_score": param_score,
            "parametric_reference_status": "available" if param_score is not None else "unavailable",
            "comparison_status": "available" if comparison_available else "unavailable",
            "champion_model": champion.get("model_name"),
            "best_model_name": nonparam_best["model_name"] if nonparam_best is not None else "",
            "champion_paradigm": champion.get("paradigm"),
            "champion_score": champion.get("primary_score"),
            "best_nonparametric_score": best_np_score,
            "lift_vs_parametric": lift_vs_param,
            "cv_lift_heuristic_threshold": cv_lift_threshold,
            "nonparametric_outperforms_parametric": np_beats_param,
            "linearity_verdict": linearity_verdict,
            "verdict": linearity_verdict,
            "leaderboard": leaderboard,
            "evaluation": {
                "selection_partition": "development_cv",
                "split_strategy": design,
                "gap": gap,
                "n_holdout": 0 if X_test is None else len(X_test),
                "folds": [{
                    "n_train": len(scope.X_train), "n_validation": len(scope.X_validation),
                    "n_tuning_train": len(inner.X_train) if inner is not None else 0,
                    "n_tuning_validation": len(inner.X_validation) if inner is not None else 0,
                } for scope, inner in fold_inputs],
                "final_tuning_validation_rows": len(final_tuning.X_validation) if final_tuning is not None else 0,
            },
            "equations": equations,
            "spline_components": getattr(
                fitted_models.get("NonParametric_SplineGAM_Clf" if is_clf else "NonParametric_SplineGAM"),
                "spline_component_summary_",
                [],
            ),
            "_fitted_models": fitted_models,
            "_input_preprocessor": final_preprocessor,
            "_prepared_holdout": X_holdout,
        }


class _ParametricRefWrapper(BaseOmniForgeModel):
    """Internal standardized Ridge / Logistic reference wrapper for NonParametricAnalyticalSuite."""

    model_family = "parametric_reference"

    def __init__(self, *, is_clf: bool, random_seed: int = 42) -> None:
        super().__init__(
            name="Parametric_LogisticLinear" if is_clf else "Parametric_RidgeLinear",
            task_type=TaskType.BINARY_CLASSIFICATION if is_clf else TaskType.REGRESSION,
            random_seed=random_seed,
        )
        self._is_clf = is_clf
        self._scaler = StandardScaler()
        self._model: Any = (
            LogisticRegression(C=1.0, max_iter=1000, random_state=random_seed)
            if is_clf
            else Ridge(alpha=1.0, random_state=random_seed)
        )

    def _fit(self, X: np.ndarray, y: np.ndarray | None, **kwargs: Any) -> None:
        assert y is not None
        arr = _clean_matrix(X)
        self._model.fit(self._scaler.fit_transform(arr), y)

    def _predict(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        arr = _clean_matrix(X)
        preds = self._model.predict(self._scaler.transform(arr))
        return np.asarray(preds) if self._is_clf else np.asarray(preds, dtype=float)

    def _predict_proba(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
        if not self._is_clf:
            raise NotImplementedError("predict_proba only available for classification.")
        arr = _clean_matrix(X)
        return np.asarray(self._model.predict_proba(self._scaler.transform(arr)), dtype=float)
