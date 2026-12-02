"""Recursive lag-feature ML forecasting with heuristic native intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from omniforge.core.exceptions import ForecastingError
from omniforge.core.types import TaskType
from omniforge.models.classical import ClassicalMLModel


class MLForecaster:
    """Recursive lag + rolling + Fourier ML forecaster supporting exogenous regressors."""

    def __init__(
        self,
        algorithm: str = "gradient_boosting",
        *,
        lags: list[int] | None = None,
        seasonal_period: int = 7,
        confidence_level: float = 0.95,
        random_seed: int = 42,
    ) -> None:
        self.algorithm = algorithm
        self.seasonal_period = max(1, int(seasonal_period))
        self.lags = sorted(lags or [1, 2, 3, self.seasonal_period, self.seasonal_period * 2])
        self.confidence_level = float(confidence_level)
        self.random_seed = random_seed
        self._model: ClassicalMLModel | None = None
        self._history: np.ndarray = np.array([], dtype=float)
        self._native_half_width: float = 1.0
        self._native_interval_method: str | None = None
        self._max_lag: int = 1
        self._exog_columns: pd.Index | None = None

    @staticmethod
    def _exog_values(exog: pd.DataFrame, rows: int, columns: pd.Index | None = None) -> np.ndarray:
        if not isinstance(exog, pd.DataFrame) or not exog.columns.is_unique or exog.shape[1] == 0:
            raise ForecastingError("Exogenous regressors must have unique, nonempty DataFrame columns.")
        if len(exog) != rows:
            raise ForecastingError(f"Exogenous regressors must supply exactly {rows} rows.")
        if columns is not None:
            if len(columns) != len(exog.columns) or not columns.isin(exog.columns).all():
                raise ForecastingError("Future exogenous regressors must match the fitted columns.")
            exog = exog.reindex(columns=columns)
        try:
            if any(pd.api.types.is_complex_dtype(dtype) for dtype in exog.dtypes):
                raise ForecastingError("Exogenous regressors must contain finite real numbers.")
            values = exog.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ForecastingError("Exogenous regressors must contain finite real numbers.") from exc
        if not np.isfinite(values).all():
            raise ForecastingError("Exogenous regressors must contain finite real numbers.")
        return np.asarray(values)

    def _make_row(self, hist: np.ndarray, t_idx: int) -> np.ndarray:
        feats: list[float] = []
        for lag in self.lags:
            val = hist[-lag] if len(hist) >= lag else hist[0]
            feats.append(float(val))
        w3 = hist[-min(3, len(hist)) :]
        w7 = hist[-min(self.seasonal_period, len(hist)) :]
        feats.extend(
            [
                float(np.mean(w3)),
                float(np.std(w3)),
                float(np.mean(w7)),
                float(np.std(w7)),
                float(t_idx),
                float(np.sin(2.0 * np.pi * t_idx / max(self.seasonal_period, 2))),
                float(np.cos(2.0 * np.pi * t_idx / max(self.seasonal_period, 2))),
            ]
        )
        return np.asarray(feats, dtype=float)

    def fit(self, y: pd.Series | np.ndarray, exog: pd.DataFrame | None = None) -> MLForecaster:
        """Fit a recursive regressor and estimate the base width of its heuristic native band."""
        s_y = pd.to_numeric(pd.Series(y), errors="coerce").replace([np.inf, -np.inf], np.nan)
        observed = np.flatnonzero(s_y.notna().to_numpy())
        if not len(observed):
            raise ForecastingError("MLForecaster target series contains no finite numeric values.")
        first = int(observed[0])
        arr = s_y.iloc[first:].ffill().to_numpy(dtype=float)
        if exog is not None and (not isinstance(exog, pd.DataFrame) or len(exog) != len(s_y)):
            raise ForecastingError(f"Exogenous regressors must supply exactly {len(s_y)} rows.")
        exog_arr = self._exog_values(exog.iloc[first:], len(arr)) if exog is not None else None
        self._max_lag = min(max(self.lags), max(1, len(arr) // 3))
        self.lags = [lag for lag in self.lags if lag <= self._max_lag] or [1]
        if len(arr) <= self._max_lag + 4:
            raise ForecastingError("Series too short for MLForecaster lag window.")
        self._history = arr.copy()

        rows: list[np.ndarray] = []
        targets: list[float] = []

        for t in range(self._max_lag, len(arr)):
            base = self._make_row(arr[:t], t)
            if exog_arr is not None:
                base = np.concatenate([base, exog_arr[t]])
            rows.append(base)
            targets.append(float(arr[t]))

        X_mat = np.vstack(rows)
        y_vec = np.asarray(targets, dtype=float)

        # Use one-step residuals from a chronological holdout to set the base width.
        # The production model refits all rows; recursive horizon scaling is heuristic.
        alpha = float(np.clip(1.0 - self.confidence_level, 1e-4, 0.5))
        cal_size = max(5, int(len(X_mat) * 0.2))
        if len(X_mat) > cal_size + 10:
            self._native_interval_method = "heuristic_refit_one_step_residual_band"
            cal_model = ClassicalMLModel(
                algorithm=self.algorithm,
                task_type=TaskType.REGRESSION,
                random_seed=self.random_seed,
                track_carbon=False,
            )
            cal_model.fit(X_mat[:-cal_size], y_vec[:-cal_size])
            cal_resid = np.abs(y_vec[-cal_size:] - cal_model.predict(X_mat[-cal_size:]))
            n_cal = len(cal_resid)
            k = min(max(int(np.ceil((n_cal + 1) * (1.0 - alpha))), 1), n_cal)
            self._native_half_width = float(np.partition(cal_resid, k - 1)[k - 1])
        else:
            self._native_interval_method = "heuristic_first_difference_band"
            z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
            self._native_half_width = float(np.std(np.diff(arr), ddof=1)) * z_crit if len(arr) > 2 else 1.0

        self._model = ClassicalMLModel(
            algorithm=self.algorithm,
            task_type=TaskType.REGRESSION,
            random_seed=self.random_seed,
            track_carbon=False,
        )
        self._model.fit(X_mat, y_vec)
        self._exog_columns = exog.columns.copy() if exog is not None else None
        return self

    def predict(self, horizon: int, future_exog: pd.DataFrame | None = None) -> pd.DataFrame:
        """Roll forecasts forward with heuristic bounds, not guaranteed-coverage intervals."""
        if self._model is None:
            raise ForecastingError("MLForecaster must be fitted before predict().")
        h = max(1, int(horizon))
        buffer = list(self._history)
        n_start = len(self._history)
        columns = getattr(self, "_exog_columns", None)
        if columns is None and getattr(self._model, "n_features_in_", 0) > len(self.lags) + 7:
            raise ForecastingError("Refit this model to record its exogenous column schema before forecasting.")
        if columns is not None and future_exog is None:
            raise ForecastingError("Supply future exogenous regressors for every forecast step.")
        if columns is None and future_exog is not None:
            raise ForecastingError("This model was fitted without exogenous regressors.")
        exog_arr = self._exog_values(future_exog, h, columns) if future_exog is not None else None
        preds = np.empty(h, dtype=float)

        for step in range(h):
            row = self._make_row(np.asarray(buffer, dtype=float), n_start + step)
            if exog_arr is not None:
                row = np.concatenate([row, exog_arr[step]])
            yhat = float(self._model.predict(row.reshape(1, -1))[0])
            preds[step] = yhat
            buffer.append(yhat)

        growth = np.sqrt(np.arange(1, h + 1, dtype=float))
        half_w = self._native_half_width * np.minimum(growth, 3.0)
        result = pd.DataFrame(
            {
                "step": np.arange(1, h + 1),
                "yhat": preds,
                "yhat_lower": preds - half_w,
                "yhat_upper": preds + half_w,
            }
        )
        result.attrs["native_interval"] = {
            "method": self._native_interval_method,
            "coverage_guaranteed": False,
            "horizon_scaling": "sqrt_step_capped_at_3",
        }
        return result
