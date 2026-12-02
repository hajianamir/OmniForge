"""Paper-Grade Deep Neural Time-Series Forecasters: N-BEATS (Trend+Seasonality Basis), PatchTST (Patch Transformer), TFT (Gated Quantile Multi-Horizon), LSTM & Residual MLP."""

from __future__ import annotations

from typing import Any, Literal, get_args

import numpy as np
import pandas as pd
from scipy import stats

from omniforge.core.exceptions import ForecastingError
from omniforge.core.types import TaskType
from omniforge.core.utils import is_package_available
from omniforge.models._torch_state import TorchStateMixin
from omniforge.models.deep.mlp import MLPModel
from omniforge.models.deep.rnn_lstm import RecurrentSequenceModel

type DeepForecastArchitecture = Literal["nbeats", "patchtst", "tft", "nbeats_mlp", "lstm", "gru", "rnn"]
_DIRECT_ARCHITECTURES = ("nbeats", "patchtst", "tft")


def _causal_series(y: pd.Series | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trim the unobserved prefix, retain raw outcomes, and fill from past observations."""
    s = pd.to_numeric(pd.Series(y), errors="coerce").replace([np.inf, -np.inf], np.nan)
    observed = np.flatnonzero(s.notna().to_numpy())
    if not len(observed):
        raise ForecastingError("Input time series contains no finite numeric observations.")
    region = s.iloc[observed[0] :]
    return region.ffill().to_numpy(dtype=float), region.to_numpy(dtype=float, na_value=np.nan)


class DeepForecaster(TorchStateMixin):
    """Windowed deep sequence forecaster supporting N-BEATS, PatchTST, TFT, LSTM/GRU & Residual MLP with split conformal calibration."""

    SUPPORTED_ARCHITECTURES: tuple[str, ...] = get_args(DeepForecastArchitecture.__value__)

    def __init__(
        self,
        architecture: str = "nbeats",
        *,
        context_length: int = 24,
        horizon_train: int = 8,
        epochs: int = 50,
        confidence_level: float = 0.95,
        random_seed: int = 42,
    ) -> None:
        self.architecture = architecture.strip().lower()
        if self.architecture not in self.SUPPORTED_ARCHITECTURES:
            raise ForecastingError(
                "Unsupported deep forecast architecture.",
                suggestions=["Choose one of " + ", ".join(self.SUPPORTED_ARCHITECTURES) + "."],
            )
        if not 0 < confidence_level < 1:
            raise ForecastingError("The deep forecast interval level must lie strictly between zero and one.")
        self.context_length = max(6, int(context_length))
        self.horizon_train = max(1, int(horizon_train))
        self.epochs = int(epochs)
        self.confidence_level = float(confidence_level)
        self.random_seed = random_seed
        self._history: np.ndarray = np.array([], dtype=float)
        self._model: Any = None
        self._torch_net: Any = None
        self._mean: float = 0.0
        self._std: float = 1.0
        self._residual_q: float = 1.0
        self._lead_adjustments: list[float | None] = []
        self._calibration_counts: list[int] = []
        self.executed_architecture_: str | None = None
        self.backend_: str | None = None
        self.fallback_reason_: str | None = None
        self._eff_context: int = self.context_length
        self._eff_horizon: int = self.horizon_train

    def _build_backbone(self) -> MLPModel | RecurrentSequenceModel:
        if self.architecture in ("lstm", "gru", "rnn"):
            return RecurrentSequenceModel(
                cell_type=self.architecture,
                hidden_size=24,
                epochs=self.epochs,
                task_type=TaskType.REGRESSION,
                random_seed=self.random_seed,
                track_carbon=False,
            )
        return MLPModel(
            hidden_dims=(64, 32),
            activation="gelu",
            epochs=self.epochs,
            task_type=TaskType.REGRESSION,
            random_seed=self.random_seed,
            track_carbon=False,
        )

    def _build_torch_net(self, L: int, H: int) -> Any:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        arch = self.architecture

        class _NBEATSNet(nn.Module):
            """Oreshkin et al. (ICLR 2020): Doubly Residual Trend Polynomial + Fourier Seasonality Basis Stacks."""

            def __init__(self) -> None:
                super().__init__()
                self.trend_fc = nn.Sequential(nn.Linear(L, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
                self.trend_back = nn.Linear(64, 3)
                self.trend_fore = nn.Linear(64, 3)
                self.seas_fc = nn.Sequential(nn.Linear(L, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
                self.seas_back = nn.Linear(64, 6)
                self.seas_fore = nn.Linear(64, 6)
                t_b = torch.linspace(-1.0, 0.0, L)
                t_f = torch.linspace(0.0, 1.0, H)
                self.register_buffer("T_b", torch.stack([t_b**0, t_b**1, t_b**2], dim=0))
                self.register_buffer("T_f", torch.stack([t_f**0, t_f**1, t_f**2], dim=0))
                self.register_buffer("S_b", torch.stack([torch.cos(2 * np.pi * k * t_b) for k in (1, 2, 3)] + [torch.sin(2 * np.pi * k * t_b) for k in (1, 2, 3)], dim=0))
                self.register_buffer("S_f", torch.stack([torch.cos(2 * np.pi * k * t_f) for k in (1, 2, 3)] + [torch.sin(2 * np.pi * k * t_f) for k in (1, 2, 3)], dim=0))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                ht = self.trend_fc(x)
                b1 = self.trend_back(ht) @ self.T_b
                f1 = self.trend_fore(ht) @ self.T_f
                resid = x - b1
                hs = self.seas_fc(resid)
                f2 = self.seas_fore(hs) @ self.S_f
                out_t: torch.Tensor = f1 + f2
                return out_t

        class _PatchTSTNet(nn.Module):
            """Nie et al. (ICLR 2023): Patch Tokenization + Multi-Head Self-Attention Time-Series Transformer."""

            def __init__(self) -> None:
                super().__init__()
                self.patch_len = max(2, min(4, L // 2))
                self.stride = max(1, self.patch_len // 2)
                self.n_patches = max(1, (L - self.patch_len) // self.stride + 1)
                self.proj = nn.Linear(self.patch_len, 32)
                self.pos = nn.Parameter(torch.randn(1, self.n_patches, 32) * 0.02)
                enc_layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.1)
                self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
                self.head = nn.Linear(self.n_patches * 32, H)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)[:, : self.n_patches, :]
                tok = self.proj(patches) + self.pos[:, : patches.size(1), :]
                z = self.enc(tok).reshape(x.size(0), -1)
                out_p: torch.Tensor = self.head(z)
                return out_p

        class _TFTNet(nn.Module):
            """Lim et al. (2021) Temporal Fusion Transformer: Gated Residual Network + Self-Attention + Quantile head at the configured interval level."""

            def __init__(self) -> None:
                super().__init__()
                self.vsn = nn.Sequential(nn.Linear(L, 32), nn.ELU(), nn.Linear(32, L), nn.Softmax(dim=-1))
                self.grn1 = nn.Linear(1, 32)
                self.lstm = nn.LSTM(32, 32, batch_first=True)
                self.attn = nn.MultiheadAttention(32, 4, batch_first=True)
                self.gate = nn.Sequential(nn.Linear(32, 32), nn.Sigmoid())
                self.norm = nn.LayerNorm(32)
                self.q_head = nn.Linear(32, H * 3)  # [q_lo, q_50, q_hi]

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                w = self.vsn(x)
                xw = (x * w).unsqueeze(-1)
                h = F.elu(self.grn1(xw))
                seq, _ = self.lstm(h)
                att, _ = self.attn(seq, seq, seq)
                fused = self.norm(seq + self.gate(att) * att)
                out_q: torch.Tensor = self.q_head(fused[:, -1, :]).view(x.size(0), H, 3)
                return out_q
        return _NBEATSNet() if arch == "nbeats" else (_PatchTSTNet() if arch == "patchtst" else _TFTNet())

    def _lead_calibration(self, scores: np.ndarray) -> None:
        """Record only achievable order statistics for the genuinely observed leads."""
        from omniforge.evaluation.robustness import split_conformal_quantile

        for lead in scores.T:
            finite = lead[np.isfinite(lead)]
            self._calibration_counts.append(len(finite))
            adjustment, attainable = split_conformal_quantile(finite, 1 - self.confidence_level) if len(finite) else (0.0, False)
            self._lead_adjustments.append(adjustment if attainable else None)

    def _fit_paper_torch_forecaster(self, arr: np.ndarray, observed: np.ndarray) -> bool:
        if self.architecture not in _DIRECT_ARCHITECTURES:
            return False
        if not is_package_available("torch"):
            self.fallback_reason_ = "torch_unavailable"
            return False

        import torch

        torch.manual_seed(self.random_seed)
        L = self._eff_context
        H = min(self.horizon_train, max(1, (len(arr) - L) // 3))
        if len(arr) <= L + H + 4:
            self.fallback_reason_ = "insufficient_direct_training_windows"
            return False
        self._eff_horizon = H
        alpha = 1.0 - self.confidence_level
        n_windows = len(arr) - L - H + 1
        cal_n = max(2, int(n_windows * 0.2))
        has_holdout = n_windows > cal_n + H + 3
        train_end = n_windows - cal_n - H + 1 if has_holdout else n_windows
        scaler_end = L + train_end + H - 1
        self._mean = float(np.mean(arr[:scaler_end]))
        self._std = float(np.std(arr[:scaler_end])) or 1.0
        normalized = (arr - self._mean) / self._std
        windows = np.lib.stride_tricks.sliding_window_view(normalized, L + H)
        X = torch.tensor(windows[:, :L].copy(), dtype=torch.float32)
        y = torch.tensor(windows[:, L:].copy(), dtype=torch.float32)

        arch = self.architecture
        self._torch_build_config = {"L": L, "H": H}
        net = self._build_torch_net(**self._torch_build_config)
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=1e-4)
        quantiles = torch.tensor([alpha / 2.0, 0.5, 1.0 - alpha / 2.0], dtype=torch.float32)
        net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            out = net(X[:train_end])
            if arch == "tft":
                error = y[:train_end].unsqueeze(-1) - out
                loss = torch.mean(torch.maximum(quantiles * error, (quantiles - 1.0) * error))
            else:
                loss = torch.nn.functional.mse_loss(out, y[:train_end])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        net.eval()
        if has_holdout:
            start = n_windows - cal_n
            actual = np.lib.stride_tricks.sliding_window_view(observed, H)[L + start :: H]
            with torch.no_grad():
                predicted = net(X[start::H]).cpu().numpy() * self._std + self._mean
            if arch == "tft":
                ordered = np.sort(predicted, axis=-1)
                scores = np.maximum(ordered[..., 0] - actual, actual - ordered[..., 2])
            else:
                scores = np.abs(predicted - actual)
            self._lead_calibration(scores)
        self._torch_net = net
        self.executed_architecture_ = arch
        self.backend_ = "pytorch"
        return True

    @staticmethod
    def _recursive_points(model: Any, history: np.ndarray, context: int, horizon: int) -> np.ndarray:
        buffer = list(history[-context:])
        result = np.empty(horizon, dtype=float)
        for lead in range(horizon):
            window = np.asarray(buffer[-context:], dtype=float).reshape(1, -1)
            result[lead] = float(window[0, -1]) + float(model.predict(window)[0])
            buffer.append(result[lead])
        return result

    def fit(self, y: pd.Series | np.ndarray) -> DeepForecaster:
        """Fit a deep point forecaster and optionally estimate held-out lead adjustments."""
        arr, observed = _causal_series(y)
        self._eff_context = min(self.context_length, max(6, len(arr) // 3))
        if len(arr) <= self._eff_context + 4:
            raise ForecastingError("Series too short for DeepForecaster context window.")
        self._history = arr.copy()
        self._model = self._torch_net = None
        self._lead_adjustments = []
        self._calibration_counts = []
        self.fallback_reason_ = None
        self.executed_architecture_ = self.backend_ = None
        alpha = 1.0 - self.confidence_level
        if self._fit_paper_torch_forecaster(arr, observed):
            increments = np.diff(arr[:len(arr) - max(2, int((len(arr) - self._eff_context - self._eff_horizon + 1) * 0.2))])
            self._residual_q = float(np.std(increments, ddof=1) * stats.norm.isf(alpha / 2.0))
            return self

        context = self._eff_context
        windows = np.lib.stride_tricks.sliding_window_view(arr, context + 1)
        X, y_delta = windows[:, :-1], windows[:, -1] - windows[:, -2]
        self._eff_horizon = min(self.horizon_train, max(1, len(X) // 5))
        cal_size = max(4, int(len(X) * 0.2))
        train_end = len(X) - cal_size
        increments = y_delta[:train_end] if train_end > 8 else y_delta
        self._residual_q = float(np.std(increments, ddof=1) * stats.norm.isf(alpha / 2.0))
        if train_end > 8:
            cal_model = self._build_backbone()
            cal_model.fit(X[:train_end], y_delta[:train_end])
            expected = self._eff_horizon
            positions = range(context + train_end, len(arr) - expected + 1, expected)
            scores = [
                np.abs(observed[pos : pos + expected] - self._recursive_points(cal_model, arr[:pos], context, expected))
                for pos in positions
            ]
            if scores:
                self._lead_calibration(np.stack(scores))
        self._model = self._build_backbone()
        self._model.fit(X, y_delta)
        self.executed_architecture_ = self.architecture if self.architecture in ("lstm", "gru", "rnn") else "nbeats_mlp"
        self.backend_ = self._model.framework
        return self

    def _torch_predictions(self, horizon: int) -> tuple[np.ndarray, np.ndarray | None]:
        import torch

        buffer = list((self._history - self._mean) / self._std)
        predictions: list[float] = []
        bands: list[np.ndarray] = []
        self._torch_net.eval()
        with torch.no_grad():
            while len(predictions) < horizon:
                window = torch.tensor(np.asarray(buffer[-self._eff_context :], dtype=np.float32).reshape(1, -1))
                direct = np.asarray(self._torch_net(window).cpu().numpy()[0], dtype=float)[:horizon - len(predictions)]
                if self.architecture == "tft":
                    ordered = np.sort(direct, axis=-1)
                    bands.extend(ordered * self._std + self._mean)
                    direct = ordered[:, 1]
                predictions.extend(direct * self._std + self._mean)
                buffer.extend(direct)
        return np.asarray(predictions), np.asarray(bands) if bands else None

    def predict(self, horizon: int) -> pd.DataFrame:
        """Return future points, intervals, and executable backend and interval provenance."""
        h = max(1, int(horizon))
        if self._torch_net is not None:
            point, native = self._torch_predictions(h)
        elif self._model is not None:
            point, native = self._recursive_points(self._model, self._history, self._eff_context, h), None
        else:
            raise ForecastingError("DeepForecaster must be fitted before predict().")

        widths = self._residual_q * np.sqrt(np.arange(1, h + 1, dtype=float))
        low, high = (point - widths, point + widths) if native is None else (native[:, 0].copy(), native[:, 2].copy())
        intervals = []
        alpha = 1.0 - self.confidence_level
        counts = getattr(self, "_calibration_counts", [])
        adjustments = getattr(self, "_lead_adjustments", [])
        for i in range(h):
            n = counts[i] if i < len(counts) else 0
            adjustment = adjustments[i] if i < len(adjustments) else None
            if adjustment is not None:
                if native is not None:
                    low[i], high[i] = min(point[i], low[i] - adjustment), max(point[i], high[i] + adjustment)
                    method = "heldout_leadwise_quantile_residual"
                else:
                    low[i], high[i] = point[i] - adjustment, point[i] + adjustment
                    method = "heldout_leadwise_absolute_error"
            elif native is not None:
                method = "native_quantile_head" if i < self._eff_horizon else "recursive_native_quantile_head"
            else:
                method = "analytical_increment_scale_sqrt_lead"
            intervals.append({
                "lead": i + 1, "method": method, "calibration_outcomes": n,
                "required_rank": int(np.ceil((n + 1) * self.confidence_level)),
                "calibration_status": "applied" if adjustment is not None else "rank_unavailable" if n else "no_observed_calibration_outcomes",
            })
        output = pd.DataFrame({
            "step": np.arange(1, h + 1), "yhat": point, "yhat_lower": low, "yhat_upper": high,
        })
        output.attrs["execution"] = {
            "requested_architecture": self.architecture,
            "executed_architecture": getattr(self, "executed_architecture_", self.architecture if self._torch_net is not None else "nbeats_mlp"),
            "backend": getattr(self, "backend_", "pytorch" if self._torch_net is not None else self._model.framework),
            "fallback_reason": getattr(self, "fallback_reason_", None),
            "context_length": self._eff_context,
            "direct_forecast_horizon": self._eff_horizon if self._torch_net is not None else 1,
        }
        output.attrs["native_interval"] = {
            "method": "deep_leadwise_bands",
            "nominal_level": self.confidence_level,
            "coverage_guaranteed": False,
            "quantile_levels": [alpha / 2.0, 0.5, 1.0 - alpha / 2.0] if native is not None else None,
            "model_refit_after_calibration": self._torch_net is None and bool(counts),
            "by_lead": intervals,
        }
        return output
