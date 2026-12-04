"""Shared scale-invariant numerical scoring primitives."""

from __future__ import annotations

import numpy as np

from omniforge.core.exceptions import EvaluationError


def symmetric_mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return sMAPE in percent with an exact zero contribution for double zeros."""
    if not y_true.size:
        return 0.0
    scale = np.maximum(np.abs(y_true), np.abs(y_pred))
    nonzero = scale != 0
    actual = np.divide(y_true, scale, out=np.zeros_like(scale, dtype=float), where=nonzero)
    predicted = np.divide(y_pred, scale, out=np.zeros_like(scale, dtype=float), where=nonzero)
    denominator = np.abs(actual) + np.abs(predicted)
    error = np.divide(
        np.abs(actual - predicted), denominator, out=np.zeros_like(scale, dtype=float), where=nonzero,
    )
    return float(np.mean(error) * 200.0)


def seasonal_mean_absolute_scaled_error(mae: float, history: np.ndarray, period: int) -> float:
    """Scale forecast MAE by observed seasonal-naïve errors at the original lag."""
    if isinstance(period, bool) or not isinstance(period, (int, np.integer)) or period < 1:
        raise EvaluationError("The seasonal period must be a positive integer.")
    train = np.asarray(history, dtype=float).ravel()
    if period >= len(train):
        return float("nan")
    previous, current = train[:-period], train[period:]
    observed = np.isfinite(previous) & np.isfinite(current)
    if not observed.any():
        return float("nan")
    scale = np.mean(np.abs(current[observed] - previous[observed]))
    return float(mae / scale) if scale > 0 and np.isfinite(scale) else float("nan")


def compounded_log_wealth(returns: np.ndarray) -> np.ndarray:
    """Compound simple returns from unit wealth; insolvency is absorbing."""
    continuously_funded = np.asarray(returns, dtype=float).ravel()
    ruined = np.flatnonzero(continuously_funded <= -1.0)
    n_solvent = int(ruined[0]) if len(ruined) else len(continuously_funded)
    wealth = np.full(len(continuously_funded) + 1, -np.inf)
    wealth[0] = 0.0
    wealth[1 : n_solvent + 1] = np.cumsum(np.log1p(continuously_funded[:n_solvent]))
    return wealth
