"""Shared scale-invariant numerical scoring primitives."""

from __future__ import annotations

import numpy as np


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
