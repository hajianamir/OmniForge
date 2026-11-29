"""Training-only marginal significance screen for Workbench model inputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, f_regression


@dataclass(frozen=True)
class MarginalFeatureScreen:
    """Source-level evidence; categorical indicators are tested as a family."""

    alpha: float
    method: str
    n_tests: int
    adjusted_p_values: dict[str, float | None]

    @property
    def retained(self) -> list[str]:
        return [name for name, p in self.adjusted_p_values.items() if p is not None and p < self.alpha]

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "correction": "bonferroni",
            "alpha": self.alpha,
            "n_tests": self.n_tests,
            "retained": self.retained,
            "excluded": [name for name, p in self.adjusted_p_values.items() if p is not None and p >= self.alpha],
            "not_evaluable": [name for name, p in self.adjusted_p_values.items() if p is None],
            "adjusted_p_values": self.adjusted_p_values,
        }


def screen_marginal_features(
    X: pd.DataFrame, y: pd.Series, sources: dict[str, str], *, classification: bool, alpha: float,
) -> MarginalFeatureScreen:
    """Screen encoded predictors on fitting rows only; keep or drop whole source columns.

    A source passes iff any of its encoded terms passes Bonferroni correction
    across the complete candidate family. Marginal tests can miss interactions
    and do not establish causal or conditional importance.
    """
    p_by_source: dict[str, float | None] = dict.fromkeys(sources.values())
    method = "anova_f" if classification else "linear_f"
    counts = y.value_counts()
    if len(y) < 3 or len(counts) < 2 or (classification and int(counts.min()) < 2):
        return MarginalFeatureScreen(alpha, method, 0, p_by_source)
    values = X.to_numpy(dtype=float)
    evaluable = np.isfinite(values).all(axis=0) & np.any(values != values[0], axis=0)
    if not evaluable.any():
        return MarginalFeatureScreen(alpha, method, 0, p_by_source)
    # Perfect class separation gives F=inf and a valid p=0.
    with np.errstate(divide="ignore", invalid="ignore"):
        _, p_values = (f_classif if classification else f_regression)(values[:, evaluable], y.to_numpy())
    n_tests = int(evaluable.sum())
    for col, p in zip(X.columns[evaluable], p_values, strict=True):
        if np.isfinite(p) and 0 <= p <= 1:
            name = sources[col]
            adjusted = min(1.0, float(p) * n_tests)
            previous = p_by_source[name]
            p_by_source[name] = adjusted if previous is None else min(previous, adjusted)
    return MarginalFeatureScreen(alpha, method, n_tests, p_by_source)
