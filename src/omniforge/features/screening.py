"""Training-only marginal significance screen for Workbench model inputs."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, f_regression

MAX_REDUNDANT_CORRELATION = 0.90


@dataclass(frozen=True)
class CorrelationExclusion:
    kept: str
    absolute_correlation: float


@dataclass(frozen=True)
class MarginalFeatureScreen:
    """Source-level evidence; categorical indicators are tested as a family."""

    alpha: float
    method: str
    n_tests: int
    adjusted_p_values: dict[str, float | None]

    correlated_with: dict[str, CorrelationExclusion] = field(default_factory=dict)

    @property
    def retained(self) -> list[str]:
        return [
            name for name, p in self.adjusted_p_values.items()
            if p is not None and p < self.alpha and name not in self.correlated_with
        ]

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
            "absolute_pearson_threshold": MAX_REDUNDANT_CORRELATION,
            "correlated_with": {
                name: {"kept": entry.kept, "absolute_correlation": entry.absolute_correlation}
                for name, entry in self.correlated_with.items()
            },
        }


def screen_marginal_features(
    X: pd.DataFrame, y: pd.Series, sources: dict[str, str], *, classification: bool, alpha: float,
) -> MarginalFeatureScreen:
    """Screen encoded predictors on fitting rows only; keep or drop whole source columns.

    A source passes iff any of its encoded terms passes Bonferroni correction
    across the complete candidate family. Marginal tests can miss interactions
    and do not establish causal or conditional importance. Among passing
    sources, keep the most significant first and skip sources highly correlated
    with a kept source (maximum absolute Pearson r across encoded terms).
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
    values = values[:, evaluable]
    with np.errstate(divide="ignore", invalid="ignore"):
        statistics, p_values = (f_classif if classification else f_regression)(values, y.to_numpy())
    n_tests = int(evaluable.sum())
    best_stat: dict[str, float] = {}
    terms: dict[str, list[int]] = {}
    for i, (col, p, stat) in enumerate(zip(X.columns[evaluable], p_values, statistics, strict=True)):
        name = sources[col]
        terms.setdefault(name, []).append(i)
        if np.isfinite(p) and 0 <= p <= 1:
            adjusted = min(1.0, float(p) * n_tests)
            previous = p_by_source[name]
            if previous is None or (adjusted, -float(stat)) < (previous, -best_stat[name]):
                p_by_source[name] = adjusted
                best_stat[name] = float(stat)

    # Rank by target evidence, even when a weaker proxy comes first in the table.
    # F breaks p-value underflow ties; equally ranked inputs use stable names.
    ranked = sorted(
        ((p, -best_stat[name], name) for name, p in p_by_source.items() if p is not None and p < alpha),
    )
    correlated: dict[str, CorrelationExclusion] = {}
    if len(ranked) > 1:
        # Rescale before centering/norm to avoid overflow for large input units.
        values /= np.max(np.abs(values), axis=0)
        values -= values.mean(axis=0)
        norms = np.linalg.norm(values, axis=0)
        values /= np.where(norms > 0, norms, 1.0)
        kept: list[str] = []
        for _, _, name in ranked:
            candidate = values[:, terms[name]]
            for other in kept:
                corr = float(np.max(np.abs(candidate.T @ values[:, terms[other]])))
                if corr >= MAX_REDUNDANT_CORRELATION:
                    correlated[name] = CorrelationExclusion(other, min(corr, 1.0))
                    break
            else:
                kept.append(name)
    return MarginalFeatureScreen(alpha, method, n_tests, p_by_source, correlated)
