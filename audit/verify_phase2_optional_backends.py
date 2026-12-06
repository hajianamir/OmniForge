"""Seeded recovery/accuracy benchmarks for the installed Phase 2 SDK wheel.

Install the hash-locked real backends before running. These fixtures test
recovery in a known model, not universal identifiability or coverage claims.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from omniforge.causal import discover_causal_graph, fit_honest_causal_forest


def verify_discovery() -> None:
    """Sample independent complete linear SEMs and shuffle variable order."""
    truth = {("a", "c"), ("b", "c"), ("c", "d")}
    for method in ("pc", "ges", "notears", "dagma"):
        distances = []
        for seed in range(70_000, 70_012):
            rng = np.random.default_rng(seed)
            x = rng.normal(size=(8_000, 4))
            x[:, 2] += 1.45 * x[:, 0] - 1.1 * x[:, 1]
            x[:, 3] += 0.96 * x[:, 2]
            order = rng.permutation(4)
            fit = discover_causal_graph(pd.DataFrame(x[:, order], columns=np.array(list("abcd"))[order]), method=method)
            distances.append(len(truth ^ set(fit.directed)) + len(fit.undirected))
        print(f"{method}: disagreement counts across 12 independently seeded, permuted SEMs: {distances}")
        assert np.mean(distances) <= 0.25


def verify_forest() -> None:
    """Compare CATE predictions on unseen covariates with a known linear effect."""
    errors = []
    grid = np.column_stack([np.linspace(-0.85, 0.85, 31), np.zeros((31, 2))])
    expected = 1 + 1.4 * grid[:, 0]
    for index in range(18):
        rng = np.random.default_rng(70_300 + index)
        x = rng.uniform(-1, 1, (2_200, 3))
        t = rng.binomial(1, 0.5, len(x))
        y = x[:, 1] + t * (1 + 1.4 * x[:, 0]) + rng.normal(0, 0.45, len(x))
        fit = fit_honest_causal_forest(x, t, y, design="randomized", random_seed=index)
        errors.append(float(np.mean(np.abs(fit.predict(grid) - expected))))
    print(f"GRF: mean held-out CATE MAE {np.mean(errors):.6f}, max {max(errors):.6f} across 18 SEMs")
    assert max(errors) < 0.25


if __name__ == "__main__":
    verify_discovery()
    verify_forest()
