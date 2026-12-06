"""Independent numerical verification for an installed Phase 1 wheel.

Requires the existing forecasting extra for statsmodels. The finite sums
for integer beta shapes do not share the production quadrature algorithm.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import binom, bootstrap
from statsmodels.api import OLS

from omniforge.evaluation import bayesian_ab_test, bca_interval, cluster_robust_ols, wild_cluster_bootstrap_test


def _log_beta(a: int, b: int) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def probability_second_wins(a: int, b: int, c: int, d: int) -> float:
    # CDF of Beta(a,b) equals a binomial upper tail with a+b-1 trials.
    # Integrate the tail by mixing each integer binomial atom against Beta(c,d).
    n = a + b - 1
    return math.fsum(math.comb(n, j) * math.exp(_log_beta(c + j, d + n - j) - _log_beta(c, d))
                     for j in range(a, n + 1))


def verify_bayesian(rng: np.random.Generator) -> None:
    for _ in range(80):
        a, b, c, d = (int(v) for v in rng.integers(1, 41, size=4))
        result = bayesian_ab_test(a - 1, a + b - 2, c - 1, c + d - 2)
        p = probability_second_wins(a, b, c, d)
        first = c / (c + d) * probability_second_wins(a, b, c + 1, d)
        second = a / (a + b) * probability_second_wins(a + 1, b, c, d)
        regret = first - second
        assert_allclose((result.probability_second_wins, result.expected_regret_choose_first), (p, regret),
                        rtol=1e-7, atol=2e-9)
    print("80 finite beta-binomial sums verified.")


def verify_cluster_and_bca(rng: np.random.Generator) -> None:
    for i in range(120):
        k = int(rng.integers(6, 25))
        g = np.repeat(np.arange(k), rng.integers(3, 10, size=k))
        x = np.column_stack([np.ones(g.size), rng.standard_normal((g.size, 2))])
        y = x @ np.array([0.2, 0.4, -0.6]) + rng.standard_normal(k)[g] + rng.standard_normal(g.size)
        ref = OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
        j = i % 3
        result = cluster_robust_ols(x, y, g, coefficient=j)
        assert_allclose([result.estimate, result.standard_error, result.statistic, result.p_value, *result.confidence_interval],
                        [ref.params[j], ref.bse[j], ref.tvalues[j], ref.pvalues[j], *ref.conf_int()[j]], rtol=1e-11, atol=1e-13)
    for j in range(40):
        x = rng.lognormal(0, 0.5 + (j % 7) / 10, size=22)
        ref = bootstrap((x,), np.mean, method="BCa", n_resamples=3000, rng=np.random.default_rng(j + 108))
        result = bca_interval(x, np.mean, draws=3000, seed=j + 108)
        assert_allclose([result.lower, result.upper], ref.confidence_interval, rtol=1e-10)
    print("120 statsmodels CR1 and 40 SciPy BCa comparisons verified.")


def verify_wild_calibration(rng: np.random.Generator) -> None:
    # A controlled symmetric null, with few uneven clusters and intracluster
    # correlation. This is a diagnostic, not a general small-cluster claim.
    trials = 240
    k = 8
    groups = np.repeat(np.arange(k), [4, 7, 5, 6, 7, 4, 8, 5])
    alpha = 0.10
    rejection_count = 0
    for _ in range(trials):
        x = np.column_stack([np.ones(groups.size), rng.standard_normal(groups.size)])
        y = 0.5 + rng.standard_normal(k)[groups] + rng.standard_normal(groups.size)
        result = wild_cluster_bootstrap_test(x, y, groups, coefficient=1)
        rejection_count += int(result.p_value < alpha)
    lower, upper = binom.interval(0.999, trials, alpha)
    assert lower <= rejection_count <= upper, (rejection_count, lower, upper)
    print(f"Wild cluster null diagnostic: {rejection_count}/{trials} rejections; binomial reference [{lower:g}, {upper:g}].")


if __name__ == "__main__":
    verify_bayesian(np.random.default_rng(801145))
    verify_cluster_and_bca(np.random.default_rng(881751))
    verify_wild_calibration(np.random.default_rng(829471))
