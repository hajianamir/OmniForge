"""Independent oracles for held-out comparisons and row/cluster resampling."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
import pandas as pd
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.stats import bootstrap, norm, t
from sklearn.metrics import roc_auc_score

from omniforge.core.exceptions import DataValidationError
from omniforge.evaluation._inference_inputs import Alternative
from omniforge.evaluation.bootstrap import bca_interval, cluster_bootstrap_interval
from omniforge.evaluation.cluster_inference import cluster_robust_ols, wild_cluster_bootstrap_test
from omniforge.evaluation.holdout_inference import delong_auc_test, paired_permutation_test


@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
@pytest.mark.parametrize("grouped", [False, True])
def test_swap_inference_agrees_with_cartesian_exchangeability_oracle(alternative: Alternative, grouped: bool) -> None:
    y = np.array([0., 1., 0., 1., 1., 0.])
    a, b = np.array([0., 4., 1., 3., 5., 2.]), np.array([2., 1., 3., 4., 2., 0.])
    group = np.array(["b", "a", "b", "c", "c", "b"]) if grouped else np.arange(y.size)
    universe = set(group)
    selected = paired_permutation_test(y, a, b, metric=roc_auc_score, clusters=group if grouped else None,
                                       alternative=alternative)
    observed = roc_auc_score(y, a) - roc_auc_score(y, b)
    deltas = []
    for vector in product([0, 1], repeat=len(universe)):
        weight = dict(zip(universe, vector, strict=True))
        af, bf = zip(*[(b[i], a[i]) if weight[g] else (a[i], b[i]) for i, g in enumerate(group)], strict=True)
        deltas.append(roc_auc_score(y, af) - roc_auc_score(y, bf))
    tail = sum((abs(v) >= abs(observed) if alternative == "two-sided" else
                v <= observed if alternative == "less" else v >= observed) for v in deltas)
    assert selected.difference == pytest.approx(observed)
    assert selected.exact and selected.permutations == len(deltas)
    assert selected.extreme_permutations == tail and selected.p_value == tail / len(deltas)


def test_monte_carlo_swaps_use_local_seed_and_never_return_zero() -> None:
    y = [1, 1, 1, 1, 1, 1]
    a, b = [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]
    result = paired_permutation_test(y, a, b, metric=lambda y, p: np.mean((y - p)**2),
                                     exact_max_units=0, draws=3, seed=89, alternative="less")
    assert not result.exact and result.extreme_permutations == 0
    assert result.p_value == 0.25
    assert result == paired_permutation_test(y, a, b, metric=lambda y, p: np.mean((y - p)**2),
                                             exact_max_units=0, draws=3, seed=89, alternative="less")


@given(rows=st.lists(st.tuples(st.integers(0, 5), st.integers(0, 5)), min_size=6, max_size=38))
@example(rows=[(4, 2), (2, 4), (3, 3), (1, 2), (2, 1), (0, 2), (1, 5), (4, 3)])
@settings(max_examples=100, derandomize=True)
def test_delong_agrees_with_explicit_mann_whitney_kernel(rows: list[tuple[int, int]]) -> None:
    a, b = np.asarray(rows).T
    y = np.arange(len(rows)) % 2 == 0

    def kernel(values: np.ndarray) -> np.ndarray:
        positives = values[y, None]
        negatives = values[~y][None, :]
        return (positives > negatives) + 0.5 * (positives == negatives)

    ka, kb = kernel(a), kernel(b)
    k = ka - kb
    var = k.mean(axis=1).var(ddof=1) / k.shape[0] + k.mean(axis=0).var(ddof=1) / k.shape[1]
    if np.ptp(k.mean(axis=1)) <= 1e-15 and np.ptp(k.mean(axis=0)) <= 1e-15:
        with pytest.raises(DataValidationError, match="variance"):
            delong_auc_test(y, a, b)
    else:
        result = delong_auc_test(y, a, b)
        expected = float(k.mean())
        assert (result.first_auc, result.second_auc) == pytest.approx((ka.mean(), kb.mean()))
        assert result.standard_error == pytest.approx(math.sqrt(var))
        assert result.difference == pytest.approx(expected, abs=1e-15)
        assert result.p_value == pytest.approx(2 * norm.sf(abs(expected) / math.sqrt(var)))
        radius = norm.ppf(0.975) * math.sqrt(var)
        assert result.confidence_interval == pytest.approx((expected - radius, expected + radius))
        assert (result.confidence_level, result.positives, result.negatives) == (0.95, k.shape[0], k.shape[1])
        assert delong_auc_test(y[::-1], b[::-1], a[::-1]).difference == pytest.approx(-expected, abs=1e-15)


def test_degenerate_or_misaligned_inputs_fail_without_dropping_rows() -> None:
    y = pd.Series([0, 1, 0, 1])
    with pytest.raises(DataValidationError, match="same unique index"):
        delong_auc_test(y, y.iloc[::-1], y)
    with pytest.raises(DataValidationError, match="aligned observations"):
        delong_auc_test(y.to_list(), [1, 2], [1, 2])
    with pytest.raises(DataValidationError, match="binary truth"):
        delong_auc_test([0, 1, 2, 0], [0, 1, 2, 3], [3, 2, 1, 0])
    with pytest.raises(DataValidationError, match="variance"):
        delong_auc_test(y, y, y)
    with pytest.raises(DataValidationError, match="variance"):
        delong_auc_test([0, 1, 0, 1, 1, 0], [0, 1, 0, 1, 1, 0], [0] * 6)
    with pytest.raises(DataValidationError, match="lose precision"):
        delong_auc_test([0, 1, 0, 1], np.array([1, 2**62 + 1, 1, 2**62], dtype=np.int64), [2, 3, 4, 5])
    with pytest.raises(DataValidationError, match="metric is undefined"):
        paired_permutation_test(y, y, y, metric=lambda *_: float("nan"))
    with pytest.raises(DataValidationError, match="Cluster identifiers"):
        paired_permutation_test(y, y, y, metric=roc_auc_score, clusters=pd.Series([1, 1, None, 2]))


def test_bca_matches_scipy_on_skewed_data_and_uses_rows_of_matrices() -> None:
    x = np.array([0.4, 1.2, 0.1, 0.8, 2.5, 0.3, 3.4, 7.2, 0.6])
    rng = np.random.default_rng(829)
    oracle = bootstrap((x,), np.mean, method="BCa", n_resamples=4000, rng=rng)
    result = bca_interval(np.column_stack([x, x + 2]), lambda rows: np.mean(rows[:, 1]) - 2, draws=4000, seed=829)
    # Use the exact statistic and numeric representation used by the external oracle for the parity check.
    aligned = bca_interval(x, np.mean, draws=4000, seed=829)
    assert (aligned.lower, aligned.upper) == pytest.approx(tuple(oracle.confidence_interval), abs=1e-12)
    assert result.estimate == pytest.approx(aligned.estimate)
    assert (result.lower, result.upper) == pytest.approx((aligned.lower, aligned.upper), abs=0.02)
    assert aligned.acceleration is not None and aligned.acceleration > 0
    assert aligned.quantile_levels != pytest.approx((0.025, 0.975))


def test_cluster_bootstrap_copies_all_rows_and_repeats_entire_unequal_clusters() -> None:
    x = np.array([10, 31, 20, 40, 80, 19, 20])
    group = np.array(["A", "Z", "A", "Q", "Z", "A", "Q"])
    rng = np.random.default_rng(17)
    labels = ["A", "Z", "Q"]
    oracle = [np.mean([v for code in row for v in x[group == labels[code]]]) for row in rng.integers(3, size=(800, 3))]
    interval = cluster_bootstrap_interval(x, group, np.mean, draws=800, seed=17, confidence=0.9)
    assert interval.estimate == pytest.approx(x.mean())
    assert (interval.lower, interval.upper) == pytest.approx(np.quantile(oracle, [0.05, 0.95]))
    assert interval.units == 3 and interval.method == "cluster_percentile"
    assert interval.quantile_levels == pytest.approx((0.05, 0.95))

    # A denser distribution ensures that changing percentile levels actually
    # changes the returned bounds, not just their metadata in a discrete case.
    more = np.array([0., 1.3, 3.1, 7.2, 14.6, 28.9])
    generated = np.random.default_rng(81).integers(6, size=(1800, 6))
    reference = np.quantile(more[generated].mean(axis=1), [0.05, 0.95])
    dense = cluster_bootstrap_interval(more, np.arange(6), np.mean, confidence=0.9, draws=1800, seed=81)
    assert (dense.lower, dense.upper) == pytest.approx(reference)


def test_bootstrap_declines_undefined_and_unresolved_intervals() -> None:
    with pytest.raises(DataValidationError, match="constant jackknife"):
        bca_interval([2, 2, 2], np.mean, draws=100)
    with pytest.raises(DataValidationError, match="Monte Carlo resolution"):
        cluster_bootstrap_interval([1, 2, 3], [0, 1, 2], np.mean, draws=100, confidence=0.9999)
    with pytest.raises(DataValidationError, match="at least 3 independent clusters"):
        cluster_bootstrap_interval([1, 2, 3], [0, 1, 1], np.mean, draws=100)


def _panel() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(615)
    groups = np.repeat(np.arange(6), [4, 6, 5, 4, 7, 3])
    x = np.column_stack([np.ones(groups.size), rng.normal(size=(groups.size, 2))])
    y = x @ np.array([1., 0.35, -.7]) + rng.normal(size=6)[groups] + rng.normal(size=groups.size)
    return x, y, groups


def _cr1(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    res = y - x @ beta
    units = len(set(groups))
    scores = np.stack([x[groups == g].T @ res[groups == g] for g in range(units)])
    covariance = units / (units - 1) * (len(y) - 1) / (len(y) - x.shape[1]) * bread @ scores.T @ scores @ bread
    return beta, np.sqrt(np.diag(covariance))


def test_cr1_and_exhaustive_wild_t_match_explicit_restricted_and_unrestricted_refits() -> None:
    x, y, groups = _panel()
    null = 0.19
    beta, se = _cr1(x, y, groups)
    ordinary = cluster_robust_ols(x, y, groups, coefficient=1, null=null)
    observed = (beta[1] - null) / se[1]
    assert ordinary.estimate == pytest.approx(beta[1])
    assert ordinary.standard_error == pytest.approx(se[1])
    assert ordinary.degrees_of_freedom == 5
    assert ordinary.p_value == pytest.approx(2 * t.sf(abs(observed), 5))
    x0 = x[:, [0, 2]]
    y0 = y - null * x[:, 1]
    fit0 = x0 @ np.linalg.lstsq(x0, y0, rcond=None)[0] + null * x[:, 1]
    draws = [fit0 + (y - fit0) * np.asarray(w)[groups] for w in product([-1, 1], repeat=6)]
    ref = [_cr1(x, ystar, groups) for ystar in draws]
    count = sum(abs((coef[1] - null) / std[1]) >= abs(observed) - 1e-13 for coef, std in ref)
    result = wild_cluster_bootstrap_test(x, y, groups, coefficient=1, null=null)
    assert result.enumerated and result.draws == len(draws)
    assert result.extreme_draws == count and result.p_value == count / len(draws)
    assert result.null_bootstrap_standard_error == pytest.approx(np.std([coef[1] for coef, _ in ref]))
    mc = wild_cluster_bootstrap_test(x, y, groups, coefficient=1, null=null, enumerate_max_clusters=0, draws=127)
    assert not mc.enumerated and mc.p_value == (mc.extreme_draws + 1) / 128
    assert mc.null_bootstrap_standard_error == result.null_bootstrap_standard_error
    assert mc == wild_cluster_bootstrap_test(x, y, groups, coefficient=1, null=null, enumerate_max_clusters=0, draws=127)


def test_cluster_ols_degenerate_designs_and_misalignment_fail() -> None:
    x, y, groups = _panel()
    with pytest.raises(DataValidationError, match="full column-rank"):
        cluster_robust_ols(np.column_stack([x, x]), y, groups, coefficient=1)
    with pytest.raises(DataValidationError, match="exact OLS fit"):
        cluster_robust_ols(x, x[:, 1], groups, coefficient=1)
    with pytest.raises(DataValidationError, match="at least 6 independent clusters"):
        wild_cluster_bootstrap_test(x, y, groups % 3, coefficient=1)
    with pytest.raises(DataValidationError, match="same unique index"):
        cluster_robust_ols(pd.DataFrame(x), pd.Series(y).iloc[::-1], pd.Series(groups), coefficient=1)
