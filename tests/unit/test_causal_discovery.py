"""Exhaustive Markov-equivalence and independent numerical discovery gates."""

from __future__ import annotations

import itertools
import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm

from omniforge.causal import discover_causal_graph
from omniforge.causal.discovery import (
    DiscoveryMethod,
    _consistent_extension,
    _decode_cpdag,
    _logdet_constraint,
    _trace_constraint,
)
from omniforge.core.exceptions import CausalInferenceError, DataValidationError


def _equivalence_key(edges: frozenset[tuple[int, int]]) -> tuple:
    skeleton = frozenset(tuple(sorted((i, j))) for i, j in edges)
    colliders = frozenset(
        (i, k, j)
        for i, j in itertools.combinations(range(4), 2)
        for k in range(4)
        if (i, k) in edges and (j, k) in edges and (i, j) not in skeleton
    )
    return skeleton, colliders


def test_consistent_extension_matches_exhaustive_four_vertex_equivalence_classes() -> None:
    groups: dict[tuple, list[frozenset[tuple[int, int]]]] = {}
    pairs = tuple(itertools.combinations(range(4), 2))
    for states in itertools.product((-1, 0, 1), repeat=len(pairs)):
        edges = frozenset(pair if sign == 1 else pair[::-1] for pair, sign in zip(pairs, states, strict=True) if sign)
        if nx.is_directed_acyclic_graph(nx.DiGraph(edges)):
            groups.setdefault(_equivalence_key(edges), []).append(edges)
    assert len(groups) == 185
    for (skeleton, colliders), members in groups.items():
        compelled = frozenset.intersection(*members)
        endpoint = np.zeros((4, 4), dtype=int)
        for i, j in skeleton:
            endpoint[i, j] = 1 if (j, i) in compelled else -1
            endpoint[j, i] = 1 if (i, j) in compelled else -1
        d, u = _decode_cpdag(endpoint, 4)
        arcs = _consistent_extension(d, u)
        assert frozenset(zip(*np.where(arcs), strict=True)) in members
        assert _equivalence_key(frozenset(zip(*np.where(arcs), strict=True))) == (skeleton, colliders)


def test_invalid_edge_types_and_nonextendable_skeletons_fail_closed() -> None:
    with pytest.raises(CausalInferenceError, match="conflicting"):
        _decode_cpdag(np.array([[0, 1], [1, 0]]), 2)
    edges = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
    with pytest.raises(CausalInferenceError, match="cycle"):
        _decode_cpdag(edges, 3)
    square = np.array([[0, -1, 0, -1], [-1, 0, -1, 0], [0, -1, 0, -1], [-1, 0, -1, 0]])
    d, u = _decode_cpdag(square, 4)
    with pytest.raises(CausalInferenceError, match="no consistent"):
        _consistent_extension(d, u)


def _sem(seed: int = 801) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(14000, 4))
    x[:, 2] += 1.4 * x[:, 0] - 1.1 * x[:, 1]
    x[:, 3] += 0.95 * x[:, 2]
    return x


@pytest.mark.parametrize("method", ["pc", "ges"])
def test_cpdag_backends_find_compelled_colliders_but_leave_chain_reversible(method: DiscoveryMethod) -> None:
    pytest.importorskip("causallearn")
    x = _sem()
    fit = discover_causal_graph(pd.DataFrame(x, columns=list("ABCD")), method=method)
    assert fit.graph_type == "cpdag" and not fit.undirected and fit.weighted_adjacency is None
    assert set(fit.directed) == {("A", "C"), ("B", "C"), ("C", "D")}
    if method == "ges":
        n = len(x)
        normalized = (x - x.mean(axis=0)) / x.std(axis=0)
        parents = [[], [], [0, 1], [2]]
        exact = 0.0
        for j, p in enumerate(parents):
            r = normalized[:, j] - normalized[:, p] @ np.linalg.lstsq(normalized[:, p], normalized[:, j], rcond=None)[0]
            # causal-learn uses maximum-likelihood covariance and omits the constant Gaussian log(2 pi) term.
            exact -= 0.5 * (n * (1 + math.log(float(r @ r) / n)) + (len(p) + 1) * math.log(n))
        assert fit.score == pytest.approx(exact, abs=1e-8)
    chain = np.random.default_rng(410).normal(size=(20000, 3))
    chain[:, 1] += chain[:, 0]
    chain[:, 2] += chain[:, 1]
    simple = discover_causal_graph(chain, method=method)
    assert not simple.directed and set(simple.undirected) == {("x0", "x1"), ("x1", "x2")}


@pytest.mark.parametrize("method", ["notears", "dagma"])
def test_continuous_signed_sem_discovery_and_post_threshold_safety(method: DiscoveryMethod) -> None:
    x = _sem()
    fit = discover_causal_graph(x, method=method)
    assert fit.graph_type == "dag" and not fit.undirected and fit.acyclicity_residual < 1e-7
    graph = nx.DiGraph(fit.directed)
    assert nx.is_directed_acyclic_graph(graph)
    assert set(fit.directed) == {("x0", "x2"), ("x1", "x2"), ("x2", "x3")}
    w = np.asarray(fit.weighted_adjacency)
    np.testing.assert_allclose(w[[0, 1, 2], [2, 2, 3]], (1.4, -1.1, 0.95), atol=0.15)
    assert np.trace(expm(w * w)) == pytest.approx(4.0, abs=1e-13)
    # A common affine rescale preserves the continuous objective and weights.
    new = discover_causal_graph(17 + x * 5, method=method)
    np.testing.assert_allclose(new.weighted_adjacency, w, atol=0.005)


def test_constraint_gradients_and_dagma_domain_are_independent_numerical_checks() -> None:
    w = np.random.default_rng(94).uniform(-0.28, 0.28, size=(4, 4))
    np.fill_diagonal(w, 0)
    radius = 0.7
    for constraint in (_trace_constraint, lambda a: _logdet_constraint(a, radius)):
        raw = constraint(w)
        assert raw is not None and raw[0] > 0
        numeric = np.empty_like(w)
        for i, j in itertools.product(range(len(w)), repeat=2):
            dx = np.zeros_like(w)
            dx[i, j] = 1e-5
            numeric[i, j] = (constraint(w + dx)[0] - constraint(w - dx)[0]) / 2e-5
        np.testing.assert_allclose(raw[1], numeric, atol=2e-10, rtol=5e-7)
    assert _logdet_constraint(np.array([[0.0, 2.0], [2.0, 0.0]]), 1.0) is None
    # Positive determinant alone would wrongly accept this pair of 2-cycles.
    cycles = np.roll(np.eye(4), 2, axis=0) * 2
    assert np.linalg.det(np.eye(4) - cycles**2) > 0 and _logdet_constraint(cycles, 1.0) is None


def test_algorithm_specific_validation_without_optional_imports() -> None:
    x = _sem()[:100]
    for kw in (
        dict(method="notears", alpha=0.05),
        dict(method="ges", l1_penalty=0.3),
        dict(method="pc", alpha=True),
        dict(method="dagma", edge_threshold=0.0),
        dict(method="pc", variable_names=("a", "a", "c", "d")),
    ):
        with pytest.raises(DataValidationError):
            discover_causal_graph(x, **kw)
    with pytest.raises(DataValidationError, match="well-conditioned"):
        discover_causal_graph(np.c_[x, x[:, 0]], method="notears")


@pytest.mark.parametrize("method", ["notears", "dagma"])
def test_a_finite_but_stalled_solver_cannot_publish_an_empty_graph(
    monkeypatch: pytest.MonkeyPatch, method: DiscoveryMethod
) -> None:
    from scipy.optimize import OptimizeResult

    import omniforge.causal.discovery as discovery

    def stalled(objective, x, **kwargs):
        start = np.zeros_like(x)
        return OptimizeResult(x=start, fun=objective(start)[0], success=True)

    monkeypatch.setattr(discovery, "minimize", stalled)
    with pytest.raises(CausalInferenceError, match="subproblem did not converge"):
        discover_causal_graph(_sem(), method=method)


def test_dagma_recovers_after_barrier_line_search_stalls_on_larger_sem() -> None:
    x = np.random.default_rng(0).normal(size=(2000, 6))
    x[:, 2] += 1.4 * x[:, 0] - 1.1 * x[:, 1]
    x[:, 3] += 0.95 * x[:, 2]
    x[:, 4] += 0.5 * x[:, 3]
    x[:, 5] += 0.6 * x[:, 3] - 0.5 * x[:, 2]
    result = discover_causal_graph(x, method="dagma")
    assert nx.is_directed_acyclic_graph(nx.DiGraph(result.directed))
    assert {("x0", "x2"), ("x1", "x2"), ("x2", "x3"), ("x3", "x4")} <= set(result.directed)
