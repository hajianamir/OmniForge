"""Conditional-independence, equivalence-search, and continuous DAG discovery."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import expm
from scipy.optimize import minimize

from omniforge.core.exceptions import CausalInferenceError, DataValidationError, DependencyMissingError
from omniforge.evaluation._inference_inputs import numeric_array

DiscoveryMethod = Literal["pc", "ges", "notears", "dagma"]


@dataclass(frozen=True, slots=True)
class CausalGraphResult:
    """Directed endpoints use (source, target); undirected endpoints are unordered."""

    method: DiscoveryMethod
    graph_type: Literal["cpdag", "dag"]
    variables: tuple[str, ...]
    directed: tuple[tuple[str, str], ...]
    undirected: tuple[tuple[str, str], ...]
    n_observations: int
    score: float | None
    weighted_adjacency: tuple[tuple[float, ...], ...] | None
    acyclicity_residual: float | None


def _number(value: float, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        raise DataValidationError(f"{name} must be a finite real value.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise DataValidationError(f"{name} exceeds supported numeric range.") from exc
    if not math.isfinite(result):
        raise DataValidationError(f"{name} must be finite.")
    return result


def _acyclic(adjacency: NDArray[np.bool_]) -> bool:
    degree = adjacency.sum(axis=0)
    queue = list(np.flatnonzero(degree == 0))
    seen = 0
    while queue:
        head = queue.pop()
        seen += 1
        for target in np.flatnonzero(adjacency[head]):
            degree[target] -= 1
            if degree[target] == 0:
                queue.append(target)
    return seen == len(adjacency)


def _consistent_extension(directed: NDArray[np.bool_], undirected: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Dor–Tarsi sink elimination: orient free edges without adding colliders."""
    a = directed.copy()
    remaining = set(range(len(a)))
    skeleton = directed | directed.T | undirected
    while remaining:
        eligible = None
        for i in sorted(remaining):
            live = sorted(remaining - {i})
            if directed[i, live].any():
                continue
            parents = [j for j in live if directed[j, i]]
            neighbors = [j for j in live if undirected[j, i]]
            if all(skeleton[j, k] for j, k in combinations(neighbors, 2)) and all(
                skeleton[j, k] for j in neighbors for k in parents
            ):
                eligible = i, neighbors
                break
        if eligible is None:
            raise CausalInferenceError("The partially directed graph has no consistent DAG extension.")
        i, neighbors = eligible
        a[neighbors, i] = True
        remaining.remove(i)
    return a


def _decode_cpdag(endpoint: NDArray[np.int64], width: int) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    if endpoint.shape != (width, width) or np.any(np.diag(endpoint) != 0):
        raise CausalInferenceError("Discovery backend returned an invalid graph shape or self loop.")
    directed = (endpoint == -1) & (endpoint.T == 1)
    undirected = (endpoint == -1) & (endpoint.T == -1)
    if not np.array_equal(endpoint != 0, directed | directed.T | undirected) or not _acyclic(directed):
        raise CausalInferenceError("Discovery did not return a CPDAG: conflicting endpoints or a cycle were found.")
    return directed, undirected


def _equivalence(
    x: NDArray[np.float64], method: DiscoveryMethod, alpha: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], float | None]:
    try:
        from causallearn.graph.Dag import Dag
        from causallearn.graph.GraphNode import GraphNode
        from causallearn.search.ConstraintBased.PC import pc
        from causallearn.search.ScoreBased.GES import ges
        from causallearn.utils.DAG2CPDAG import dag2cpdag
    except ImportError as exc:
        raise DependencyMissingError(
            "PC and GES require causal-learn.",
            suggestions=["Install OmniForge with the causal-discovery extra."],
        ) from exc
    width = int(x.shape[1])
    nodes = [f"X{j + 1}" for j in range(width)]
    score = None
    try:
        if method == "pc":
            result = pc(
                x,
                alpha=alpha,
                indep_test="fisherz",
                stable=True,
                uc_rule=0,
                uc_priority=2,
                show_progress=False,
                node_names=nodes,
            ).G
        else:
            record = ges(x, score_func="local_score_BIC", node_names=nodes, parameters={"lambda_value": 0.5})
            result = record["G"]
            score = float(record["score"])
            if not math.isfinite(score):
                raise CausalInferenceError("GES returned a nonfinite score.")
        endpoint = np.asarray(result.graph)
        d, u = _decode_cpdag(endpoint, width)
        ext = _consistent_extension(d, u)
        dag_nodes = [GraphNode(label) for label in nodes]
        dag = Dag(dag_nodes)
        for a, b in zip(*np.where(ext), strict=True):
            dag.add_directed_edge(dag_nodes[a], dag_nodes[b])
        if not np.array_equal(dag2cpdag(dag).graph, endpoint):
            raise CausalInferenceError("Discovery result is not completed for its Markov equivalence class.")
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise CausalInferenceError(
            "PC/GES graph fit failed; check feature conditioning and model assumptions."
        ) from exc
    return d, u, score


def _trace_constraint(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
    e = expm(w**2)
    return float(np.trace(e) - len(w)), np.asarray(2 * w * e.T, dtype=float)


def _logdet_constraint(w: NDArray[np.float64], s: float) -> tuple[float, NDArray[np.float64]] | None:
    squared = w**2
    if max(np.abs(np.linalg.eigvals(squared))) >= s:
        return None
    a = s * np.eye(len(w)) - squared
    sign, logdet = np.linalg.slogdet(a)
    if sign <= 0 or not np.isfinite(logdet):
        return None
    return float(len(w) * math.log(s) - logdet), np.asarray(2 * w * np.linalg.solve(a.T, np.eye(len(w))), dtype=float)


def _continuous(
    x: NDArray[np.float64],
    *,
    method: DiscoveryMethod,
    penalty: float,
    threshold: float,
) -> tuple[NDArray[np.float64], float, float]:
    width = int(x.shape[1])
    size = width**2
    gram = x.T @ x / len(x)
    ident = np.eye(width)
    bounds = [(0.0, 0.0) if a == b else (0.0, 4.0) for a in range(width) for b in range(width)] * 2
    z = np.zeros(2 * size)
    lower, upper = np.asarray(bounds, dtype=float).T

    def unpack(v: NDArray[np.float64]) -> NDArray[np.float64]:
        return (v[:size] - v[size:]).reshape(width, width)

    def least_squares(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        residual = w - ident
        gradient = gram @ residual
        return float(0.5 * np.sum(residual * gradient)), gradient

    def projected(v: NDArray[np.float64], gradient: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(np.clip(v - gradient, lower, upper) - v, dtype=float)

    def optimize() -> None:
        nonlocal z
        if method == "notears":
            rho, dual, old_h = 1.0, 0.0, math.inf
            for _ in range(28):
                while rho <= 1e16:

                    def augmented(
                        v: NDArray[np.float64], rho: float = rho, dual: float = dual
                    ) -> tuple[float, NDArray[np.float64]]:
                        w = unpack(v)
                        loss, diff = least_squares(w)
                        h, dh = _trace_constraint(w)
                        g = (diff + (dual + rho * h) * dh).ravel()
                        return loss + rho * h * h / 2 + dual * h + penalty * float(v.sum()), np.r_[g, -g] + penalty

                    result = minimize(
                        augmented,
                        z,
                        method="L-BFGS-B",
                        jac=True,
                        bounds=bounds,
                        options={"maxiter": 800, "ftol": 2e-14, "gtol": 2e-8, "maxls": 40},
                    )
                    new = np.asarray(result.x, dtype=float)
                    value, gradient = augmented(new)
                    if not math.isfinite(value) or not np.isfinite(gradient).all():
                        raise CausalInferenceError("NOTEARS augmented objective did not remain finite.")
                    if np.max(np.abs(projected(new, gradient))) > 1e-3:
                        raise CausalInferenceError("NOTEARS augmented subproblem did not converge.")
                    h = max(0.0, _trace_constraint(unpack(new))[0])
                    if h > 0.25 * old_h and h > 1e-8:
                        rho *= 10
                        continue
                    z = new
                    old_h = h
                    dual += rho * h
                    break
                if old_h <= 1e-8 or rho > 1e16:
                    break
            if old_h > 1e-8:
                raise CausalInferenceError("NOTEARS did not meet the continuous acyclicity tolerance.")
        else:
            for mu in (1.0, 0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001):
                s = 1.0

                def barrier(v: NDArray[np.float64], mu: float = mu, s: float = s) -> tuple[float, NDArray[np.float64]]:
                    w = unpack(v)
                    result = _logdet_constraint(w, s)
                    if result is None:
                        return math.inf, np.zeros_like(v)
                    h, dh = result
                    loss, diff = least_squares(w)
                    g = (mu * diff + dh).ravel()
                    return h + mu * (loss + penalty * float(v.sum())), np.r_[g, -g] + mu * penalty

                # L-BFGS-B can stop on relative function change after probing
                # outside the log-det domain. If that happens, make a feasible
                # Armijo step before retrying instead of accepting a stale iterate.
                for _ in range(8):
                    fit = minimize(
                        barrier,
                        z,
                        method="L-BFGS-B",
                        jac=True,
                        bounds=bounds,
                        options={"maxiter": 1000, "ftol": 2e-16, "gtol": 1e-10, "maxls": 60},
                    )
                    candidate = np.asarray(fit.x, dtype=float)
                    value, gradient = barrier(candidate)
                    if not math.isfinite(value) or not np.isfinite(gradient).all():
                        raise CausalInferenceError("DAGMA optimizer left its nonsingular M-matrix domain.")
                    step = projected(candidate, gradient)
                    if np.max(np.abs(step)) <= 5e-8:
                        z = candidate
                        break
                    for exponent in range(40):
                        scale = 0.5**exponent
                        trial = candidate + scale * step
                        trial_value, _ = barrier(trial)
                        if trial_value < value + 1e-4 * scale * float(gradient @ step):
                            z = trial
                            break
                    else:
                        raise CausalInferenceError("DAGMA failed to find a feasible descent step.")
                else:
                    raise CausalInferenceError("DAGMA log-det subproblem did not converge.")

    try:
        optimize()
        w = unpack(z)
        acyc = _trace_constraint(w)[0]
    except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
        raise CausalInferenceError(f"{method.upper()} continuous graph fit failed.") from exc
    if not math.isfinite(acyc) or (method == "dagma" and acyc > 1e-4):
        raise CausalInferenceError("Continuous graph fit did not approach acyclicity.")
    w[np.abs(w) < threshold] = 0.0
    if not _acyclic(w != 0):
        raise CausalInferenceError("Thresholded adjacency has a cycle; no graph was published.")
    score = least_squares(w)[0] + penalty * float(np.abs(w).sum())
    return w, score, max(0.0, acyc)


def discover_causal_graph(
    observations: ArrayLike,
    *,
    method: DiscoveryMethod,
    variable_names: tuple[str, ...] | None = None,
    alpha: float | None = None,
    l1_penalty: float | None = None,
    edge_threshold: float | None = None,
) -> CausalGraphResult:
    """Estimate one graph from IID, complete continuous observational data.

    PC uses Gaussian Fisher-Z CI tests and assumes causal sufficiency and
    faithfulness. GES uses a linear Gaussian BIC over equivalence classes.
    Both emit CPDAGs, not arbitrary orientations of reversible edges.
    NOTEARS and DAGMA use a linear common-scale squared-error SEM score;
    they return candidate DAGs, not directions identified by arbitrary
    observational data. Scale choices, hidden confounding and equal-noise
    variance assumptions matter. The continuous methods do not guarantee a
    global optimum. The SDK rejects undefined or cyclic graph structures.
    """
    if method not in ("pc", "ges", "notears", "dagma"):
        raise DataValidationError("Select PC, GES, NOTEARS or DAGMA graph discovery.")
    x = numeric_array(observations, dimensions=(2,), minimum_rows=30)
    rows, width = x.shape
    if not 2 <= width <= 12 or rows <= width + 4 or rows > 100_000:
        raise DataValidationError("Discovery needs 2–12 variables and 30–100,000 observations.")
    if variable_names is None:
        variable_names = (
            tuple(observations.columns)
            if isinstance(observations, pd.DataFrame)
            else tuple(f"x{i}" for i in range(width))
        )
    if (
        not isinstance(variable_names, tuple)
        or len(variable_names) != width
        or any(not isinstance(x, str) or not x.strip() for x in variable_names)
        or len(set(variable_names)) != width
    ):
        raise DataValidationError("Discovery variables must have distinct, nonblank names.")
    x /= max(float(np.max(np.abs(x))), np.finfo(float).tiny)
    x -= x.mean(axis=0)
    stdev = x.std(axis=0)
    if np.min(stdev) <= 1e-12 or np.linalg.cond(x / stdev) >= 1e6:
        raise DataValidationError("Discovery requires nonconstant, well-conditioned training columns.")
    weights = None
    acyc = None
    if method in ("pc", "ges"):
        if l1_penalty is not None or edge_threshold is not None or (alpha is not None and method != "pc"):
            raise DataValidationError("Use only algorithm-specific discovery options: alpha applies to PC.")
        level = 0.01 if alpha is None else _number(alpha, "PC significance")
        if not 0 < level < 1:
            raise DataValidationError("PC significance must be strictly between zero and one.")
        arcs, lines, score = _equivalence(x / stdev, method, level)
        kind: Literal["cpdag", "dag"] = "cpdag"
    else:
        if alpha is not None:
            raise DataValidationError("PC significance is not a continuous DAG optimization option.")
        penalty = 0.04 if l1_penalty is None else _number(l1_penalty, "L1 penalty")
        threshold = 0.2 if edge_threshold is None else _number(edge_threshold, "Edge threshold")
        if not 0 < penalty <= 1 or not 0 < threshold <= 4:
            raise DataValidationError("Continuous discovery requires positive bounded L1 penalty and edge threshold.")
        w, score, acyc = _continuous(
            x / float(np.sqrt(np.mean(stdev**2))), method=method, penalty=penalty, threshold=threshold
        )
        weights = tuple(tuple(map(float, row)) for row in w)
        arcs = w != 0
        lines = np.zeros_like(arcs)
        kind = "dag"
    return CausalGraphResult(
        method,
        kind,
        variable_names,
        tuple((variable_names[a], variable_names[b]) for a, b in zip(*np.where(arcs), strict=True)),
        tuple((variable_names[a], variable_names[b]) for a, b in zip(*np.where(np.triu(lines, 1)), strict=True)),
        rows,
        score,
        weights,
        acyc,
    )
