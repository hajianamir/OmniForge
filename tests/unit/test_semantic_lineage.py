"""Lineage graph integrity and transitive invalidation."""

from __future__ import annotations

import hashlib
import random

import pytest

from omniforge.core.exceptions import DataValidationError
from omniforge.semantics.lineage import (
    InvalidationResult,
    LineageCycleError,
    LineageEdge,
    LineageError,
    LineageGraph,
    LineageNode,
    NodeKind,
)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _node(node_id: str, kind: NodeKind = NodeKind.OTHER, text: str | None = None) -> LineageNode:
    return LineageNode(node_id=node_id, kind=kind, content_digest=_digest(text or node_id))


def _chain() -> LineageGraph:
    """source -> query -> metric -> report, with an independent second branch."""
    graph = LineageGraph()
    graph.add_node(_node("source", NodeKind.SOURCE))
    graph.add_node(_node("query", NodeKind.QUERY))
    graph.add_node(_node("metric", NodeKind.METRIC))
    graph.add_node(_node("report", NodeKind.REPORT))
    graph.add_node(_node("other_source", NodeKind.SOURCE))
    graph.add_node(_node("other_report", NodeKind.REPORT))
    graph.add_edge("source", "query")
    graph.add_edge("query", "metric")
    graph.add_edge("metric", "report")
    graph.add_edge("other_source", "other_report")
    return graph


def test_topological_order_respects_dependencies() -> None:
    order = _chain().topological_order()
    assert order.index("source") < order.index("query") < order.index("metric") < order.index("report")
    assert order.index("other_source") < order.index("other_report")


def test_invalidation_is_transitive_not_just_immediate() -> None:
    result = _chain().invalidate({"source": _digest("changed")})
    # Every descendant is stale, not only the direct child.
    assert result.invalidated == ("source", "query", "metric", "report")
    # The unaffected branch is reported in topological order; membership is what matters.
    assert set(result.unaffected) == {"other_report", "other_source"}
    assert result.any_invalidated is True


def test_invalidating_a_midpoint_leaves_its_ancestors_alone() -> None:
    result = _chain().invalidate({"metric": _digest("changed")})
    assert set(result.invalidated) == {"metric", "report"}
    assert "source" in result.unaffected
    assert "query" in result.unaffected


def test_include_changed_false_reports_only_downstream_damage() -> None:
    result = _chain().invalidate({"source": _digest("x")}, include_changed=False)
    assert result.changed == ("source",)
    assert "source" not in result.invalidated
    assert result.invalidated == ("query", "metric", "report")


def test_mapping_form_records_the_new_digest() -> None:
    graph = _chain()
    graph.invalidate({"source": _digest("v2")})
    assert graph.node("source").content_digest == _digest("v2")
    # An iterable form leaves digests untouched but still marks the node stale.
    graph.invalidate(["query"])
    assert graph.node("query").content_digest == _digest("query")


def test_structural_digest_changes_with_graph_and_content() -> None:
    graph = _chain()
    baseline = graph.graph_digest()
    graph.invalidate({"source": _digest("v2")})
    assert graph.graph_digest() != baseline
    graph.add_node(_node("extra"))
    assert graph.graph_digest() != baseline


def test_cycles_are_rejected_and_graph_is_unchanged() -> None:
    graph = _chain()
    with pytest.raises(LineageCycleError):
        graph.add_edge("report", "source")
    # The rejected edge was not recorded.
    assert "report" not in graph._downstream.get("source", set())
    assert graph.topological_order().index("source") < graph.topological_order().index("report")


def test_self_edge_is_rejected() -> None:
    graph = _chain()
    with pytest.raises(LineageCycleError):
        graph.add_edge("metric", "metric")


def test_unknown_endpoints_are_rejected() -> None:
    graph = _chain()
    with pytest.raises(LineageError, match="Unknown lineage node"):
        graph.add_edge("source", "nowhere")
    with pytest.raises(LineageError, match="Unknown lineage node"):
        graph.descendants("nowhere")
    with pytest.raises(LineageError):
        graph.invalidate(["nowhere"])
    with pytest.raises(LineageError):
        graph.invalidate({"nowhere": _digest("x")})


def test_kind_conflict_is_rejected() -> None:
    graph = _chain()
    with pytest.raises(LineageError, match="different kind"):
        graph.add_node(LineageNode(node_id="source", kind=NodeKind.METRIC, content_digest=_digest("y")))


def test_node_and_digest_validation() -> None:
    with pytest.raises(DataValidationError):
        LineageNode(node_id="", kind=NodeKind.SOURCE, content_digest=_digest("x"))
    with pytest.raises(DataValidationError):
        LineageNode(node_id=" padded ", kind=NodeKind.SOURCE, content_digest=_digest("x"))
    with pytest.raises(DataValidationError):
        LineageNode(node_id="a", kind=NodeKind.SOURCE, content_digest="short")
    with pytest.raises(DataValidationError):
        LineageNode(node_id="a", kind="source", content_digest=_digest("x"))  # type: ignore[arg-type]
    with pytest.raises(DataValidationError):
        LineageNode(node_id="a", kind=NodeKind.SOURCE, content_digest=_digest("x"), inputs_digest="nope")
    with pytest.raises(DataValidationError):
        LineageEdge(upstream="a", downstream="")
    with pytest.raises(DataValidationError):
        _chain().invalidate({"source": "not-a-digest"})


def test_descendants_excludes_the_node_itself() -> None:
    assert _chain().descendants("source") == ("metric", "query", "report")
    assert _chain().descendants("report") == ()


def test_diamond_lineage_invalidates_each_node_once() -> None:
    graph = LineageGraph()
    for name in ("root", "left", "right", "join"):
        graph.add_node(_node(name))
    graph.add_edge("root", "left")
    graph.add_edge("root", "right")
    graph.add_edge("left", "join")
    graph.add_edge("right", "join")
    result = graph.invalidate({"root": _digest("v2")})
    assert result.invalidated.count("join") == 1
    assert set(result.invalidated) == {"root", "left", "right", "join"}


def test_random_dags_propagate_exactly_the_reachable_set() -> None:
    """Brute-force oracle: invalidation must equal graph reachability for random DAGs."""
    rng = random.Random(2026)
    for _ in range(40):
        size = rng.randint(2, 12)
        graph = LineageGraph()
        for index in range(size):
            graph.add_node(_node(f"n{index}"))
        # Only add forward edges, so the DAG stays acyclic by construction.
        edges: list[tuple[str, str]] = []
        for lower in range(size):
            for upper in range(lower + 1, size):
                if rng.random() < 0.35:
                    graph.add_edge(f"n{lower}", f"n{upper}")
                    edges.append((f"n{lower}", f"n{upper}"))
        origin = f"n{rng.randrange(size)}"
        # Independent reachability oracle.
        reachable = {origin}
        changed_set = True
        while changed_set:
            changed_set = False
            for upstream, downstream in edges:
                if upstream in reachable and downstream not in reachable:
                    reachable.add(downstream)
                    changed_set = True
        result = graph.invalidate({origin: _digest(f"v-{origin}")})
        assert set(result.invalidated) == reachable
        assert set(result.unaffected) == {f"n{index}" for index in range(size)} - reachable
        assert isinstance(result, InvalidationResult)


def test_edges_are_reported_in_deterministic_order() -> None:
    graph = _chain()
    first = [(edge.upstream, edge.downstream) for edge in graph.edges()]
    second = [(edge.upstream, edge.downstream) for edge in graph.edges()]
    assert first == second
    assert first == sorted(first)
    assert [node.node_id for node in graph.nodes()] == sorted(node.node_id for node in graph.nodes())
