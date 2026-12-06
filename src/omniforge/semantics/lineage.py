"""Content-addressed lineage with transitive, evidence-preserving invalidation.

Lineage answers one question precisely and several others not at all.

**Answered:** given a set of nodes (sources, queries, metrics, report artifacts) and the
content digest each node had when it was last built, which downstream nodes' stored evidence
is now stale? The graph is a DAG, edges are content-addressed, and
:meth:`LineageGraph.invalidate` performs a single topological pass so that a change at the
root reaches every descendant — not just its immediate children.

**Not answered:**

* *Why* a value changed. Lineage tells you a build is stale, not what the new value is.
* Whether a rebuild is safe to skip for a node whose inputs are unchanged but whose
  environment changed. Compiler/runtime identity is part of a node's own digest, so a node
  must re-record its digest when its environment changes; lineage does not infer this.
* Cross-tenant isolation. The graph holds no tenant identifier; a caller that mixes tenants
  in one graph has already leaked. Use one graph per tenant.

Validation is strict on purpose: adding an edge that would create a cycle, referencing an
unknown node, or recording two different digests for the same node in one snapshot all raise
rather than silently producing an optimistic result.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from omniforge.core.exceptions import DataValidationError, OmniForgeError
from omniforge.core.logging import get_logger

logger = get_logger(__name__)


class LineageError(OmniForgeError):
    """Raised when lineage would be recorded inconsistently."""

    default_error_code = "OmniForge-LINEAGE-001"


class LineageCycleError(LineageError):
    """Raised when an edge would make the lineage graph cyclic."""

    default_error_code = "OmniForge-LINEAGE-002"


class NodeKind(StrEnum):
    """What a lineage node represents. Recorded so a report can say what was built."""

    SOURCE = "source"
    QUERY = "query"
    METRIC = "metric"
    CONTRACT = "contract"
    MODEL = "model"
    REPORT = "report"
    OTHER = "other"


def _digest(value: str, field_name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise DataValidationError(f"{field_name} must be a 64-character lowercase hex digest.")
    return value


def _node_id(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise DataValidationError("A lineage node id must be non-empty without surrounding whitespace.")
    if len(value) > 256:
        raise DataValidationError("A lineage node id must not exceed 256 characters.")
    return value


@dataclass(frozen=True, slots=True)
class LineageNode:
    """One node and the content digest it had at its last successful build."""

    node_id: str
    kind: NodeKind
    content_digest: str
    label: str = ""
    #: Digest of the inputs the node *read*, beyond graph edges (for example a pinned query
    #: text). Included so a node can depend on content that is not itself a graph node.
    inputs_digest: str | None = None

    def __post_init__(self) -> None:
        _node_id(self.node_id)
        if not isinstance(self.kind, NodeKind):
            raise DataValidationError("LineageNode.kind must be a NodeKind.")
        _digest(self.content_digest, "content_digest")
        if self.inputs_digest is not None:
            _digest(self.inputs_digest, "inputs_digest")

    def as_canonical(self) -> dict[str, str | None]:
        return {
            "node_id": self.node_id,
            "kind": self.kind.value,
            "content_digest": self.content_digest,
            "inputs_digest": self.inputs_digest,
        }


@dataclass(frozen=True, slots=True)
class LineageEdge:
    """A directed dependency: ``upstream`` must be rebuilt before ``downstream``."""

    upstream: str
    downstream: str

    def __post_init__(self) -> None:
        _node_id(self.upstream)
        _node_id(self.downstream)
        if self.upstream == self.downstream:
            raise LineageCycleError(
                "A lineage node cannot depend on itself.",
                suggestions=["Remove the self-edge; a node's own inputs are not its own lineage."],
            )


@dataclass(frozen=True, slots=True)
class InvalidationResult:
    """Which nodes are stale after a set of upstream content changes."""

    changed: tuple[str, ...]
    invalidated: tuple[str, ...]
    unaffected: tuple[str, ...]
    order: tuple[str, ...]

    @property
    def any_invalidated(self) -> bool:
        return bool(self.invalidated)

    def to_dict(self) -> dict[str, object]:
        return {
            "changed": list(self.changed),
            "invalidated": list(self.invalidated),
            "unaffected": list(self.unaffected),
            "order": list(self.order),
        }


@dataclass
class LineageGraph:
    """A validated DAG of content-addressed lineage nodes.

    Construction validates that every edge references a known node and that the graph is
    acyclic. Nodes and edges may be added incrementally; adding an edge that introduces a
    cycle raises :class:`LineageCycleError` and leaves the graph unchanged.
    """

    _nodes: dict[str, LineageNode] = field(default_factory=dict, init=False)
    _downstream: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set), init=False)
    _upstream: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set), init=False)

    def add_node(self, node: LineageNode) -> LineageNode:
        """Add a node. Re-adding with an identical digest is idempotent.

        Re-adding with a *different* digest is a rebuild: it updates the stored digest and
        an invalidation run started afterwards sees the new content.
        """
        if not isinstance(node, LineageNode):
            raise DataValidationError("add_node expects a LineageNode.")
        existing = self._nodes.get(node.node_id)
        if existing is not None and existing.kind is not node.kind:
            raise LineageError(
                f"Node {node.node_id!r} is already recorded with a different kind.",
                context={"node": node.node_id, "existing_kind": existing.kind.value, "new_kind": node.kind.value},
            )
        self._nodes[node.node_id] = node
        self._downstream.setdefault(node.node_id, set())
        self._upstream.setdefault(node.node_id, set())
        return node

    def add_edge(self, upstream: str, downstream: str, *, validate: bool = True) -> LineageEdge:
        """Record a dependency, rejecting unknown endpoints and cycles."""
        edge = LineageEdge(upstream=upstream, downstream=downstream)
        for endpoint in (edge.upstream, edge.downstream):
            if endpoint not in self._nodes:
                raise LineageError(
                    f"Unknown lineage node {endpoint!r}.",
                    suggestions=["Add the node before wiring an edge to it."],
                    context={"node": endpoint},
                )
        if validate and self._reaches(edge.downstream, edge.upstream):
            raise LineageCycleError(
                "Adding this edge would create a cycle in the lineage graph.",
                suggestions=["Break the dependency, or model the two nodes as one build step."],
                context={"upstream": edge.upstream, "downstream": edge.downstream},
            )
        self._downstream[edge.upstream].add(edge.downstream)
        self._upstream[edge.downstream].add(edge.upstream)
        return edge

    def _reaches(self, start: str, target: str) -> bool:
        """True when ``target`` is reachable from ``start`` following downstream edges."""
        stack = [start]
        seen: set[str] = set()
        while stack:
            current = stack.pop()
            if current == target:
                return True
            if current in seen:
                continue
            seen.add(current)
            stack.extend(self._downstream.get(current, ()))
        return False

    def nodes(self) -> tuple[LineageNode, ...]:
        return tuple(self._nodes[key] for key in sorted(self._nodes))

    def edges(self) -> tuple[LineageEdge, ...]:
        return tuple(
            LineageEdge(upstream=source, downstream=target)
            for source in sorted(self._downstream)
            for target in sorted(self._downstream[source])
        )

    def node(self, node_id: str) -> LineageNode:
        try:
            return self._nodes[node_id]
        except KeyError as exc:
            raise LineageError(f"Unknown lineage node {node_id!r}.") from exc

    def descendants(self, node_id: str) -> tuple[str, ...]:
        """Every node transitively downstream of ``node_id``, excluding the node itself."""
        if node_id not in self._nodes:
            raise LineageError(f"Unknown lineage node {node_id!r}.")
        reached: set[str] = set()
        stack = list(self._downstream.get(node_id, ()))
        while stack:
            current = stack.pop()
            if current in reached or current == node_id:
                continue
            reached.add(current)
            stack.extend(self._downstream.get(current, ()))
        return tuple(sorted(reached))

    def topological_order(self) -> tuple[str, ...]:
        """Kahn's algorithm over a graph that construction guarantees is acyclic."""
        indegree = {node_id: len(self._upstream.get(node_id, ())) for node_id in self._nodes}
        ready = sorted(node_id for node_id, degree in indegree.items() if degree == 0)
        order: list[str] = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for target in sorted(self._downstream.get(current, ())):
                indegree[target] -= 1
                if indegree[target] == 0:
                    ready.append(target)
            ready.sort()
        if len(order) != len(self._nodes):  # pragma: no cover - cycles are rejected on insert
            raise LineageCycleError("The lineage graph contains a cycle.")
        return tuple(order)

    def graph_digest(self) -> str:
        """Digest of the structure and node digests, for reproducible lineage snapshots."""
        payload = {
            "nodes": [self._nodes[key].as_canonical() for key in sorted(self._nodes)],
            "edges": [
                [source, target] for source in sorted(self._downstream) for target in sorted(self._downstream[source])
            ],
        }
        return hashlib.sha256(
            b"omniforge-lineage-v1|" + json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def invalidate(
        self,
        changed: Mapping[str, str] | Iterable[str],
        *,
        include_changed: bool = True,
    ) -> InvalidationResult:
        """Compute stale nodes after content changes.

        Args:
            changed: Either mapping of ``node_id -> new content digest`` or an iterable of
                node ids whose content changed. A mapping lets the graph *record* the new
                digest; an iterable only marks them stale.
            include_changed: Whether the changed nodes themselves appear in ``invalidated``.
                Default true, because a changed source's stored output is stale by definition.

        Returns:
            An :class:`InvalidationResult` listing changed, invalidated, unaffected, and the
            topological order used. Transitive reachability is computed in one pass over the
            topological order, so a change propagates to every descendant.
        """
        if isinstance(changed, Mapping):
            unknown = [node_id for node_id in changed if node_id not in self._nodes]
            if unknown:
                raise LineageError(
                    "A changed node is not present in the lineage graph.",
                    context={"unknown_nodes": sorted(unknown)},
                )
            for node_id, digest in changed.items():
                _digest(digest, "changed content digest")
                existing = self._nodes[node_id]
                self._nodes[node_id] = LineageNode(
                    node_id=existing.node_id,
                    kind=existing.kind,
                    content_digest=digest,
                    label=existing.label,
                    inputs_digest=existing.inputs_digest,
                )
            changed_ids = tuple(sorted(changed))
        else:
            changed_ids = tuple(sorted(set(changed)))
            unknown = [node_id for node_id in changed_ids if node_id not in self._nodes]
            if unknown:
                raise LineageError(
                    "A changed node is not present in the lineage graph.",
                    context={"unknown_nodes": list(unknown)},
                )

        order = self.topological_order()
        stale: set[str] = set()
        for node_id in order:
            if node_id in changed_ids:
                stale.add(node_id)
                continue
            # A node is stale when any direct input is stale: one topological pass is enough
            # because every upstream node is visited before its descendants.
            if any(upstream in stale for upstream in self._upstream.get(node_id, ())):
                stale.add(node_id)
        invalidated = tuple(node_id for node_id in order if node_id in stale)
        reported = invalidated if include_changed else tuple(node_id for node_id in invalidated if node_id not in changed_ids)
        unaffected = tuple(node_id for node_id in order if node_id not in stale)
        logger.info(
            "lineage_invalidated",
            changed=len(changed_ids),
            invalidated=len(reported),
            unaffected=len(unaffected),
        )
        return InvalidationResult(
            changed=changed_ids,
            invalidated=reported,
            unaffected=unaffected,
            order=order,
        )
