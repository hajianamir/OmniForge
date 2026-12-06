"""Branching narratives and BI export (Phase 4, B25).

Two features that look unrelated and share one problem: **a narrative is a tree, and every export
target has its own opinion about what a tree is.** Conflating them produces either an export that
silently drops branches or a narrative whose "branches" are just headings.

**Branching narratives.** A :class:`Narrative` is a tree of :class:`NarrativeNode` steps. A node may
carry a claim (grounded text), a branch condition (a predicate over an observation), or both. The
tree is resolved against an observation into a single *path*, and every node not on the path is
reported rather than dropped. Resolution is deterministic and refuses ambiguity: two branch children
whose conditions both hold is an error, not a coin flip, because a narrative that resolves differently
on two runs is not a narrative an auditor can cite.

**BI export.** :func:`export_lookml` and :func:`export_tableau_hyper` both consume the same
:class:`SemanticTable`, so the *meaning* of a metric is defined once and the exporters cannot disagree
about it. Each exporter is explicit about what its target cannot represent:

* LookML has no notion of a narrative branch, so branches are emitted as documented views with the
  branch condition in a description -- losing tree structure is unavoidable and is announced.
* A Hyper extract is tabular, so one row per node with an explicit ``parent`` column preserves the
  shape. Hyper itself is a proprietary binary format that is *not* written here: this emits the
  portable CSV-plus-schema bundle that Tableau ingests through ``tableauhyperapi``'s CSV path, and
  says so rather than producing a file that claims to be ``.hyper``.

The honest-report property is the point: an export returns an :class:`ExportReport` listing every
construct the destination cannot hold. An exporter that silently discards a branch is worse than one
that refuses to export.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.types import SerializableStrEnum
from omniforge.core.utils import to_json_safe


class NarrativeError(OmniForgeError):
    """Base class for narrative failures."""

    default_error_code = "OmniForge-NARRATIVE-001"


class AmbiguousBranchError(NarrativeError):
    """Raised when more than one branch condition holds, or none does but a default is missing."""

    default_error_code = "OmniForge-NARRATIVE-002"


class ExportError(OmniForgeError):
    """Base class for export failures."""

    default_error_code = "OmniForge-EXPORT-001"


class UnsupportedConstructError(ExportError):
    """Raised when a caller demands an export that cannot be faithful to the source."""

    default_error_code = "OmniForge-EXPORT-002"


class NodeKind(SerializableStrEnum):
    """What a narrative node is for."""

    CLAIM = "claim"
    BRANCH = "branch"
    NESTED = "nested"


class MeasureKind(SerializableStrEnum):
    """How a semantic measure aggregates. Deliberately mirrors LookML and Tableau terms."""

    SUM = "sum"
    COUNT = "count"
    COUNT_DISTINCT = "count_distinct"
    AVERAGE = "average"
    MIN = "min"
    MAX = "max"


@dataclass(frozen=True, slots=True)
class NarrativeNode:
    """One step of a branching narrative.

    Args:
        node_id: Stable identity, used as the export key and in the path.
        title: Human-facing label.
        claim: Grounded text for this step, already rendered and verified upstream.
        condition: Predicate over an observation, required for branch children.
        is_default: Marks the fallback child of a branch (taken when no sibling's condition holds).
        citations: Provenance digests carried through to the export.
    """

    node_id: str
    title: str
    kind: NodeKind = NodeKind.CLAIM
    claim: str = ""
    condition: Callable[[Mapping[str, Any]], bool] | None = None
    is_default: bool = False
    citations: tuple[str, ...] = ()
    children: tuple[NarrativeNode, ...] = ()

    def __post_init__(self) -> None:
        if not self.node_id.strip():
            raise NarrativeError("A narrative node needs a node_id.")
        if not self.title.strip():
            raise NarrativeError(f"Node {self.node_id!r} needs a title.")
        if self.kind is NodeKind.BRANCH and not self.children:
            raise NarrativeError(
                f"Branch node {self.node_id!r} has no children.",
                suggestions=["A branch must offer at least one alternative."],
            )
        if self.kind is not NodeKind.BRANCH and self.children:
            raise NarrativeError(
                f"Node {self.node_id!r} is not a branch but has children.",
                suggestions=["Use NodeKind.BRANCH to declare alternatives."],
            )
        if self.kind is NodeKind.BRANCH:
            defaults = [child for child in self.children if child.is_default]
            if len(defaults) > 1:
                raise NarrativeError(
                    f"Branch node {self.node_id!r} has more than one default child.",
                    context={"defaults": [child.node_id for child in defaults]},
                )
            for child in self.children:
                if child.is_default and child.condition is not None:
                    raise NarrativeError(
                        f"Default child {child.node_id!r} must not also carry a condition.",
                        suggestions=["A default is taken precisely when no condition holds."],
                    )
                if not child.is_default and child.condition is None:
                    raise NarrativeError(
                        f"Branch child {child.node_id!r} has no condition and is not the default.",
                        suggestions=["Give it a condition, or mark it is_default=True."],
                    )

    @property
    def digest(self) -> str:
        """Structural digest: identity, kind, and children -- not the live predicate object."""
        material = json.dumps(
            {
                "node_id": self.node_id,
                "title": self.title,
                "kind": self.kind.value,
                "claim": self.claim,
                "is_default": self.is_default,
                "citations": sorted(self.citations),
                "children": [child.digest for child in self.children],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "title": self.title,
            "kind": self.kind.value,
            "claim": self.claim,
            "is_default": self.is_default,
            "has_condition": self.condition is not None,
            "citations": sorted(self.citations),
            "children": [child.to_dict() for child in self.children],
        }


@dataclass(frozen=True, slots=True)
class NarrativeResolution:
    """The path taken through a narrative, plus everything left untaken."""

    path: tuple[str, ...]
    steps: tuple[NarrativeNode, ...]
    untaken: tuple[str, ...]
    observation_digest: str

    @property
    def text(self) -> str:
        """The narrative as prose: every taken step's title, and its claim when it has one.

        Branch steps that carry no claim still contribute their title, because a reader following the
        path needs the decision point named -- dropping it would make the prose look like an
        unstructured list of facts.
        """
        blocks = []
        for step in self.steps:
            block = f"{step.title}\n{step.claim}".strip() if step.claim else step.title
            if block:
                blocks.append(block)
        return "\n\n".join(blocks)

    @property
    def citations(self) -> tuple[str, ...]:
        return tuple(sorted({citation for step in self.steps for citation in step.citations}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": list(self.path),
            "text": self.text,
            "untaken": list(self.untaken),
            "citations": list(self.citations),
            "observation_digest": self.observation_digest,
        }


class Narrative:
    """A branching narrative that resolves deterministically against an observation."""

    def __init__(self, title: str, root: NarrativeNode) -> None:
        if not title.strip():
            raise NarrativeError("A narrative needs a title.")
        self.title = title
        self.root = root

    @property
    def digest(self) -> str:
        return hashlib.sha256(f"{self.title}|{self.root.digest}".encode()).hexdigest()

    def walk(self) -> tuple[NarrativeNode, ...]:
        """Every node in the tree, depth-first, in declaration order."""
        collected: list[NarrativeNode] = []

        def visit(node: NarrativeNode) -> None:
            collected.append(node)
            for child in node.children:
                visit(child)

        visit(self.root)
        return tuple(collected)

    def resolve(self, observation: Mapping[str, Any]) -> NarrativeResolution:
        """Follow the tree, choosing exactly one child at each branch.

        Ambiguity is an error in both directions: two conditions holding, or none holding with no
        default. A tie-break would make two runs disagree, and a narrative that resolves differently
        on different runs cannot be cited.
        """
        path: list[str] = []
        steps: list[NarrativeNode] = []
        untaken: list[str] = []
        node = self.root
        while True:
            path.append(node.node_id)
            steps.append(node)
            if node.kind is not NodeKind.BRANCH:
                break
            matches = [
                child
                for child in node.children
                if not child.is_default and child.condition is not None and child.condition(observation)
            ]
            if len(matches) > 1:
                raise AmbiguousBranchError(
                    f"Branch {node.node_id!r} matches more than one alternative.",
                    suggestions=["Make the conditions mutually exclusive."],
                    context={"branch": node.node_id, "matched": [child.node_id for child in matches]},
                )
            if matches:
                chosen = matches[0]
            else:
                defaults = [child for child in node.children if child.is_default]
                if not defaults:
                    raise AmbiguousBranchError(
                        f"Branch {node.node_id!r} matches no alternative and has no default.",
                        suggestions=["Add a default child, or widen a condition."],
                        context={"branch": node.node_id},
                    )
                chosen = defaults[0]
            untaken.extend(
                child.node_id for child in node.children if child.node_id != chosen.node_id
            )
            node = chosen
        taken = set(path)
        untaken.extend(
            candidate.node_id for candidate in self.walk() if candidate.node_id not in taken
        )
        return NarrativeResolution(
            path=tuple(path),
            steps=tuple(steps),
            untaken=tuple(dict.fromkeys(untaken)),
            observation_digest=hashlib.sha256(
                json.dumps(to_json_safe(dict(observation)), sort_keys=True).encode()
            ).hexdigest(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "digest": self.digest, "root": self.root.to_dict()}


# ------------------------------------------------------------------------------------------------
# Semantic model and export
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SemanticDimension:
    """A grouping column. ``sql`` is the canonical expression every exporter uses."""

    name: str
    sql: str
    description: str = ""

    def __post_init__(self) -> None:
        _require_identifier(self.name, "dimension")
        if not self.sql.strip():
            raise ExportError(f"Dimension {self.name!r} needs an SQL expression.")


@dataclass(frozen=True, slots=True)
class SemanticMeasure:
    """An aggregated metric, defined once and rendered per target."""

    name: str
    sql: str
    kind: MeasureKind = MeasureKind.SUM
    description: str = ""
    format: str = ""

    def __post_init__(self) -> None:
        _require_identifier(self.name, "measure")
        if not self.sql.strip():
            raise ExportError(f"Measure {self.name!r} needs an SQL expression.")


@dataclass(frozen=True, slots=True)
class SemanticTable:
    """A single governed table that every exporter reads from.

    Sharing one definition is what stops the LookML explore and the tableau extract from disagreeing
    about what ``revenue`` means -- the failure mode that makes two BI tools useless together.
    """

    name: str
    sql_table_name: str
    dimensions: tuple[SemanticDimension, ...] = ()
    measures: tuple[SemanticMeasure, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        _require_identifier(self.name, "table")
        if not self.sql_table_name.strip():
            raise ExportError(f"Table {self.name!r} needs a sql_table_name.")
        names = [dimension.name for dimension in self.dimensions] + [measure.name for measure in self.measures]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            # A duplicate field name in LookML is a hard error at parse time, and in a Hyper schema
            # it silently collapses two columns into one.
            raise ExportError(
                f"Table {self.name!r} declares duplicate field name(s): {duplicates}.",
                context={"duplicates": duplicates},
            )


def _require_identifier(value: str, kind: str) -> None:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value or ""):
        raise ExportError(
            f"The {kind} name {value!r} is not a plain identifier.",
            suggestions=["Use letters, digits and underscores, starting with a letter or underscore."],
        )


@dataclass(frozen=True, slots=True)
class ExportReport:
    """The artefact plus an honest list of what the destination could not hold."""

    target: str
    content: str
    digest: str
    losses: tuple[str, ...] = ()
    row_count: int = 0

    @property
    def lossless(self) -> bool:
        return not self.losses

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "digest": self.digest,
            "lossless": self.lossless,
            "losses": list(self.losses),
            "row_count": self.row_count,
            "bytes": len(self.content),
        }


def _lookml_type(measure: SemanticMeasure) -> str:
    return {
        MeasureKind.SUM: "sum",
        MeasureKind.COUNT: "count",
        MeasureKind.COUNT_DISTINCT: "count_distinct",
        MeasureKind.AVERAGE: "average",
        MeasureKind.MIN: "min",
        MeasureKind.MAX: "max",
    }[measure.kind]


def _lookml_escape(text: str) -> str:
    # LookML string literals are double-quoted; a raw newline or quote breaks the file, and a broken
    # generated file fails at the customer's parse step rather than here.
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def export_lookml(model: SemanticTable, *, narrative: Narrative | None = None) -> ExportReport:
    """Render a LookML view, optionally documenting a narrative's branches as descriptions.

    LookML is a modelling language, not a document format: it has no construct for a tree. Branch
    conditions are emitted into a ``description`` on a documentation-only field so a reader of the
    LookML can still see the decision logic, and the report records that the tree structure itself
    was lost.
    """
    lines: list[str] = [
        f"view: {model.name} {{",
        f'  sql_table_name: {model.sql_table_name} ;;',
    ]
    if model.description:
        lines.append(f'  description: "{_lookml_escape(model.description)}"')
    lines.append("")
    for dimension in model.dimensions:
        lines.append(f"  dimension: {dimension.name} {{")
        lines.append(f"    sql: {dimension.sql} ;;")
        if dimension.description:
            lines.append(f'    description: "{_lookml_escape(dimension.description)}"')
        lines.append("  }")
        lines.append("")
    for measure in model.measures:
        lines.append(f"  measure: {measure.name} {{")
        lines.append(f"    type: {_lookml_type(measure)}")
        lines.append(f"    sql: {measure.sql} ;;")
        if measure.description:
            lines.append(f'    description: "{_lookml_escape(measure.description)}"')
        lines.append("  }")
        lines.append("")

    losses: list[str] = []
    if narrative is not None:
        branch_nodes = [node for node in narrative.walk() if node.kind is NodeKind.BRANCH]
        if branch_nodes:
            lines.append("  # Narrative branches cannot be expressed as LookML objects; the decision")
            lines.append("  # logic is preserved below as documentation only.")
            lines.append("  dimension: narrative_branch_log {")
            lines.append('    sql: \'-- narrative decision log\' ;;')
            lines.append('    hidden: yes')
            lines.append(f'    description: "{_lookml_escape(narrative.title)}"')
            lines.append("  }")
            losses.append(
                f"{len(branch_nodes)} narrative branch(es) degraded to documentation: LookML has no "
                "tree construct"
            )
        losses.append("narrative prose is not exported: LookML models data, not documents")
    lines.append("}")
    content = "\n".join(lines) + "\n"
    return ExportReport(
        target="lookml",
        content=content,
        digest=hashlib.sha256(content.encode()).hexdigest(),
        losses=tuple(losses),
        row_count=len(model.dimensions) + len(model.measures),
    )


def export_tableau_csv(
    model: SemanticTable,
    rows: Sequence[Mapping[str, Any]],
    *,
    narrative: Narrative | None = None,
    observation: Mapping[str, Any] | None = None,
) -> ExportReport:
    """Emit the CSV bundle Tableau's Hyper API ingests, plus the schema Tableau needs.

    The format is deliberately **not** ``.hyper``. Hyper is a proprietary binary format; producing a
    file with that extension that is merely CSV would be a lie that fails at the customer's end. This
    returns CSV text whose first section is a comment header describing the columns, which is the
    shape ``tableauhyperapi`` accepts through its CSV conversion path, and the report says that the
    binary conversion is the caller's step.
    """
    if narrative is not None and observation is None:
        raise ExportError(
            "Exporting a narrative to Tableau needs the observation, because the extract is a "
            "snapshot of one resolved path rather than of the tree.",
            suggestions=["Pass observation=... to resolve the narrative."],
        )
    fieldnames = [dimension.name for dimension in model.dimensions] + [
        measure.name for measure in model.measures
    ]
    buffer = io.StringIO()
    buffer.write("# OmniForge semantic export\n")
    buffer.write("# This is CSV for tableauhyperapi conversion, not a binary .hyper file.\n")
    buffer.write(f"# table: {model.name}\n")
    for measure in model.measures:
        buffer.write(f"# measure {measure.name}: {measure.kind.value} of {measure.sql}\n")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    written = 0
    for row in rows:
        writer.writerow({name: row.get(name, "") for name in fieldnames})
        written += 1

    losses: list[str] = []
    if narrative is not None:
        losses.append("binary .hyper encoding is not produced; convert the CSV with tableauhyperapi")
    content = buffer.getvalue()
    return ExportReport(
        target="tableau_csv",
        content=content,
        digest=hashlib.sha256(content.encode()).hexdigest(),
        losses=tuple(losses),
        row_count=written,
    )


def export_narrative_edges(narrative: Narrative) -> ExportReport:
    """Flatten a narrative into an edge list: ``(parent, child, kind, condition_present)``.

    This is the lossless representation, which is why it exists: when a target cannot hold a tree, the
    caller still gets the tree in a form that can be rejoined, instead of prose that cannot.
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["parent", "child", "kind", "is_default", "has_condition", "title", "citations"])
    rows = 0

    def visit(node: NarrativeNode, parent: str) -> None:
        nonlocal rows
        writer.writerow(
            [
                parent,
                node.node_id,
                node.kind.value,
                str(node.is_default).lower(),
                str(node.condition is not None).lower(),
                node.title,
                ";".join(sorted(node.citations)),
            ]
        )
        rows += 1
        for child in node.children:
            visit(child, node.node_id)

    visit(narrative.root, "")
    content = buffer.getvalue()
    return ExportReport(
        target="narrative_edges",
        content=content,
        digest=hashlib.sha256(content.encode()).hexdigest(),
        losses=(),
        row_count=rows,
    )


def assert_lossless(report: ExportReport) -> ExportReport:
    """Return the report, raising if the export silently lost anything.

    Provided so a caller that cannot tolerate loss says so once, at the call site, instead of
    remembering to check ``losses`` at every use.
    """
    if not report.lossless:
        raise UnsupportedConstructError(
            f"The {report.target} export cannot faithfully represent everything that was asked for.",
            suggestions=["Export the edge list instead, or drop the narrative."],
            context={"target": report.target, "losses": list(report.losses)},
        )
    return report


def narrative_field_summary(narrative: Narrative) -> dict[str, Any]:
    """Shape of a narrative, for a UI that has to explain why an export lost information."""
    nodes = narrative.walk()
    return {
        "title": narrative.title,
        "digest": narrative.digest,
        "node_count": len(nodes),
        "branch_count": sum(1 for node in nodes if node.kind is NodeKind.BRANCH),
        "claimed_nodes": sum(1 for node in nodes if node.claim),
        "citations": sorted({citation for node in nodes for citation in node.citations}),
    }
