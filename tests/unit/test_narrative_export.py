"""Tests for branching narratives and BI export (Phase 4, B25).

Two properties are load-bearing and get adversarial treatment:

1. **Resolution is unambiguous.** A branch whose conditions both hold, or whose conditions all fail
   with no default, must raise. A tie-break would let two runs of the same narrative disagree, and a
   narrative that resolves differently on different runs cannot be cited by an auditor.
2. **Export loses nothing quietly.** Every exporter reports what its target cannot represent, and
   :func:`assert_lossless` turns that into a refusal for callers who cannot tolerate loss. The test
   for this is negative: a narrative export to LookML must *declare* its degradation rather than
   appear lossless.
"""

from __future__ import annotations

import csv
import io
import json

import pytest

from omniforge.core.exceptions import OmniForgeError
from omniforge.reporting.narrative_export import (
    AmbiguousBranchError,
    ExportError,
    ExportReport,
    MeasureKind,
    Narrative,
    NarrativeError,
    NarrativeNode,
    NarrativeResolution,
    NodeKind,
    SemanticDimension,
    SemanticMeasure,
    SemanticTable,
    UnsupportedConstructError,
    assert_lossless,
    export_lookml,
    export_narrative_edges,
    export_tableau_csv,
    narrative_field_summary,
)


def high_risk(observation: dict) -> bool:
    return bool(observation.get("risk") == "high")


def low_risk(observation: dict) -> bool:
    return bool(observation.get("risk") == "low")


def branching_narrative() -> Narrative:
    """A three-level narrative: assess, then branch on risk, then branch on drift."""
    root = NarrativeNode(
        node_id="assess",
        title="Assessment",
        kind=NodeKind.BRANCH,
        claim="The model was assessed against its validation cohort.",
        citations=("digest-assess",),
        children=(
            NarrativeNode(
                node_id="high",
                title="High risk",
                claim="Validation findings are open and must be closed before promotion.",
                condition=high_risk,
                citations=("digest-high",),
            ),
            NarrativeNode(
                node_id="low",
                title="Low risk",
                kind=NodeKind.BRANCH,
                condition=low_risk,
                children=(
                    NarrativeNode(
                        node_id="low-drift",
                        title="No drift",
                        claim="No drift was detected in the trailing window.",
                        condition=lambda obs: not obs.get("drift", False),
                        citations=("digest-drift",),
                    ),
                    NarrativeNode(
                        node_id="low-drift-detected",
                        title="Drift",
                        claim="Drift was detected; a retrain is scheduled.",
                        condition=lambda obs: bool(obs.get("drift", False)),
                        citations=("digest-drift-2",),
                    ),
                ),
            ),
            NarrativeNode(
                node_id="unknown",
                title="Unknown",
                claim="The risk tier is unrecorded, so no conclusion is drawn.",
                is_default=True,
            ),
        ),
    )
    return Narrative("Model review", root)


# ------------------------------------------------------------------------------------------------
# Narative structure
# ------------------------------------------------------------------------------------------------


class TestNarrativeNode:
    def test_branch_requires_children(self) -> None:
        with pytest.raises(NarrativeError, match="no children"):
            NarrativeNode(node_id="b", title="B", kind=NodeKind.BRANCH)

    def test_non_branch_may_not_have_children(self) -> None:
        with pytest.raises(NarrativeError, match="is not a branch"):
            NarrativeNode(
                node_id="c", title="C", children=(NarrativeNode(node_id="d", title="D"),),
            )

    def test_two_defaults_are_refused(self) -> None:
        with pytest.raises(NarrativeError, match="more than one default"):
            NarrativeNode(
                node_id="b", title="B", kind=NodeKind.BRANCH,
                children=(
                    NarrativeNode(node_id="a", title="A", is_default=True),
                    NarrativeNode(node_id="c", title="C", is_default=True),
                ),
            )

    def test_default_may_not_carry_a_condition(self) -> None:
        with pytest.raises(NarrativeError, match="must not also carry a condition"):
            NarrativeNode(
                node_id="b", title="B", kind=NodeKind.BRANCH,
                children=(NarrativeNode(node_id="a", title="A", is_default=True, condition=high_risk),),
            )

    def test_conditional_child_must_have_a_condition(self) -> None:
        with pytest.raises(NarrativeError, match="has no condition"):
            NarrativeNode(
                node_id="b", title="B", kind=NodeKind.BRANCH,
                children=(NarrativeNode(node_id="a", title="A"),),
            )

    def test_node_id_and_title_are_required(self) -> None:
        with pytest.raises(NarrativeError, match="node_id"):
            NarrativeNode(node_id=" ", title="T")
        with pytest.raises(NarrativeError, match="title"):
            NarrativeNode(node_id="n", title=" ")

    def test_digest_is_structural_and_stable(self) -> None:
        node = NarrativeNode(node_id="c", title="C", claim="x")
        assert node.digest == node.digest
        assert node.digest != NarrativeNode(node_id="c", title="C", claim="y").digest

    def test_digest_includes_children(self) -> None:
        # A branch cannot be childless, so compare two branches with different children.
        one = NarrativeNode(
            node_id="b", title="B", kind=NodeKind.BRANCH,
            children=(NarrativeNode(node_id="c", title="C", is_default=True),),
        )
        two = NarrativeNode(
            node_id="b", title="B", kind=NodeKind.BRANCH,
            children=(
                NarrativeNode(node_id="c", title="C", is_default=True),
                NarrativeNode(node_id="d", title="D", condition=lambda obs: True),
            ),
        )
        assert one.digest != two.digest

    def test_to_dict_marks_condition_presence_without_serialising_it(self) -> None:
        node = NarrativeNode(node_id="c", title="C", condition=high_risk)
        payload = json.loads(json.dumps(node.to_dict()))
        assert payload["has_condition"] is True
        assert "condition" not in payload


class TestNarrativeResolution:
    def test_high_risk_path(self) -> None:
        resolution = branching_narrative().resolve({"risk": "high"})
        assert resolution.path == ("assess", "high")
        assert "must be closed" in resolution.text
        assert resolution.citations == ("digest-assess", "digest-high")

    def test_low_risk_with_drift(self) -> None:
        resolution = branching_narrative().resolve({"risk": "low", "drift": True})
        assert resolution.path == ("assess", "low", "low-drift-detected")
        assert "retrain" in resolution.text

    def test_low_risk_without_drift(self) -> None:
        resolution = branching_narrative().resolve({"risk": "low", "drift": False})
        assert resolution.path == ("assess", "low", "low-drift")

    def test_unknown_risk_takes_the_default(self) -> None:
        resolution = branching_narrative().resolve({"risk": "medium"})
        assert resolution.path == ("assess", "unknown")
        assert "no conclusion" in resolution.text

    def test_untaken_nodes_are_reported(self) -> None:
        resolution = branching_narrative().resolve({"risk": "high"})
        assert "low" in resolution.untaken
        assert "unknown" in resolution.untaken
        assert "high" not in resolution.untaken

    def test_two_matching_conditions_raise(self) -> None:
        # Not a tie-break: a narrative that resolves differently on two runs cannot be cited.
        node = NarrativeNode(
            node_id="b", title="B", kind=NodeKind.BRANCH,
            children=(
                NarrativeNode(node_id="x", title="X", condition=lambda obs: True),
                NarrativeNode(node_id="y", title="Y", condition=lambda obs: True),
            ),
        )
        with pytest.raises(AmbiguousBranchError) as exc_info:
            Narrative("t", node).resolve({})
        assert exc_info.value.context["matched"] == ["x", "y"]

    def test_no_match_and_no_default_raises(self) -> None:
        node = NarrativeNode(
            node_id="b", title="B", kind=NodeKind.BRANCH,
            children=(NarrativeNode(node_id="x", title="X", condition=lambda obs: False),),
        )
        with pytest.raises(AmbiguousBranchError, match="no default"):
            Narrative("t", node).resolve({})

    def test_resolution_is_deterministic(self) -> None:
        narrative = branching_narrative()
        first = narrative.resolve({"risk": "low", "drift": True})
        second = narrative.resolve({"risk": "low", "drift": True})
        assert first.path == second.path
        assert first.observation_digest == second.observation_digest

    def test_different_observations_have_different_digests(self) -> None:
        narrative = branching_narrative()
        assert (
            narrative.resolve({"risk": "high"}).observation_digest
            != narrative.resolve({"risk": "low"}).observation_digest
        )

    def test_title_is_required(self) -> None:
        with pytest.raises(NarrativeError, match="title"):
            Narrative(" ", NarrativeNode(node_id="r", title="R"))

    def test_walk_returns_every_node_in_declaration_order(self) -> None:
        ids = [node.node_id for node in branching_narrative().walk()]
        assert ids[0] == "assess"
        assert set(ids) == {"assess", "high", "low", "low-drift", "low-drift-detected", "unknown"}

    def test_narrative_digest_covers_the_tree(self) -> None:
        assert branching_narrative().digest == branching_narrative().digest
        other = Narrative("Model review", NarrativeNode(node_id="assess", title="Assessment"))
        assert branching_narrative().digest != other.digest

    def test_resolution_serialises_to_json(self) -> None:
        payload = json.loads(json.dumps(branching_narrative().resolve({"risk": "high"}).to_dict()))
        assert payload["path"] == ["assess", "high"]
        assert isinstance(payload["untaken"], list)


# ------------------------------------------------------------------------------------------------
# Semantic model
# ------------------------------------------------------------------------------------------------


def semantic_table() -> SemanticTable:
    return SemanticTable(
        name="churn_scores",
        sql_table_name="analytics.churn_scores",
        description='Model "churn" scores',
        dimensions=(
            SemanticDimension(name="region", sql="region", description="Sales region"),
            SemanticDimension(name="scored_on", sql="scored_on"),
        ),
        measures=(
            SemanticMeasure(name="total_revenue", sql="revenue", kind=MeasureKind.SUM),
            SemanticMeasure(name="accounts", sql="account_id", kind=MeasureKind.COUNT_DISTINCT),
        ),
    )


class TestSemanticModel:
    def test_identifiers_are_validated(self) -> None:
        with pytest.raises(ExportError, match="plain identifier"):
            SemanticDimension(name="bad name", sql="x")
        with pytest.raises(ExportError, match="plain identifier"):
            SemanticMeasure(name="1bad", sql="x")
        with pytest.raises(ExportError, match="plain identifier"):
            SemanticTable(name="bad-name", sql_table_name="t")

    def test_sql_expressions_are_required(self) -> None:
        with pytest.raises(ExportError, match="needs an SQL expression"):
            SemanticDimension(name="d", sql="  ")
        with pytest.raises(ExportError, match="needs an SQL expression"):
            SemanticMeasure(name="m", sql="  ")
        with pytest.raises(ExportError, match="sql_table_name"):
            SemanticTable(name="t", sql_table_name=" ")

    def test_duplicate_field_names_are_refused(self) -> None:
        # A duplicate collapses two columns in a Hyper schema and fails at LookML parse time.
        with pytest.raises(ExportError, match="duplicate"):
            SemanticTable(
                name="t", sql_table_name="t",
                dimensions=(SemanticDimension(name="x", sql="x"),),
                measures=(SemanticMeasure(name="x", sql="y"),),
            )


class TestLookMLExport:
    def test_emits_a_view_with_fields(self) -> None:
        report = export_lookml(semantic_table())
        assert report.target == "lookml"
        assert "view: churn_scores {" in report.content
        assert "dimension: region {" in report.content
        assert "measure: total_revenue {" in report.content
        assert "type: count_distinct" in report.content
        assert report.row_count == 4

    def test_quotes_in_descriptions_are_escaped(self) -> None:
        # A raw double quote breaks the generated file at the customer's parse step, not here.
        report = export_lookml(semantic_table())
        assert 'description: "Model \\"churn\\" scores"' in report.content

    def test_newlines_in_descriptions_are_escaped(self) -> None:
        table = SemanticTable(
            name="t", sql_table_name="t", description="line one\nline two",
        )
        assert "\\n" in export_lookml(table).content

    def test_clean_export_is_lossless(self) -> None:
        assert export_lookml(semantic_table()).lossless

    def test_narrative_export_declares_its_degradation(self) -> None:
        # LookML has no tree construct; the export must say so rather than appear complete.
        report = export_lookml(semantic_table(), narrative=branching_narrative())
        assert not report.lossless
        assert any("branch" in loss for loss in report.losses)
        assert any("prose" in loss for loss in report.losses)

    def test_digest_is_content_addressed(self) -> None:
        first = export_lookml(semantic_table())
        second = export_lookml(semantic_table())
        assert first.digest == second.digest
        other = export_lookml(
            SemanticTable(name="t", sql_table_name="t", dimensions=(SemanticDimension("a", "a"),))
        )
        assert first.digest != other.digest

    def test_report_serialises_to_json(self) -> None:
        payload = json.loads(json.dumps(export_lookml(semantic_table()).to_dict()))
        assert payload["lossless"] is True
        assert payload["target"] == "lookml"


class TestTableauExport:
    def test_emits_csv_for_the_hyper_api(self) -> None:
        report = export_tableau_csv(
            semantic_table(),
            [{"region": "north", "scored_on": "2026-01-01", "total_revenue": 10.0, "accounts": 2}],
        )
        assert report.target == "tableau_csv"
        assert "not a binary .hyper file" in report.content
        # Skip the comment header, then parse the CSV body.
        body = "\n".join(line for line in report.content.splitlines() if not line.startswith("#"))
        rows = list(csv.DictReader(io.StringIO(body)))
        assert rows[0]["region"] == "north"
        assert report.row_count == 1

    def test_extra_row_fields_are_ignored(self) -> None:
        report = export_tableau_csv(semantic_table(), [{"region": "north", "extra": "ignored"}])
        assert report.row_count == 1
        assert "extra" not in report.content

    def test_missing_row_fields_become_empty(self) -> None:
        report = export_tableau_csv(semantic_table(), [{"region": "north"}])
        assert "north" in report.content

    def test_binary_hyper_is_declared_absent(self) -> None:
        report = export_tableau_csv(semantic_table(), [], narrative=branching_narrative(), observation={"risk": "high"})
        assert any("hyper" in loss for loss in report.losses)

    def test_narrative_without_an_observation_is_refused(self) -> None:
        # An extract is a snapshot of one resolved path; without the observation there is no path.
        with pytest.raises(ExportError, match="needs the observation"):
            export_tableau_csv(semantic_table(), [], narrative=branching_narrative())

    def test_row_count_tracks_written_rows(self) -> None:
        report = export_tableau_csv(semantic_table(), [{"region": "a"}, {"region": "b"}])
        assert report.row_count == 2


class TestEdgeListExport:
    def test_round_trips_the_tree_shape(self) -> None:
        report = export_narrative_edges(branching_narrative())
        reader = csv.DictReader(io.StringIO(report.content))
        edges = list(reader)
        root = [edge for edge in edges if edge["parent"] == ""]
        assert len(root) == 1
        assert root[0]["child"] == "assess"
        assert {edge["child"] for edge in edges if edge["parent"] == "assess"} == {
            "high", "low", "unknown",
        }

    def test_edge_list_is_lossless(self) -> None:
        # This is the representation a caller should use when a target cannot hold a tree.
        assert export_narrative_edges(branching_narrative()).lossless

    def test_conditions_are_marked_but_not_serialised(self) -> None:
        report = export_narrative_edges(branching_narrative())
        reader = csv.DictReader(io.StringIO(report.content))
        by_child = {edge["child"]: edge for edge in reader}
        assert by_child["high"]["has_condition"] == "true"
        assert by_child["unknown"]["is_default"] == "true"
        assert by_child["unknown"]["has_condition"] == "false"

    def test_citations_travel_with_the_edges(self) -> None:
        report = export_narrative_edges(branching_narrative())
        assert "digest-assess" in report.content
        assert "digest-high" in report.content

    def test_row_count_matches_node_count(self) -> None:
        narrative = branching_narrative()
        assert export_narrative_edges(narrative).row_count == len(narrative.walk())


class TestLossinessGuard:
    def test_lossless_export_passes_the_guard(self) -> None:
        assert assert_lossless(export_lookml(semantic_table())).lossless

    def test_lossy_export_is_refused_when_fidelity_is_required(self) -> None:
        report = export_lookml(semantic_table(), narrative=branching_narrative())
        with pytest.raises(UnsupportedConstructError) as exc_info:
            assert_lossless(report)
        assert exc_info.value.context["target"] == "lookml"
        assert exc_info.value.context["losses"]

    def test_errored_target_names_the_reason(self) -> None:
        report = ExportReport(target="x", content="", digest="d", losses=("dropped a branch",))
        with pytest.raises(UnsupportedConstructError, match="cannot faithfully represent"):
            assert_lossless(report)


class TestFieldSummary:
    def test_summary_counts_branches_and_claims(self) -> None:
        summary = narrative_field_summary(branching_narrative())
        assert summary["node_count"] == 6
        assert summary["branch_count"] == 2
        assert summary["claimed_nodes"] == 5  # every node except the 'low' branch has a claim
        assert summary["citations"] == sorted(
            {"digest-assess", "digest-high", "digest-drift", "digest-drift-2"}
        )

    def test_summary_is_json_safe(self) -> None:
        payload = json.loads(json.dumps(narrative_field_summary(branching_narrative())))
        assert payload["title"] == "Model review"


class TestErrorHierarchy:
    def test_errors_inherit_from_omni_forge_error(self) -> None:
        for cls in (NarrativeError, AmbiguousBranchError, ExportError, UnsupportedConstructError):
            assert issubclass(cls, OmniForgeError)

    def test_error_codes_are_distinct(self) -> None:
        codes = {
            cls.default_error_code
            for cls in (NarrativeError, AmbiguousBranchError, ExportError, UnsupportedConstructError)
        }
        assert len(codes) == 4

    def test_unsupported_construct_is_an_export_error(self) -> None:
        assert issubclass(UnsupportedConstructError, ExportError)


class TestResolutionValue:
    def test_resolution_carries_steps(self) -> None:
        resolution = branching_narrative().resolve({"risk": "high"})
        assert all(isinstance(step, NarrativeNode) for step in resolution.steps)
        assert isinstance(resolution, NarrativeResolution)

    def test_text_omits_empty_claims(self) -> None:
        narrative = Narrative(
            "t",
            NarrativeNode(
                node_id="b", title="B", kind=NodeKind.BRANCH,
                children=(
                    NarrativeNode(node_id="x", title="X", claim="has a claim", condition=lambda o: True),
                ),
            ),
        )
        text = narrative.resolve({}).text
        assert "has a claim" in text
        # A step with no claim still contributes its title: the decision point stays named.
        assert text.count("B") == 1
        assert text.count("X") == 1
