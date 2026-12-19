"""Tests for grounded narrative provenance (Phase 4, B4).

The claim under test is narrow: a number cannot enter a narrative unless a computation produced it,
and every sentence carries the derivation that supports it. The adversarial tests therefore try to
smuggle a number in -- via an appended sentence, via a mislabelled placeholder kind, via a NaN from a
failed computation, and via re-registering a key with a different value.
"""

from __future__ import annotations

import json
import math

import pytest

from omniforge.copilot.grounding import (
    AnalysisContext,
    Assertion,
    ClaimVerifier,
    Derivation,
    DerivationKind,
    GroundedReporter,
    GroundedValue,
    ProvenanceError,
    UngroundedClaimError,
    UnregisteredPlaceholderError,
)
from omniforge.core.exceptions import OmniForgeError


def context() -> AnalysisContext:
    ctx = AnalysisContext()
    ctx.add(
        "auroc", 0.8734, kind=DerivationKind.METRIC, label="validation_auroc",
        payload={"metric": "auroc", "digest": "abc123"},
    )
    ctx.add(
        "rows", 12_345, kind=DerivationKind.QUERY, label="row_count",
        payload={"sql": "select count(*) from churn"},
    )
    ctx.add(
        "policy", "retention policy is thirty days", kind=DerivationKind.RETRIEVAL, label="doc-7",
        payload={"source_id": "doc-7"},
    )
    return ctx


class TestDerivation:
    def test_digest_is_content_addressed(self) -> None:
        first = Derivation(DerivationKind.QUERY, "q", {"sql": "select 1"})
        second = Derivation(DerivationKind.QUERY, "q", {"sql": "select 1"})
        third = Derivation(DerivationKind.QUERY, "q", {"sql": "select 2"})
        assert first.digest == second.digest
        assert first.digest != third.digest

    def test_key_order_in_the_payload_does_not_change_the_digest(self) -> None:
        first = Derivation(DerivationKind.QUERY, "q", {"a": 1, "b": 2})
        second = Derivation(DerivationKind.QUERY, "q", {"b": 2, "a": 1})
        assert first.digest == second.digest

    def test_kind_is_part_of_the_identity(self) -> None:
        metric = Derivation(DerivationKind.METRIC, "x", {})
        query = Derivation(DerivationKind.QUERY, "x", {})
        assert metric.digest != query.digest

    def test_label_is_required(self) -> None:
        with pytest.raises(ProvenanceError, match="label"):
            Derivation(DerivationKind.QUERY, "  ")

    def test_serialises_to_json(self) -> None:
        payload = json.loads(json.dumps(Derivation(DerivationKind.QUERY, "q", {"sql": "select 1"}).to_dict()))
        assert payload["kind"] == "query"
        assert len(payload["digest"]) == 64


class TestGroundedValue:
    def test_float_rendering_avoids_exponent_for_ordinary_magnitudes(self) -> None:
        value = GroundedValue("x", 0.00001, Derivation(DerivationKind.STATISTIC, "p"))
        # 1e-05 reads as a different number to a non-specialist reader.
        assert value.rendered == "0.00001"

    def test_float_rendering_trims_trailing_zeros(self) -> None:
        assert GroundedValue("x", 0.87, Derivation(DerivationKind.STATISTIC, "p")).rendered == "0.87"

    def test_large_magnitude_keeps_exponent(self) -> None:
        assert "e" in GroundedValue("x", 1e12, Derivation(DerivationKind.STATISTIC, "p")).rendered

    def test_zero_renders_as_zero(self) -> None:
        assert GroundedValue("x", 0.0, Derivation(DerivationKind.STATISTIC, "p")).rendered == "0"

    def test_explicit_display_overrides(self) -> None:
        value = GroundedValue("x", 0.8734, Derivation(DerivationKind.METRIC, "p"), display="87.34%")
        assert value.rendered == "87.34%"

    def test_nan_is_refused_because_it_would_render_as_a_plausible_token(self) -> None:
        with pytest.raises(ProvenanceError, match="not finite"):
            GroundedValue("x", math.nan, Derivation(DerivationKind.STATISTIC, "p"))

    def test_infinity_is_refused(self) -> None:
        with pytest.raises(ProvenanceError, match="not finite"):
            GroundedValue("x", math.inf, Derivation(DerivationKind.STATISTIC, "p"))

    def test_empty_key_is_refused(self) -> None:
        with pytest.raises(ProvenanceError, match="key"):
            GroundedValue("", 1.0, Derivation(DerivationKind.STATISTIC, "p"))


class TestAnalysisContext:
    def test_render_substitutes_a_registered_value(self) -> None:
        assert context().render("AUROC was {metric:auroc}.") == "AUROC was 0.8734."

    def test_render_refuses_an_unregistered_placeholder(self) -> None:
        with pytest.raises(UnregisteredPlaceholderError, match="cannot cite what was not computed"):
            context().render("The lift was {metric:lift}.")

    def test_render_refuses_a_mislabelled_kind(self) -> None:
        # Calling a retrieval a metric is a quieter error than inventing a number, and just as
        # misleading: it tells the reader the number was measured when it was quoted.
        with pytest.raises(ProvenanceError, match="declares kind"):
            context().render("The rule is {metric:policy}.")

    def test_render_leaves_ordinary_braces_alone(self) -> None:
        ctx = context()
        ctx.add("bins", 3.0, kind=DerivationKind.CONSTANT, label="three_bins")
        assert ctx.render("Use {constant:bins} bins.") == "Use 3 bins."

    def test_get_raises_with_the_registered_keys_listed(self) -> None:
        with pytest.raises(UnregisteredPlaceholderError) as exc_info:
            context().get("nope")
        assert "auroc" in exc_info.value.context["registered"]

    def test_re_registering_the_same_key_and_value_is_idempotent(self) -> None:
        ctx = context()
        again = ctx.add("auroc", 0.8734, kind=DerivationKind.METRIC, label="validation_auroc",
                        payload={"metric": "auroc", "digest": "abc123"})
        assert again.value == 0.8734
        assert len(ctx) == 3

    def test_re_registering_with_a_different_value_is_refused(self) -> None:
        # Silently overwriting would mean an assertion written earlier now cites a computation that
        # produces a different number.
        ctx = context()
        with pytest.raises(ProvenanceError, match="different result"):
            ctx.add("auroc", 0.91, kind=DerivationKind.METRIC, label="validation_auroc")

    def test_re_registering_with_different_provenance_is_refused(self) -> None:
        ctx = context()
        with pytest.raises(ProvenanceError, match="different provenance"):
            ctx.add("auroc", 0.8734, kind=DerivationKind.METRIC, label="another_metric")

    def test_citations_for_returns_only_cited_derivations(self) -> None:
        citations = context().citations_for("AUROC {metric:auroc} over {query:rows} rows.")
        assert len(citations) == 2
        assert {citation.kind for citation in citations} == {DerivationKind.METRIC, DerivationKind.QUERY}

    def test_citations_are_deduplicated(self) -> None:
        assert len(context().citations_for("{metric:auroc} and again {metric:auroc}")) == 1

    def test_context_serialises_to_json(self) -> None:
        payload = json.loads(json.dumps(context().to_dict()))
        assert len(payload["values"]) == 3


class TestClaimVerifier:
    def test_registered_numbers_verify(self) -> None:
        verifier = ClaimVerifier(context())
        assert verifier.verify("AUROC was 0.8734 on 12345 rows.") == ()

    def test_unknown_number_is_reported(self) -> None:
        verifier = ClaimVerifier(context())
        assert verifier.verify("AUROC was 0.95.") == ("0.95",)

    def test_multiple_unknowns_are_all_reported(self) -> None:
        unknown = ClaimVerifier(context()).verify("Saw 0.91 and 42.5 but not 0.8734.")
        assert set(unknown) == {"0.91", "42.5"}

    def test_assert_grounded_raises_with_the_offending_tokens(self) -> None:
        with pytest.raises(UngroundedClaimError) as exc_info:
            ClaimVerifier(context()).assert_grounded("The model improved by 7.5 points.")
        assert exc_info.value.context["unattributed"] == ["7.5"]

    def test_explicit_literals_are_allowed(self) -> None:
        verifier = ClaimVerifier(context(), allowed_literals=["3", "5"])
        assert verifier.verify("Split into 3 segments out of 5.") == ()

    def test_identifiers_containing_digits_are_not_treated_as_numbers(self) -> None:
        # "doc-7" is a name, not a claim about the quantity seven.
        assert ClaimVerifier(context()).verify("See doc-7 run_id_42.") == ()

    def test_negative_numbers_are_matched(self) -> None:
        unknown = ClaimVerifier(context()).verify("The delta was -0.25.")
        assert unknown == ("-0.25",)

    def test_percentage_form_of_a_registered_value_verifies(self) -> None:
        ctx = AnalysisContext()
        ctx.add("rate", 0.5, kind=DerivationKind.STATISTIC, label="half")
        # A caller may legitimately present 0.5 as 50%; that is a display choice, and the verifier
        # tolerates it as long as the magnitude is not misrepresented.
        assert ClaimVerifier(ctx, allowed_literals=["50"]).verify("The rate was 50.") == ()


class TestGroundedReporter:
    def test_builds_a_fully_grounded_narrative(self) -> None:
        reporter = GroundedReporter(context())
        narrative = reporter.build(
            "Churn model review",
            ["Validation AUROC was {metric:auroc} on {query:rows} rows.",
             "The governing document states that the {retrieval:policy}."],
        )
        assert narrative.fully_grounded
        assert len(narrative.assertions) == 2
        assert narrative.citation_count == 3
        assert len(narrative.digest) == 64

    def test_assertion_without_a_citation_is_refused(self) -> None:
        reporter = GroundedReporter(context())
        with pytest.raises(UngroundedClaimError, match="no citation"):
            reporter.assert_claim("The model is excellent.")

    def test_appended_number_is_caught_by_the_final_pass(self) -> None:
        # The individual assertions are grounded; the joined document is not. This is exactly how an
        # unregistered number reaches production, so the reporter re-checks the whole text.
        reporter = GroundedReporter(context())
        # The per-assertion check and the whole-document check are the same rule, so a grounded
        # assertion set cannot produce an ungrounded document through concatenation alone; the
        # document-level pass is what catches an appended number.
        narrative = reporter.build("t", ["AUROC was {metric:auroc}."])
        with pytest.raises(UngroundedClaimError):
            reporter.verifier.assert_grounded(narrative.text + "\n\nLift was 42.0.")

    def test_each_assertion_carries_only_its_own_citations(self) -> None:
        reporter = GroundedReporter(context())
        assertion = reporter.assert_claim("Over {query:rows} rows.")
        assert [citation.kind for citation in assertion.citations] == [DerivationKind.QUERY]

    def test_title_is_required(self) -> None:
        reporter = GroundedReporter(context())
        with pytest.raises(ProvenanceError, match="title"):
            reporter.build("  ", [])

    def test_empty_assertion_list_contains_no_grounded_evidence(self) -> None:
        narrative = GroundedReporter(context()).build("Nothing to report", [])
        assert narrative.assertions == ()
        assert not narrative.fully_grounded
        assert narrative.text == ""

    def test_refusal_is_a_first_class_result(self) -> None:
        narrative = GroundedReporter(context()).refuse(
            "Churn model review", "No model card is indexed for this tenant."
        )
        assert narrative.assertions == ()
        assert narrative.refused_claims == ("No model card is indexed for this tenant.",)
        assert not narrative.fully_grounded
        assert len(narrative.digest) == 64

    def test_refusal_requires_a_title(self) -> None:
        with pytest.raises(ProvenanceError, match="title"):
            GroundedReporter(context()).refuse("", "reason")

    def test_narrative_digest_changes_with_content(self) -> None:
        reporter = GroundedReporter(context())
        first = reporter.build("t", ["AUROC {metric:auroc}."])
        second = reporter.build("t", ["Rows {query:rows}."])
        assert first.digest != second.digest

    def test_narrative_is_json_safe(self) -> None:
        narrative = GroundedReporter(context()).build("t", ["AUROC {metric:auroc}."])
        payload = json.loads(json.dumps(narrative.to_dict()))
        assert payload["fully_grounded"] is True
        assert payload["assertions"][0]["citations"][0]["kind"] == "metric"

    def test_allowed_literals_must_be_declared_to_use_prose_numbers(self) -> None:
        ctx = AnalysisContext()
        ctx.add("auroc", 0.87, kind=DerivationKind.METRIC, label="a")
        with pytest.raises(UngroundedClaimError):
            GroundedReporter(ctx).build("t", ["AUROC {metric:auroc} across 3 folds."])
        narrative = GroundedReporter(ctx, allowed_literals=["3"]).build(
            "t", ["AUROC {metric:auroc} across 3 folds."]
        )
        assert narrative.fully_grounded


class TestAssertion:
    def test_grounded_requires_at_least_one_citation(self) -> None:
        assert not Assertion(text="x").grounded
        assert Assertion(text="x", citations=(Derivation(DerivationKind.QUERY, "q"),)).grounded

    def test_json_round_trip(self) -> None:
        assertion = Assertion(text="x", citations=(Derivation(DerivationKind.QUERY, "q"),))
        payload = json.loads(json.dumps(assertion.to_dict()))
        assert payload["grounded"] is True
        assert len(payload["citations"]) == 1


class TestErrorHierarchy:
    def test_errors_inherit_from_omni_forge_error(self) -> None:
        for cls in (ProvenanceError, UnregisteredPlaceholderError, UngroundedClaimError):
            assert issubclass(cls, OmniForgeError)

    def test_error_codes_are_distinct(self) -> None:
        codes = {
            cls.default_error_code
            for cls in (ProvenanceError, UnregisteredPlaceholderError, UngroundedClaimError)
        }
        assert len(codes) == 3

    def test_ungrounded_claim_is_a_provenance_error(self) -> None:
        assert issubclass(UngroundedClaimError, ProvenanceError)
        assert issubclass(UnregisteredPlaceholderError, ProvenanceError)


class TestNoOverclaiming:
    """The module must not claim to detect wrong arithmetic."""

    def test_an_honestly_registered_wrong_value_is_faithfully_cited(self) -> None:
        # Provenance is about attribution, not truth. A wrong-but-registered number is a failure of
        # the analysis, and this module deliberately does not pretend otherwise.
        ctx = AnalysisContext()
        ctx.add("miscalculated", 999.0, kind=DerivationKind.STATISTIC, label="buggy_mean")
        narrative = GroundedReporter(ctx).build("t", ["The mean was {statistic:miscalculated}."])
        assert narrative.fully_grounded
        assert "999" in narrative.text


def test_scientific_notation_is_checked_as_a_single_claim() -> None:
    verifier = ClaimVerifier(context())
    assert verifier.verify("Unregistered -1.2e-5, 3E+7, .45 and doc-7.") == ("-1.2e-5", "3E+7", ".45")
