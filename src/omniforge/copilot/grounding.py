"""Grounded natural-language analysis with assertion-level provenance (Phase 4, B4).

The claim this module makes is narrow and checkable: **every assertion in a generated narrative is
bound to a computation or a retrieval, and an assertion that cannot be bound is not emitted as a
claim.** That is the difference between a summary and a grounded summary, and it is what makes the
copilot's prose auditable.

Three mechanisms do the work:

* :class:`AnalysisContext` is the only way numbers enter a narrative. A value is registered together
  with the computation that produced it (an opaque ``derivation`` record: the SQL, the metric
  definition digest, the tool call) and the digest of that record. Text then *cites* registered values
  by placeholder (``{metric:auroc}``), and :meth:`AnalysisContext.render` refuses to substitute a
  placeholder that was never registered. A hallucinated number therefore has no way to reach the
  output: there is no code path that turns arbitrary prose into a value.
* :class:`ClaimVerifier` re-checks a rendered narrative against the context, recovering every
  numeric token and confirming it is *one of the registered values*, attributed to a source. A
  number that appears in the prose but not in the context is an :class:`UngroundedClaimError`.
* :class:`GroundedNarrative` carries the citation table, so a reader can go from a sentence to the
  exact derivation. Attribution is per assertion, not per document, which is the whole point: "the
  report was generated from data" is not a citation.

What is deliberately **not** claimed: numeric fidelity is checked against *registered* computations,
so a wrong computation that was honestly registered will be faithfully cited. This module detects
fabrication and unattributed numbers, not arithmetic errors in the analyses themselves -- those are
caught by the semantic layer's own tests. Saying so is the difference between a provenance system and
a truth serum.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.types import SerializableStrEnum
from omniforge.core.utils import to_json_safe


class ProvenanceError(OmniForgeError):
    """Base class for narrative-provenance failures."""

    default_error_code = "OmniForge-PROVENANCE-001"


class UnregisteredPlaceholderError(ProvenanceError):
    """Raised when a template cites a value that was never computed."""

    default_error_code = "OmniForge-PROVENANCE-002"


class UngroundedClaimError(ProvenanceError):
    """Raised when a rendered narrative contains a number no computation produced."""

    default_error_code = "OmniForge-PROVENANCE-003"


class DerivationKind(SerializableStrEnum):
    """How a value came to exist. The kind is part of the citation, not decoration."""

    QUERY = "query"
    METRIC = "metric"
    MODEL_OUTPUT = "model_output"
    RETRIEVAL = "retrieval"
    STATISTIC = "statistic"
    CONSTANT = "constant"


@dataclass(frozen=True, slots=True)
class Derivation:
    """The record of how a value was produced.

    ``payload`` holds the executable or reproducible material -- the SQL text, the metric definition
    digest, the tool call arguments -- and its digest is what the citation points at. Two derivations
    with the same digest are the same computation, so a narrative citing both is citing one thing.
    """

    kind: DerivationKind
    label: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ProvenanceError("A derivation needs a non-empty label.")

    @property
    def digest(self) -> str:
        material = json.dumps(
            {"kind": self.kind.value, "label": self.label, "payload": to_json_safe(dict(self.payload))},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "label": self.label,
            "payload": to_json_safe(dict(self.payload)),
            "digest": self.digest,
        }


@dataclass(frozen=True, slots=True)
class GroundedValue:
    """A computed value plus the derivation that produced it."""

    key: str
    value: float | str
    derivation: Derivation
    display: str | None = None

    def __post_init__(self) -> None:
        if not self.key.strip():
            raise ProvenanceError("A grounded value needs a non-empty key.")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            # A NaN or infinity in a narrative is worse than a missing number: it renders as a
            # plausible-looking token and means the analysis silently failed.
            raise ProvenanceError(
                f"Grounded value {self.key!r} is not finite ({self.value!r}); a narrative must not "
                "present the result of a failed computation as a number.",
                context={"key": self.key, "value": self.value},
            )

    @property
    def rendered(self) -> str:
        if self.display is not None:
            return self.display
        if isinstance(self.value, float):
            return _format_float(self.value)
        return str(self.value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "value": self.value,
            "rendered": self.rendered,
            "derivation": self.derivation.to_dict(),
        }


def _format_float(value: float) -> str:
    """Render a float without exponent notation when it is a plain decimal.

    ``1e-05`` in a business narrative reads as a different number from ``0.00001``, and readers of
    these reports are not always numerate in scientific notation. Very large and very small magnitudes
    keep the exponent because spelling them out would be worse.
    """
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    if 1e-6 < magnitude < 1e6:
        text = f"{value:.10f}".rstrip("0").rstrip(".")
        return text if text not in ("", "-") else "0"
    return f"{value:g}"


_PLACEHOLDER_RE = re.compile(r"\{([a-z_]+):([A-Za-z0-9_.\-]+)\}")
#: A *word* in prose. Numbers are extracted from words rather than matched directly, because a
#: number glued to letters or an underscore -- ``doc-7``, ``run_id_42``, ``v2`` -- is part of an
#: identifier and is not a claim about a quantity. Matching numbers first and then trying to reject
#: identifiers is a losing game: ``doc-7`` looks exactly like a subtraction.
#: A word, optionally led by a sign so that ``-0.25`` is one token and not a minus sign followed by
#: a quantity. The sign only attaches when a digit follows, which keeps hyphenated prose intact.
_NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
_WORD_RE = re.compile(rf"(?:{_NUMBER_RE.pattern})(?![\w-])|[A-Za-z0-9_][A-Za-z0-9_.-]*")


class AnalysisContext:
    """Registry of computed values that a narrative is allowed to cite."""

    def __init__(self) -> None:
        self._values: dict[str, GroundedValue] = {}

    def add(
        self,
        key: str,
        value: float | str,
        *,
        kind: DerivationKind,
        label: str | None = None,
        payload: Mapping[str, Any] | None = None,
        display: str | None = None,
    ) -> GroundedValue:
        """Register a computed value.

        Re-registering a key with *different* provenance is rejected: silently overwriting would mean
        an earlier assertion in a narrative now cites a computation that produces a different number.
        """
        if key in self._values:
            existing = self._values[key]
            candidate = GroundedValue(
                key=key, value=value, derivation=Derivation(kind, label or key, dict(payload or {})),
                display=display,
            )
            if existing.value != candidate.value:
                raise ProvenanceError(
                    f"Value {key!r} is already registered with a different result.",
                    context={"key": key, "existing": existing.value, "new": value},
                )
            if existing.derivation.digest != candidate.derivation.digest:
                raise ProvenanceError(
                    f"Value {key!r} is already registered with different provenance.",
                    context={"key": key, "existing": existing.derivation.digest},
                )
            return existing
        registered = GroundedValue(
            key=key, value=value, derivation=Derivation(kind, label or key, dict(payload or {})),
            display=display,
        )
        self._values[key] = registered
        return registered

    def get(self, key: str) -> GroundedValue:
        if key not in self._values:
            raise UnregisteredPlaceholderError(
                f"No value is registered under {key!r}; a narrative cannot cite what was not computed.",
                suggestions=["Register the value with AnalysisContext.add before rendering."],
                context={"key": key, "registered": sorted(self._values)},
            )
        return self._values[key]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._values

    def __len__(self) -> int:
        return len(self._values)

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._values))

    def render(self, template: str) -> str:
        """Substitute every ``{kind:key}`` placeholder, refusing unknown keys.

        The ``kind`` prefix is validated against the registered derivation's kind, so a template
        cannot present a retrieval as a metric result -- mislabelling the *type* of evidence is a
        quieter error than mislabelling the number, and just as misleading.
        """
        def substitute(match: re.Match[str]) -> str:
            kind_token, key = match.group(1), match.group(2)
            value = self.get(key)
            if value.derivation.kind.value != kind_token:
                raise ProvenanceError(
                    f"Placeholder {{kind:{key}}} declares kind {kind_token!r} but the value was "
                    f"derived as {value.derivation.kind.value!r}.",
                    context={"key": key, "declared": kind_token, "actual": value.derivation.kind.value},
                )
            return value.rendered

        return _PLACEHOLDER_RE.sub(substitute, template)

    def citations_for(self, text: str) -> tuple[Derivation, ...]:
        """Derivations cited by the placeholders that survive in ``text``'s template form."""
        seen: dict[str, Derivation] = {}
        for match in _PLACEHOLDER_RE.finditer(text):
            value = self._values.get(match.group(2))
            if value is not None:
                seen[value.derivation.digest] = value.derivation
        return tuple(seen[digest] for digest in sorted(seen))

    def to_dict(self) -> dict[str, Any]:
        return {"values": [self._values[key].to_dict() for key in self.keys]}


@dataclass(frozen=True, slots=True)
class Assertion:
    """One sentence of a narrative with its own citation list."""

    text: str
    citations: tuple[Derivation, ...] = ()

    @property
    def grounded(self) -> bool:
        return bool(self.citations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "grounded": self.grounded,
            "citations": [citation.to_dict() for citation in self.citations],
        }


@dataclass(frozen=True, slots=True)
class GroundedNarrative:
    """A narrative where every assertion carries its provenance, and the ungrounded ones are named."""

    title: str
    assertions: tuple[Assertion, ...]
    refused_claims: tuple[str, ...] = ()
    digest: str = ""

    @property
    def text(self) -> str:
        return "\n\n".join(assertion.text for assertion in self.assertions)

    @property
    def fully_grounded(self) -> bool:
        return bool(self.assertions) and all(assertion.grounded for assertion in self.assertions)

    @property
    def citation_count(self) -> int:
        return len({citation.digest for assertion in self.assertions for citation in assertion.citations})

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "text": self.text,
            "fully_grounded": self.fully_grounded,
            "citation_count": self.citation_count,
            "assertions": [assertion.to_dict() for assertion in self.assertions],
            "refused_claims": list(self.refused_claims),
            "digest": self.digest,
        }


class ClaimVerifier:
    """Re-derives the grounding of a rendered narrative from its text.

    This is the independent check, run *after* rendering: it recovers numeric tokens from the prose
    and confirms each one corresponds to a registered value. A hallucinated number that slipped past
    templating -- because a caller appended prose, or because a future code path bypassed
    :meth:`AnalysisContext.render` -- is caught here rather than shipped.
    """

    def __init__(self, context: AnalysisContext, *, allowed_literals: Iterable[str] = ()) -> None:
        self.context = context
        # Small integers appear in ordinary prose ("three of the five segments") without being
        # computed. They are allowed only by explicit listing, so the exemption is visible.
        self.allowed_literals = frozenset(str(item) for item in allowed_literals)

    def _known_renders(self) -> set[str]:
        known: set[str] = set()
        for key in self.context.keys:
            value = self.context.get(key)
            known.add(value.rendered)
            if isinstance(value.value, float):
                # Tolerate the same magnitude rendered slightly differently (trailing zeros,
                # percentage form) without tolerating a different value.
                known.add(f"{value.value:g}")
                known.add(_format_float(value.value))
        return known

    def verify(self, text: str) -> tuple[str, ...]:
        """Return the numeric tokens that could not be attributed. Empty means fully grounded."""
        known = self._known_renders() | self.allowed_literals
        unknown: list[str] = []
        for word_match in _WORD_RE.finditer(text):
            word = word_match.group(0).rstrip(".-")
            if not _NUMBER_RE.fullmatch(word):
                continue  # an identifier such as ``doc-7``, not a quantity
            if word in known or word.lstrip("+") in known:
                continue
            unknown.append(word)
        return tuple(unknown)

    def assert_grounded(self, text: str) -> None:
        unknown = self.verify(text)
        if unknown:
            raise UngroundedClaimError(
                f"The narrative contains {len(unknown)} number(s) that no registered computation "
                f"produced: {list(unknown)}.",
                suggestions=["Register the value, or remove the claim."],
                context={"unattributed": list(unknown), "registered": list(self.context.keys)},
            )


class GroundedReporter:
    """Builds a :class:`GroundedNarrative` from assertion templates.

    Args:
        context: The values the narrative may cite.
        allowed_literals: Numeric tokens that are permitted in prose without a computation, listed
            explicitly so the exemption is auditable.
    """

    def __init__(self, context: AnalysisContext, *, allowed_literals: Iterable[str] = ()) -> None:
        self.context = context
        self.verifier = ClaimVerifier(context, allowed_literals=allowed_literals)

    def assert_claim(self, template: str) -> Assertion:
        """Render one assertion, verify it, and attach exactly the derivations it cites."""
        rendered = self.context.render(template)
        citations = self.context.citations_for(template)
        if not citations:
            raise UngroundedClaimError(
                "An assertion with no citation is not a claim this reporter will emit: either cite a "
                "registered value or record the refusal.",
                context={"template": template, "rendered": rendered},
            )
        self.verifier.assert_grounded(rendered)
        return Assertion(text=rendered, citations=citations)

    def build(
        self,
        title: str,
        templates: Sequence[str],
        *,
        refused_claims: Sequence[str] = (),
    ) -> GroundedNarrative:
        """Render every assertion, then the whole text as one final grounding pass.

        The second pass matters because an individual assertion can be grounded while the joined
        document is not: concatenation is where an unregistered number gets appended.
        """
        if not title.strip():
            raise ProvenanceError("A narrative needs a title.")
        assertions = tuple(self.assert_claim(template) for template in templates)
        narrative = GroundedNarrative(
            title=title, assertions=assertions, refused_claims=tuple(refused_claims)
        )
        self.verifier.assert_grounded(narrative.text)
        material = json.dumps(narrative.to_dict(), sort_keys=True, separators=(",", ":"))
        return GroundedNarrative(
            title=narrative.title,
            assertions=narrative.assertions,
            refused_claims=narrative.refused_claims,
            digest=hashlib.sha256(material.encode("utf-8")).hexdigest(),
        )

    def refuse(self, title: str, reason: str) -> GroundedNarrative:
        """The honest empty answer: no evidence, no claim.

        This exists so that "nothing grounded could be said" is a first-class result with a recorded
        reason, rather than an empty string that a caller might mistake for a failure to try.
        """
        if not title.strip():
            raise ProvenanceError("A narrative needs a title.")
        narrative = GroundedNarrative(
            title=title,
            assertions=(),
            refused_claims=(reason,),
        )
        material = json.dumps(narrative.to_dict(), sort_keys=True, separators=(",", ":"))
        return GroundedNarrative(
            title=narrative.title,
            assertions=(),
            refused_claims=narrative.refused_claims,
            digest=hashlib.sha256(material.encode("utf-8")).hexdigest(),
        )
