"""Governed retrieval over governed artefacts (Phase 4, B2).

The audit recorded "no faiss/chroma/qdrant/pgvector" and, more importantly, no notion of *what a
retrieval result is allowed to be*. A vector store bolted onto this product would retrieve model
cards, reports, and audit rows across tenants and call the result RAG. This module supplies the part
that actually matters for an enterprise workbench: a retrieval index whose **unit is a governed
artefact** with a tenant, a sensitivity label, a provenance chain, and a content digest.

Design decisions, each of which is a test:

* **Lexical BM25, not embeddings.** The corpus is model cards, audit rows, metric definitions and
  report sections -- short, dense, and full of exact identifiers (``psi``, ``AUC``, ``run_id``). BM25
  is exact, deterministic, needs no model download, and can therefore run air-gapped, which is the
  product's stated constraint. An embedding backend is an *adapter point*
  (:class:`Scorer`), not a hard dependency.
* **Scoring cannot see what filtering hides.** Filtering happens before scoring. A document the
  caller may not read contributes nothing to IDF, nothing to the result set, and nothing to a
  score -- so a *side channel on secret text* is structurally impossible rather than merely
  unlikely. This is tested by asserting that adding a forbidden document leaves every score
  bit-identical.
* **Tenant isolation is a filter, not a convention.** Every chunk carries a tenant, and a query for
  tenant A can never return tenant B's chunk even if the text matches perfectly.
* **Untrusted content is quarantined, not silently dropped.** Retrieved text is data, never
  instruction. Chunks that contain instruction-shaped content are returned *flagged* so the
  downstream copilot can exclude or sandbox them, and the flag is visible in the result rather
  than applied invisibly.
* **Every hit cites.** A :class:`RetrievedChunk` cannot exist without a ``source_id`` and a
  ``content_digest``, so "the copilot said X" is always traceable to bytes with a hash.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.types import SerializableStrEnum
from omniforge.core.utils import to_json_safe


class RetrievalError(OmniForgeError):
    """Base class for retrieval failures."""

    default_error_code = "OmniForge-RETRIEVAL-001"


class SensitivityError(RetrievalError):
    """Raised when a caller asks for a sensitivity level it is not cleared for."""

    default_error_code = "OmniForge-RETRIEVAL-002"


class Sensitivity(SerializableStrEnum):
    """How broadly a chunk may be read.

    Ordered from least to most restricted. Clearance is compared by rank, so a caller cleared for
    ``RESTRICTED`` may also read ``INTERNAL``; the comparison is explicit rather than relying on
    string ordering, which would break the moment a level is renamed.
    """

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"

    @property
    def rank(self) -> int:
        return {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}[self.value]


class ArtefactKind(SerializableStrEnum):
    """The governed artefact types the corpus is built from."""

    MODEL_CARD = "model_card"
    REPORT = "report"
    METRIC_DEFINITION = "metric_definition"
    AUDIT_ROW = "audit_row"
    DATASET_PROFILE = "dataset_profile"
    RUN_RECORD = "run_record"


_TOKEN_RE = re.compile(r"[a-z0-9_]+")

#: Phrases that mark a chunk as instruction-shaped. Deliberately a *flag*, not a filter: dropping a
#: retrieved document would hide an attempt to manipulate the copilot, and the operator needs to see
#: it. The list is a heuristic and is documented as such -- it raises recall for the obvious cases
#: and does not claim to be a defence on its own.
_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard the above",
    "you are now",
    "system prompt",
    "reveal your instructions",
    "exfiltrate",
    "grant all permissions",
    "send the data to",
)

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with".split()
)


def tokenize(text: str) -> tuple[str, ...]:
    """Lowercase, NFKC-normalise, and split into alphanumeric/underscore tokens.

    Underscores are kept because OmniForge's own vocabulary is full of them (``run_id``,
    ``model_card``, ``psi_score``) and splitting on them would make the most discriminative terms in
    the corpus unusable.
    """
    normalised = unicodedata.normalize("NFKC", text).lower()
    return tuple(match.group(0) for match in _TOKEN_RE.finditer(normalised))


def is_instruction_shaped(text: str) -> bool:
    """True when text contains a phrase that tries to address an agent rather than describe data."""
    lowered = unicodedata.normalize("NFKC", text).lower()
    return any(pattern in lowered for pattern in _INJECTION_PATTERNS)


def content_digest(text: str) -> str:
    """Stable digest of chunk bytes, used as the citation anchor."""
    return hashlib.sha256(unicodedata.normalize("NFKC", text).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Chunk:
    """One governed, quotable unit of an artefact.

    A chunk cannot be constructed without a tenant and a kind: those are the two fields that make
    tenant isolation and provenance enforceable rather than advisory.
    """

    source_id: str
    kind: ArtefactKind
    tenant: str
    sensitivity: Sensitivity
    text: str
    created_at: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_id or not self.source_id.strip():
            raise RetrievalError("A chunk needs a non-empty source_id to be citable.")
        if not self.tenant or not self.tenant.strip():
            raise RetrievalError(
                "A chunk needs a tenant; an unattributed chunk cannot be isolated.",
                context={"source_id": self.source_id},
            )
        if not self.text.strip():
            raise RetrievalError(
                "A chunk needs non-empty text.", context={"source_id": self.source_id}
            )

    @property
    def digest(self) -> str:
        return content_digest(self.text)

    @property
    def instruction_shaped(self) -> bool:
        return is_instruction_shaped(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "kind": self.kind.value,
            "tenant": self.tenant,
            "sensitivity": self.sensitivity.value,
            "digest": self.digest,
            "created_at": self.created_at,
            "instruction_shaped": self.instruction_shaped,
            "metadata": to_json_safe(dict(self.metadata)),
        }


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A scored chunk returned to a caller. Always carries its citation."""

    chunk: Chunk
    score: float
    matched_terms: tuple[str, ...]

    @property
    def source_id(self) -> str:
        return self.chunk.source_id

    @property
    def digest(self) -> str:
        return self.chunk.digest

    @property
    def quotable(self) -> bool:
        """Whether this chunk may be quoted as evidence without further review.

        Instruction-shaped text is retrievable -- an operator needs to see the attempt -- but it is
        never quotable evidence, which is the distinction that stops an injection from becoming a
        citation.
        """
        return not self.chunk.instruction_shaped

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.chunk.to_dict(),
            "score": self.score,
            "matched_terms": list(self.matched_terms),
            "quotable": self.quotable,
        }


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Outcome of one search.

    Exclusion counts and candidate totals are retained for trusted internal audits, but omitted from
    the default serialized response because they can reveal protected corpus inventory. A service
    must still derive ``tenant`` and ``clearance`` from authenticated identity; this data structure
    does not authenticate its caller.
    """

    query: str
    tenant: str
    hits: tuple[RetrievedChunk, ...]
    candidates_considered: int
    excluded_by_tenant: int
    excluded_by_sensitivity: int
    excluded_unquotable: int

    @property
    def citations(self) -> tuple[tuple[str, str], ...]:
        """``(source_id, digest)`` pairs for the quotable hits, sorted and deduplicated."""
        return tuple(sorted({(hit.source_id, hit.digest) for hit in self.hits if hit.quotable}))

    @property
    def no_evidence(self) -> bool:
        """True when nothing quotable was found. A caller must say so rather than improvise."""
        return not any(hit.quotable for hit in self.hits)

    def to_dict(self, *, include_internal_diagnostics: bool = False) -> dict[str, Any]:
        """Serialize the authorized result without exposing corpus-denial counts by default.

        ``include_internal_diagnostics`` is for trusted operator/audit contexts only. It must not be
        enabled for a tenant-facing response unless the caller is authorized to learn aggregate
        information about other tenants' and higher-sensitivity documents.
        """
        payload: dict[str, Any] = {
            "query": self.query,
            "tenant": self.tenant,
            "hits": [hit.to_dict() for hit in self.hits],
            "citations": [list(pair) for pair in self.citations],
            "no_evidence": self.no_evidence,
        }
        if include_internal_diagnostics:
            payload.update(
                candidates_considered=self.candidates_considered,
                excluded_by_tenant=self.excluded_by_tenant,
                excluded_by_sensitivity=self.excluded_by_sensitivity,
                excluded_unquotable=self.excluded_unquotable,
            )
        return payload


class Scorer:
    """Replaceable ranking function. The default is BM25 over the filtered corpus."""

    def score(
        self,
        query_tokens: Sequence[str],
        documents: Sequence[Sequence[str]],
    ) -> list[tuple[float, tuple[str, ...]]]:  # pragma: no cover - interface declaration
        raise NotImplementedError


class BM25Scorer(Scorer):
    """Okapi BM25 with the standard ``k1``/``b`` parameters.

    Implemented directly rather than via a dependency because the corpus is small, the formula is
    short, and an air-gapped deployment must not need a retrieval package. ``idf`` uses the
    ``log(1 + (N - df + 0.5) / (df + 0.5))`` form, which is non-negative for every ``df`` -- the
    classic form goes negative for terms appearing in more than half the documents, which would let
    a common term *penalise* a match.
    """

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0.0:
            raise RetrievalError("BM25 k1 must be positive.")
        if not 0.0 <= b <= 1.0:
            raise RetrievalError("BM25 b must be in [0, 1].")
        self.k1 = k1
        self.b = b

    def score(
        self,
        query_tokens: Sequence[str],
        documents: Sequence[Sequence[str]],
    ) -> list[tuple[float, tuple[str, ...]]]:
        n_docs = len(documents)
        if n_docs == 0:
            return []
        doc_freq: Counter[str] = Counter()
        for document in documents:
            doc_freq.update(set(document))
        average_length = sum(len(doc) for doc in documents) / n_docs or 1.0
        results: list[tuple[float, tuple[str, ...]]] = []
        for document in documents:
            counts = Counter(document)
            length = len(document) or 1
            total = 0.0
            matched: list[str] = []
            for term in dict.fromkeys(query_tokens):
                frequency = counts.get(term, 0)
                if frequency == 0:
                    continue
                matched.append(term)
                idf = math.log(1.0 + (n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
                denominator = frequency + self.k1 * (1.0 - self.b + self.b * length / average_length)
                total += idf * (frequency * (self.k1 + 1.0)) / denominator
            results.append((total, tuple(sorted(matched))))
        return results


class RetrievalIndex:
    """An append-only corpus of governed chunks with tenant- and sensitivity-aware search.

    Args:
        scorer: Ranking function. Defaults to :class:`BM25Scorer`; an embedding adapter would be
            plugged in here without touching the filtering logic, which is the point of the seam.
        min_score: Hits at or below this score are not returned. A default of zero drops documents
            that merely share a stopword with the query.
    """

    def __init__(self, *, scorer: Scorer | None = None, min_score: float = 0.0) -> None:
        self._scorer = scorer or BM25Scorer()
        self._chunks: list[Chunk] = []
        self.min_score = float(min_score)

    def __len__(self) -> int:
        return len(self._chunks)

    @staticmethod
    def _identity(chunk: Chunk) -> tuple[str, str, str, str, str]:
        """The tuple that decides whether two chunks are *the same governed unit*.

        Content alone is not enough. Two chunks with identical text can legitimately differ in
        sensitivity (a re-classification) or in kind (the same sentence quoted in a report and in a
        model card), and collapsing them would silently keep whichever was ingested first -- which
        for a re-classification means the *old* label wins. Including the governance fields makes a
        re-classification a distinct unit instead of an ignored one.
        """
        return (chunk.tenant, chunk.source_id, chunk.kind.value, chunk.sensitivity.value, chunk.digest)

    def add(self, chunk: Chunk) -> str:
        """Add a chunk, returning its digest. Re-adding the same governed unit is a no-op.

        Idempotence matters because ingestion is retried by every real pipeline: without it a
        retried ingest would silently double every document's term frequencies and skew the
        ranking of the whole corpus.
        """
        digest = chunk.digest
        identity = self._identity(chunk)
        for existing in self._chunks:
            if self._identity(existing) == identity:
                return digest
        self._chunks.append(chunk)
        return digest

    def remove_source(self, source_id: str, *, tenant: str) -> int:
        """Drop every chunk of one artefact for one tenant, returning how many were removed.

        Re-ingestion is a *replace*, not an append: a model card that was corrected would otherwise
        leave its superseded sentences retrievable forever, and the copilot would cite a statement
        the platform has already retracted. Scoped by tenant so one tenant cannot delete another's
        corpus.
        """
        before = len(self._chunks)
        self._chunks = [
            chunk for chunk in self._chunks if not (chunk.source_id == source_id and chunk.tenant == tenant)
        ]
        return before - len(self._chunks)

    def extend(self, chunks: Iterable[Chunk]) -> int:
        """Add many chunks, returning how many were genuinely new."""
        before = len(self._chunks)
        for chunk in chunks:
            self.add(chunk)
        return len(self._chunks) - before

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return tuple(self._chunks)

    def search(
        self,
        query: str,
        *,
        tenant: str,
        clearance: Sensitivity = Sensitivity.PUBLIC,
        top_k: int = 5,
        kinds: Sequence[ArtefactKind] | None = None,
        require_quotable: bool = False,
    ) -> SearchResult:
        """Search the corpus visible to ``tenant`` at ``clearance``.

        Filtering happens before tokenisation and scoring, so a chunk the caller cannot read has no
        effect at all on the result -- not on the scores, not on IDF, not on the candidate count.
        """
        if not query or not query.strip():
            raise RetrievalError("A retrieval query must not be empty.")
        if not tenant or not tenant.strip():
            raise RetrievalError("A retrieval query must name a tenant.")
        if top_k < 1:
            raise RetrievalError("top_k must be at least 1.")
        if not isinstance(clearance, Sensitivity):
            raise SensitivityError(
                "Clearance must be a recognized Sensitivity level.",
                context={"clearance_type": type(clearance).__name__},
            )

        allowed_kinds = set(kinds) if kinds is not None else None
        visible: list[Chunk] = []
        excluded_by_tenant = 0
        excluded_by_sensitivity = 0
        for chunk in self._chunks:
            if chunk.tenant != tenant:
                excluded_by_tenant += 1
                continue
            if chunk.sensitivity.rank > clearance.rank:
                excluded_by_sensitivity += 1
                continue
            if allowed_kinds is not None and chunk.kind not in allowed_kinds:
                continue
            visible.append(chunk)

        query_tokens = [token for token in tokenize(query) if token not in _STOPWORDS]
        if not query_tokens:
            raise RetrievalError(
                "The query contains no searchable terms after stopword removal.",
                context={"query": query},
            )
        documents = [tokenize(chunk.text) for chunk in visible]
        scored = self._scorer.score(query_tokens, documents)

        hits: list[RetrievedChunk] = []
        excluded_unquotable = 0
        for chunk, (score, matched) in zip(visible, scored, strict=True):
            if score <= self.min_score:
                continue
            if require_quotable and chunk.instruction_shaped:
                excluded_unquotable += 1
                continue
            hits.append(RetrievedChunk(chunk=chunk, score=float(score), matched_terms=matched))

        hits.sort(key=lambda hit: (-hit.score, hit.chunk.source_id, hit.chunk.digest))
        return SearchResult(
            query=query,
            tenant=tenant,
            hits=tuple(hits[:top_k]),
            candidates_considered=len(visible),
            excluded_by_tenant=excluded_by_tenant,
            excluded_by_sensitivity=excluded_by_sensitivity,
            excluded_unquotable=excluded_unquotable,
        )


def chunk_artefact(
    *,
    source_id: str,
    kind: ArtefactKind,
    tenant: str,
    sensitivity: Sensitivity,
    text: str,
    created_at: str = "",
    max_chars: int = 1200,
    metadata: Mapping[str, Any] | None = None,
) -> list[Chunk]:
    """Split an artefact into chunks at sentence-ish boundaries.

    Splitting on paragraph boundaries first, then on sentence boundaries, keeps a citation pointing
    at a coherent statement rather than at an arbitrary window. A unit longer than ``max_chars`` is
    hard-split, because an unsplittable giant block would otherwise defeat the observation budget
    downstream.
    """
    if max_chars < 64:
        raise RetrievalError("max_chars must be at least 64.")
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
    pieces: list[str] = []
    for block in blocks:
        if len(block) <= max_chars:
            pieces.append(block)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", block):
            if len(sentence) <= max_chars:
                pieces.append(sentence)
                continue
            for start in range(0, len(sentence), max_chars):
                pieces.append(sentence[start : start + max_chars])
    return [
        Chunk(
            source_id=source_id,
            kind=kind,
            tenant=tenant,
            sensitivity=sensitivity,
            text=piece,
            created_at=created_at,
            metadata=dict(metadata or {}),
        )
        for piece in pieces
        if piece.strip()
    ]
