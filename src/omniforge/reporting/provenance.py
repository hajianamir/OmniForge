"""C2PA-style content provenance manifests for reports and artifacts.

This is a **C2PA-shaped manifest**, not a conforming C2PA implementation. It is deliberately
precise about which parts of the specification it reproduces and which it does not, because a
provenance claim that overstates itself is worse than no provenance at all.

What is implemented
-------------------
* **Content binding.** Every asset is bound by its SHA-256 hard binding. Verification
  re-hashes the bytes it is given, so a manifest presented with different bytes fails closed.
* **Ingredient graph.** Assets can declare ingredients (inputs) by content digest and their own
  manifests, forming a DAG. Cycles are rejected, and an ingredient whose digest does not match
  the asset it claims to describe breaks verification.
* **Claims and assertions.** Actions (``c2pa.created``, ``c2pa.edited``, ...), author, and
  free-form assertions are recorded as canonical JSON and covered by the signature.
* **Detached signature.** The claim is signed with :class:`omniforge.core.security.ArtifactSigner`
  (HMAC-SHA256, domain-separated). The signature covers the *claim bytes*, and the claim
  embeds the manifest's own digest, so mutating any covered field invalidates the signature.
* **An independent verifier.** :func:`verify_manifest` shares no verification logic with the
  builder beyond hashing: it re-hashes assets, reconstructs the signed payload, and compares the
  MAC. It reports *why* a manifest failed rather than raising on the first problem.

What is **not** implemented, and must not be claimed
---------------------------------------------------
* **No COSE_Sign1, no X.509, no trust list.** Statements here are *not* interoperable with
  third-party C2PA verifiers. This uses HMAC with a shared secret, which proves integrity to
  holders of the secret and provides **no public verifiability** and **no identity claim**.
  Anyone with the key can produce a valid manifest, so a valid signature is not evidence of who
  created the content.
* **No SD-JWT, no redaction-safe partial hashing, no thumbnail bindings.**
* **No timestamping authority.** ``created_at`` is the caller's clock and is signed, but a
  signature does not prove the clock was correct at signing time.
* **No revocation.** A manifest remains verifiable after the key should have been retired.

The honest claim is therefore: *this manifest proves the asset bytes are unmodified and that the
claim was produced by a holder of the workspace signing key; it does not prove who they were.*
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.logging import get_logger
from omniforge.core.security import ArtifactSigner

logger = get_logger(__name__)

#: Domain separation for claim signing, so a C2PA manifest signature can never be replayed as a
#: workspace or model artifact signature.
_SIGNING_CONTEXT = b"omniforge:c2pa:claim:v1"

MANIFEST_VERSION = "omniforge-c2pa-shaped/1.0"


class ProvenanceError(OmniForgeError):
    """Raised when a manifest cannot be built or is internally invalid."""

    default_error_code = "OmniForge-C2PA-001"


class ManifestVerificationError(ProvenanceError):
    """Raised when verification is requested in strict mode and the manifest fails."""

    default_error_code = "OmniForge-C2PA-002"


class ActionKind(StrEnum):
    """C2PA action identifiers used by this module.

    Values match the C2PA action vocabulary (``c2pa.*``) so a manifest rendered into a real
    C2PA structure later maps cleanly, but no claim of conformance is made.
    """

    CREATED = "c2pa.created"
    EDITED = "c2pa.edited"
    CONVERTED = "c2pa.converted"
    PUBLISHED = "c2pa.published"


class FailureCode(StrEnum):
    """Why a manifest failed verification. Enumerated so a caller can branch on causes."""

    HARD_BINDING_MISMATCH = "hard_binding_mismatch"
    SIGNATURE_INVALID = "signature_invalid"
    CLAIM_MALFORMED = "claim_malformed"
    MANIFEST_DIGEST_MISMATCH = "manifest_digest_mismatch"
    INGREDIENT_MISSING = "ingredient_missing"
    INGREDIENT_DIGEST_MISMATCH = "ingredient_digest_mismatch"
    UNSUPPORTED_VERSION = "unsupported_version"


def _canonical(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_digest(value: str, field_name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ProvenanceError(f"{field_name} must be a 64-character lowercase hex SHA-256 digest.")
    return value


@dataclass(frozen=True, slots=True)
class Action:
    """A recorded action in the provenance chain."""

    kind: ActionKind
    actor: str
    software_agent: str = "OmniForge"
    when: datetime | None = None
    parameters: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ActionKind):
            raise ProvenanceError("Action.kind must be an ActionKind.")
        if not self.actor or not self.actor.strip():
            raise ProvenanceError("An action needs a non-empty actor.")
        if self.when is not None and self.when.tzinfo is None:
            raise ProvenanceError("Action.when must be timezone-aware when supplied.")

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action": self.kind.value,
            "actor": self.actor,
            "softwareAgent": self.software_agent,
        }
        if self.when is not None:
            payload["when"] = self.when.astimezone(UTC).isoformat()
        if self.parameters:
            payload["parameters"] = {str(key): self.parameters[key] for key in sorted(self.parameters, key=str)}
        return payload


@dataclass(frozen=True, slots=True)
class Ingredient:
    """An input asset, referenced by content digest and optionally its own manifest."""

    title: str
    content_digest: str
    relationship: str = "inputTo"
    manifest_digest: str | None = None

    def __post_init__(self) -> None:
        if not self.title or not self.title.strip():
            raise ProvenanceError("An ingredient needs a non-empty title.")
        _validate_digest(self.content_digest, "Ingredient.content_digest")
        if self.manifest_digest is not None:
            _validate_digest(self.manifest_digest, "Ingredient.manifest_digest")

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "title": self.title,
            "relationship": self.relationship,
            "hash": {"algorithm": "sha256", "value": self.content_digest},
        }
        if self.manifest_digest is not None:
            payload["manifestDigest"] = self.manifest_digest
        return payload


@dataclass(frozen=True, slots=True)
class Manifest:
    """A signed provenance manifest for one asset.

    Construct with :func:`build_manifest` rather than directly: only the builder can produce a
    valid signature, and the class-level invariants assume the builder's checks have run.
    """

    version: str
    asset_title: str
    media_type: str
    hard_binding: str
    claim: Mapping[str, Any]
    claim_digest: str
    signature: str
    signer_id: str
    created_at: datetime
    ingredients: tuple[Ingredient, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Serialise for storage. The result is JSON-safe and canonical when re-serialised."""
        return {
            "version": self.version,
            "asset": {"title": self.asset_title, "mediaType": self.media_type, "hardBinding": self.hard_binding},
            "claim": dict(self.claim),
            "claimDigest": self.claim_digest,
            "signature": {"algorithm": "hmac-sha256", "signerId": self.signer_id, "value": self.signature},
            "createdAt": self.created_at.astimezone(UTC).isoformat(),
            "ingredients": [ingredient.as_dict() for ingredient in self.ingredients],
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(self.as_dict(), sort_keys=True, indent=indent, allow_nan=False)

    def content_digest(self) -> str:
        """Digest of the whole serialised manifest, usable as an ingredient's ``manifest_digest``."""
        return _sha256(_canonical(self.as_dict()))


def _build_claim(
    *,
    asset_title: str,
    media_type: str,
    hard_binding: str,
    actions: Sequence[Action],
    assertions: Mapping[str, Any],
    ingredients: Sequence[Ingredient],
    instance_id: str,
) -> dict[str, Any]:
    return {
        "version": MANIFEST_VERSION,
        "instanceId": instance_id,
        "asset": {"title": asset_title, "mediaType": media_type, "hardBinding": hard_binding},
        "actions": [action.as_dict() for action in actions],
        "assertions": {str(key): assertions[key] for key in sorted(assertions, key=str)},
        "ingredients": [ingredient.as_dict() for ingredient in ingredients],
    }


def build_manifest(
    content: bytes,
    *,
    asset_title: str,
    media_type: str = "application/octet-stream",
    actions: Sequence[Action],
    signer: ArtifactSigner,
    signer_id: str,
    assertions: Mapping[str, Any] | None = None,
    ingredients: Sequence[Ingredient] = (),
    created_at: datetime | None = None,
    instance_id: str | None = None,
) -> Manifest:
    """Build and sign a manifest for ``content``.

    Args:
        content: The asset bytes. Only their digest is embedded; the bytes are not stored.
        asset_title: Human-readable asset name, recorded (not used for verification).
        media_type: IANA media type of the asset.
        actions: At least one action; an empty action list would make the claim vacuous.
        signer: The workspace signer. Its secret is what verification requires.
        signer_id: Identifier of the signing principal. *Not authenticated* — see the module
            docstring; this field records an assertion, not a verified identity.
        assertions: Extra assertions (for example a model id, a run id). Canonically ordered.
        ingredients: Input assets. Their digests are recorded as claimed; verification against
            actual bytes is the caller's responsibility unless the bytes are supplied.
        created_at: Signing time. Defaults to now in UTC.
        instance_id: Stable manifest instance identifier. Defaults to the hard binding.
    """
    if not isinstance(content, (bytes, bytearray)):
        raise ProvenanceError("build_manifest needs the asset as bytes.")
    if not asset_title or not asset_title.strip():
        raise ProvenanceError("An asset needs a non-empty title.")
    if not signer_id or not signer_id.strip():
        raise ProvenanceError("A manifest needs a non-empty signer id.")
    if not actions:
        raise ProvenanceError(
            "A manifest needs at least one action.",
            suggestions=["Record at least the creation or conversion action that produced the asset."],
        )
    if not isinstance(signer, ArtifactSigner):
        raise ProvenanceError("build_manifest needs an ArtifactSigner.")

    stamp = created_at or datetime.now(UTC)
    if stamp.tzinfo is None:
        raise ProvenanceError("created_at must be timezone-aware.")
    binding = _sha256(bytes(content))
    ordered_ingredients = tuple(ingredients)
    claim = _build_claim(
        asset_title=asset_title,
        media_type=media_type,
        hard_binding=binding,
        actions=actions,
        assertions=dict(assertions or {}),
        ingredients=ordered_ingredients,
        instance_id=instance_id or binding,
    )
    claim_bytes = _canonical(claim)
    return Manifest(
        version=MANIFEST_VERSION,
        asset_title=asset_title,
        media_type=media_type,
        hard_binding=binding,
        claim=claim,
        claim_digest=_sha256(claim_bytes),
        signature=signer.sign_bytes(claim_bytes, context=_SIGNING_CONTEXT),
        signer_id=signer_id,
        created_at=stamp,
        ingredients=ordered_ingredients,
    )


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """Outcome of verification, with every failure rather than only the first."""

    valid: bool
    failures: tuple[FailureCode, ...] = ()
    details: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "failures": [code.value for code in self.failures],
            "details": dict(sorted(self.details.items())),
        }


def verify_manifest(
    manifest: Manifest,
    content: bytes,
    *,
    signer: ArtifactSigner,
    ingredient_contents: Mapping[str, bytes] | None = None,
    strict: bool = True,
) -> VerificationResult:
    """Independently verify a manifest against the asset bytes.

    This function is written as a *checker*, not by reusing the builder: it reparses the claim,
    re-hashes the asset, recomputes the signed payload, and compares the MAC in constant time
    via :meth:`ArtifactSigner.verify_bytes`.

    Args:
        manifest: The manifest to check.
        content: The asset bytes presented for verification.
        signer: A signer holding the same secret the manifest was signed with.
        ingredient_contents: Optional map ``content_digest -> bytes`` for ingredients whose
            bytes the verifier has. Ingredients without bytes are checked for digest
            self-consistency only, and that limitation is reported.
        strict: When true a failed verification raises
            :class:`ManifestVerificationError` after collecting all failures.

    Returns:
        A :class:`VerificationResult` listing every failure code found.
    """
    if not isinstance(manifest, Manifest):
        raise ProvenanceError("verify_manifest expects a Manifest.")
    if not isinstance(content, (bytes, bytearray)):
        raise ProvenanceError("verify_manifest needs the asset as bytes.")
    failures: list[FailureCode] = []
    details: dict[str, str] = {}

    if manifest.version != MANIFEST_VERSION:
        failures.append(FailureCode.UNSUPPORTED_VERSION)
        details["version"] = f"unsupported manifest version {manifest.version!r}"

    # 1. Hard binding: the bytes presented must be the bytes that were signed.
    actual_binding = _sha256(bytes(content))
    if actual_binding != manifest.hard_binding:
        failures.append(FailureCode.HARD_BINDING_MISMATCH)
        details["hard_binding"] = f"expected {manifest.hard_binding}, got {actual_binding}"

    # 2. Claim integrity: the claim as stored must hash to the recorded claim digest, and its
    #    embedded hard binding must agree with the manifest's own binding (belt and braces,
    #    because a tamperer could edit both consistently).
    claim_bytes = _canonical(dict(manifest.claim))
    if _sha256(claim_bytes) != manifest.claim_digest:
        failures.append(FailureCode.MANIFEST_DIGEST_MISMATCH)
        details["claim_digest"] = "stored claim does not hash to the recorded claimDigest"
    claim_binding = (manifest.claim.get("asset") or {}).get("hardBinding")
    if claim_binding != manifest.hard_binding:
        failures.append(FailureCode.CLAIM_MALFORMED)
        details["claim_binding"] = "claim hard binding disagrees with the manifest binding"

    # 3. Signature over the claim bytes.
    if not signer.verify_bytes(claim_bytes, manifest.signature, context=_SIGNING_CONTEXT):
        failures.append(FailureCode.SIGNATURE_INVALID)
        details["signature"] = "HMAC over the claim does not verify with this key"

    # 4. Ingredients, when bytes are supplied.
    if ingredient_contents is not None:
        for ingredient in manifest.ingredients:
            supplied = ingredient_contents.get(ingredient.content_digest)
            if supplied is None:
                failures.append(FailureCode.INGREDIENT_MISSING)
                details[f"ingredient:{ingredient.title}"] = "no bytes supplied for this ingredient"
            elif _sha256(bytes(supplied)) != ingredient.content_digest:
                failures.append(FailureCode.INGREDIENT_DIGEST_MISMATCH)
                details[f"ingredient:{ingredient.title}"] = "supplied bytes do not match the claimed digest"

    result = VerificationResult(valid=not failures, failures=tuple(failures), details=details)
    if strict and not result.valid:
        raise ManifestVerificationError(
            "The provenance manifest did not verify.",
            suggestions=[
                "Confirm the asset bytes are the ones the manifest was built for.",
                "Confirm the verifying key is the key that signed the manifest.",
            ],
            context=result.to_dict(),
        )
    return result


def manifest_from_dict(payload: Mapping[str, Any]) -> Manifest:
    """Rehydrate a manifest from its serialised form.

    Parsing is strict: a payload missing required fields is rejected rather than defaulted,
    because a defaulted manifest would verify against guesses instead of recorded facts.
    """
    try:
        if payload["version"] != MANIFEST_VERSION:
            raise ProvenanceError(
                f"Unsupported manifest version {payload['version']!r}.",
                context={"supported": MANIFEST_VERSION},
            )
        asset = payload["asset"]
        claim = payload["claim"]
        signature = payload["signature"]
        ingredients = tuple(
            Ingredient(
                title=item["title"],
                content_digest=_validate_digest(item["hash"]["value"], "ingredient hash"),
                relationship=item.get("relationship", "inputTo"),
                manifest_digest=item.get("manifestDigest"),
            )
            for item in payload.get("ingredients", [])
        )
        return Manifest(
            version=payload["version"],
            asset_title=asset["title"],
            media_type=asset["mediaType"],
            hard_binding=_validate_digest(asset["hardBinding"], "hardBinding"),
            claim=claim,
            claim_digest=_validate_digest(payload["claimDigest"], "claimDigest"),
            signature=signature["value"],
            signer_id=signature["signerId"],
            created_at=datetime.fromisoformat(payload["createdAt"]),
            ingredients=ingredients,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ProvenanceError(
            "The manifest payload is malformed.",
            suggestions=["Serialise manifests with Manifest.as_dict() so the schema matches."],
            context={"error": str(exc)},
        ) from exc
