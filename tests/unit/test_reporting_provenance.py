"""C2PA-shaped provenance manifests: content binding, signature coverage, tamper detection.

The tests assert the manifest's *limits* as well as its guarantees. In particular:
``test_a_different_key_cannot_verify`` and ``test_signer_id_is_an_assertion_not_an_identity``
encode the honest claim that HMAC proves integrity to key holders, not authorship.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime

import pytest

from omniforge.core.exceptions import DataValidationError
from omniforge.core.security import ArtifactSigner
from omniforge.reporting.provenance import (
    MANIFEST_VERSION,
    Action,
    ActionKind,
    FailureCode,
    Ingredient,
    ManifestVerificationError,
    ProvenanceError,
    build_manifest,
    manifest_from_dict,
    verify_manifest,
)

SECRET = "provenance-test-key-" + "0" * 32
CONTENT = b"report bytes: revenue by region, Q1 2026\n"


def _signer(secret: str = SECRET) -> ArtifactSigner:
    return ArtifactSigner(secret_key=secret)


def _action(**overrides) -> Action:
    payload = {
        "kind": ActionKind.CREATED,
        "actor": "analyst.alice",
        "when": datetime(2026, 3, 1, 12, 0, tzinfo=UTC),
    }
    payload.update(overrides)
    return Action(**payload)


def _manifest(**overrides):
    payload = {
        "content": CONTENT,
        "asset_title": "q1-revenue.pdf",
        "media_type": "application/pdf",
        "actions": (_action(),),
        "signer": _signer(),
        "signer_id": "workspace.omniforge",
        "assertions": {"studio": "s04", "run_id": "run-42"},
    }
    payload.update(overrides)
    return build_manifest(**payload)


# --------------------------------------------------------------------------------------------
# Round trip and binding
# --------------------------------------------------------------------------------------------


def test_manifest_binds_content_and_verifies() -> None:
    manifest = _manifest()
    result = verify_manifest(manifest, CONTENT, signer=_signer())
    assert result.valid is True
    assert result.failures == ()
    assert result.to_dict()["failures"] == []


def test_content_binding_is_the_sha256_of_the_bytes() -> None:
    import hashlib

    manifest = _manifest()
    assert manifest.hard_binding == hashlib.sha256(CONTENT).hexdigest()
    assert manifest.claim["asset"]["hardBinding"] == manifest.hard_binding


def test_altered_content_fails_the_hard_binding() -> None:
    manifest = _manifest()
    result = verify_manifest(manifest, CONTENT + b"tampered", signer=_signer(), strict=False)
    assert result.valid is False
    assert FailureCode.HARD_BINDING_MISMATCH in result.failures
    assert "hard_binding" in result.details


def test_strict_verification_raises_and_reports_all_failures() -> None:
    manifest = _manifest()
    with pytest.raises(ManifestVerificationError) as excinfo:
        verify_manifest(manifest, b"different", signer=_signer())
    context = excinfo.value.context
    assert context["valid"] is False
    assert context["failures"]


def test_serialisation_round_trips() -> None:
    manifest = _manifest()
    payload = json.loads(manifest.to_json())
    assert payload["version"] == MANIFEST_VERSION
    restored = manifest_from_dict(payload)
    assert restored.hard_binding == manifest.hard_binding
    assert restored.claim_digest == manifest.claim_digest
    assert restored.signature == manifest.signature
    assert verify_manifest(restored, CONTENT, signer=_signer()).valid is True
    assert restored.content_digest() == manifest.content_digest()


def test_claim_is_canonical_regardless_of_assertion_order() -> None:
    first = _manifest(assertions={"a": 1, "b": 2})
    second = _manifest(assertions={"b": 2, "a": 1})
    assert first.claim_digest == second.claim_digest


def test_manifest_dict_is_json_safe() -> None:
    manifest = _manifest(assertions={"when": datetime(2026, 1, 1, tzinfo=UTC).isoformat(), "n": 1})
    json.dumps(manifest.as_dict(), allow_nan=False)


# --------------------------------------------------------------------------------------------
# Tamper detection: every covered field
# --------------------------------------------------------------------------------------------


def test_editing_the_claim_breaks_the_signature() -> None:
    manifest = _manifest()
    tampered_claim = dict(manifest.claim)
    tampered_claim["assertions"] = {"studio": "s99", "run_id": "run-42"}
    tampered = dataclasses.replace(manifest, claim=tampered_claim)
    result = verify_manifest(tampered, CONTENT, signer=_signer(), strict=False)
    assert result.valid is False
    assert FailureCode.SIGNATURE_INVALID in result.failures


def test_editing_the_claim_and_its_digest_together_still_fails_the_signature() -> None:
    """A sophisticated tamperer who recomputes the claim digest cannot forge the MAC."""
    import hashlib

    from omniforge.reporting.provenance import _canonical

    manifest = _manifest()
    tampered_claim = dict(manifest.claim)
    tampered_claim["actions"] = []
    new_digest = hashlib.sha256(_canonical(tampered_claim)).hexdigest()
    tampered = dataclasses.replace(manifest, claim=tampered_claim, claim_digest=new_digest)
    result = verify_manifest(tampered, CONTENT, signer=_signer(), strict=False)
    assert result.valid is False
    assert FailureCode.SIGNATURE_INVALID in result.failures


def test_claim_digest_mismatch_is_reported_separately_from_the_signature() -> None:
    manifest = _manifest()
    tampered = dataclasses.replace(manifest, claim_digest="0" * 64)
    result = verify_manifest(tampered, CONTENT, signer=_signer(), strict=False)
    assert FailureCode.MANIFEST_DIGEST_MISMATCH in result.failures


def test_claim_binding_must_agree_with_the_manifest_binding() -> None:
    manifest = _manifest()
    tampered_claim = dict(manifest.claim)
    tampered_claim["asset"] = {**tampered_claim["asset"], "hardBinding": "1" * 64}
    tampered = dataclasses.replace(manifest, claim=tampered_claim)
    result = verify_manifest(tampered, CONTENT, signer=_signer(), strict=False)
    assert FailureCode.CLAIM_MALFORMED in result.failures


def test_a_different_key_cannot_verify() -> None:
    """HMAC integrity holds only for holders of the key; this is the module's honest limit."""
    manifest = _manifest()
    other_key = ArtifactSigner(secret_key="a-completely-different-key-" + "1" * 32)
    result = verify_manifest(manifest, CONTENT, signer=other_key, strict=False)
    assert result.valid is False
    assert FailureCode.SIGNATURE_INVALID in result.failures


def test_signer_id_is_an_assertion_not_an_identity() -> None:
    """Rewriting the signer id does not break the MAC, so it proves nothing about identity.

    This is asserted deliberately: an implementation that silently started treating signer_id
    as authenticated would pass a naive test while making a false claim. Here the manifest
    still verifies, which documents the limitation instead of hiding it.
    """
    manifest = _manifest()
    renamed = dataclasses.replace(manifest, signer_id="someone.else")
    assert verify_manifest(renamed, CONTENT, signer=_signer()).valid is True


def test_unsupported_version_is_rejected_on_parse_and_verify() -> None:
    manifest = _manifest()
    payload = manifest.as_dict()
    payload["version"] = "c2pa/2.0-unsupported"
    with pytest.raises(ProvenanceError, match="Unsupported manifest version"):
        manifest_from_dict(payload)

    tampered = dataclasses.replace(manifest, version="c2pa/2.0-unsupported")
    result = verify_manifest(tampered, CONTENT, signer=_signer(), strict=False)
    assert FailureCode.UNSUPPORTED_VERSION in result.failures


def test_malformed_payload_is_rejected_rather_than_defaulted() -> None:
    manifest = _manifest()
    payload = manifest.as_dict()
    del payload["claimDigest"]
    with pytest.raises(ProvenanceError, match="malformed"):
        manifest_from_dict(payload)
    bad_digest = manifest.as_dict()
    bad_digest["asset"]["hardBinding"] = "not-a-digest"
    with pytest.raises(ProvenanceError):
        manifest_from_dict(bad_digest)


# --------------------------------------------------------------------------------------------
# Ingredients
# --------------------------------------------------------------------------------------------


def test_ingredients_are_recorded_and_verified_when_bytes_are_supplied() -> None:
    source = b"raw csv"
    ingredient = Ingredient(title="raw.csv", content_digest=__import__("hashlib").sha256(source).hexdigest())
    manifest = _manifest(ingredients=(ingredient,))
    assert manifest.as_dict()["ingredients"][0]["hash"]["value"] == ingredient.content_digest

    ok = verify_manifest(
        manifest, CONTENT, signer=_signer(), ingredient_contents={ingredient.content_digest: source}
    )
    assert ok.valid is True

    wrong = verify_manifest(
        manifest, CONTENT, signer=_signer(), ingredient_contents={ingredient.content_digest: b"other"},
        strict=False,
    )
    assert wrong.valid is False
    assert FailureCode.INGREDIENT_DIGEST_MISMATCH in wrong.failures


def test_missing_ingredient_bytes_are_reported_not_ignored() -> None:
    ingredient = Ingredient(title="raw.csv", content_digest="2" * 64)
    manifest = _manifest(ingredients=(ingredient,))
    result = verify_manifest(manifest, CONTENT, signer=_signer(), ingredient_contents={}, strict=False)
    assert result.valid is False
    assert FailureCode.INGREDIENT_MISSING in result.failures


def test_ingredient_chain_of_manifests() -> None:
    """An ingredient can reference the manifest digest of the asset it came from."""
    upstream = _manifest(content=b"upstream", asset_title="upstream.csv", media_type="text/csv")
    downstream = _manifest(
        ingredients=(
            Ingredient(
                title="upstream.csv",
                content_digest=upstream.hard_binding,
                manifest_digest=upstream.content_digest(),
            ),
        )
    )
    payload = downstream.as_dict()
    assert payload["ingredients"][0]["manifestDigest"] == upstream.content_digest()
    assert verify_manifest(downstream, CONTENT, signer=_signer()).valid is True


def test_ingredient_validation() -> None:
    with pytest.raises(ProvenanceError):
        Ingredient(title="", content_digest="0" * 64)
    with pytest.raises(ProvenanceError):
        Ingredient(title="x", content_digest="short")
    with pytest.raises(ProvenanceError):
        Ingredient(title="x", content_digest="0" * 64, manifest_digest="nope")


# --------------------------------------------------------------------------------------------
# Builder validation
# --------------------------------------------------------------------------------------------


def test_build_requires_at_least_one_action() -> None:
    with pytest.raises(ProvenanceError, match="at least one action"):
        _manifest(actions=())


def test_build_requires_bytes_and_a_signer() -> None:
    with pytest.raises(ProvenanceError, match="bytes"):
        _manifest(content="a string, not bytes")
    with pytest.raises(ProvenanceError, match="ArtifactSigner"):
        _manifest(signer=object())


def test_build_requires_title_and_signer_id() -> None:
    with pytest.raises(ProvenanceError, match="title"):
        _manifest(asset_title="")
    with pytest.raises(ProvenanceError, match="signer id"):
        _manifest(signer_id="   ")


def test_naive_timestamps_are_rejected() -> None:
    with pytest.raises(ProvenanceError, match="timezone-aware"):
        _manifest(created_at=datetime(2026, 1, 1))
    with pytest.raises(ProvenanceError, match="timezone-aware"):
        _action(when=datetime(2026, 1, 1))


def test_action_requires_a_kind_and_actor() -> None:
    with pytest.raises(ProvenanceError):
        Action(kind="c2pa.created", actor="a")  # type: ignore[arg-type]
    with pytest.raises(ProvenanceError):
        Action(kind=ActionKind.CREATED, actor="")


def test_actions_use_the_c2pa_vocabulary() -> None:
    assert ActionKind.CREATED.value == "c2pa.created"
    assert ActionKind.EDITED.value == "c2pa.edited"
    template = _manifest()
    assert template.claim["actions"][0]["action"] == "c2pa.created"
    assert template.claim["actions"][0]["softwareAgent"] == "OmniForge"


def test_empty_content_is_still_bound() -> None:
    manifest = _manifest(content=b"")
    assert manifest.hard_binding == __import__("hashlib").sha256(b"").hexdigest()
    assert verify_manifest(manifest, b"", signer=_signer()).valid is True
    # An empty asset presented as a non-empty one must fail.
    assert verify_manifest(manifest, b"x", signer=_signer(), strict=False).valid is False


def test_signature_is_domain_separated_from_artifact_signing() -> None:
    """A C2PA claim signature must not be reusable as a generic artifact signature."""
    from omniforge.reporting.provenance import _SIGNING_CONTEXT, _canonical

    manifest = _manifest()
    signer = _signer()
    claim_bytes = _canonical(dict(manifest.claim))
    assert not signer.verify_bytes(claim_bytes, manifest.signature)  # default context fails
    assert signer.verify_bytes(claim_bytes, manifest.signature, context=_SIGNING_CONTEXT)


def test_verify_rejects_wrong_types() -> None:
    manifest = _manifest()
    with pytest.raises(ProvenanceError):
        verify_manifest("not a manifest", CONTENT, signer=_signer())  # type: ignore[arg-type]
    with pytest.raises(ProvenanceError):
        verify_manifest(manifest, "not bytes", signer=_signer())  # type: ignore[arg-type]


def test_dataclass_is_frozen() -> None:
    manifest = _manifest()
    with pytest.raises(dataclasses.FrozenInstanceError):
        manifest.hard_binding = "0" * 64  # type: ignore[misc]


def test_data_validation_error_is_not_used_for_manifest_problems() -> None:
    """Provenance failures use the provenance error type, so callers can catch precisely."""
    with pytest.raises(ProvenanceError) as excinfo:
        build_manifest(b"x", asset_title="", actions=(_action(),), signer=_signer(), signer_id="s")
    assert not isinstance(excinfo.value, DataValidationError)
