"""Compatibility and allocation bounds for existing artifact authentication."""
from __future__ import annotations

import hashlib
import hmac
import tracemalloc

import pytest

from omniforge.core.security import ArtifactSigner

_TEST_KEY = b"artifact-memory-regression-fixture-key-2026"


@pytest.mark.parametrize("payload", [b"", b"ordinary artifact", bytes(range(256))])
@pytest.mark.parametrize("context", [b"omniforge-artifact", b"workspace\x00v1", b""])
def test_incremental_signature_matches_existing_format(payload: bytes, context: bytes) -> None:
    key = hashlib.sha256(b"omniforge:artifact-hmac-sha256:v1:" + _TEST_KEY).digest()
    expected = hmac.new(key, context + b"\x00" + payload, hashlib.sha256).hexdigest()
    signer = ArtifactSigner(_TEST_KEY)
    assert signer.sign_bytes(payload, context=context) == expected
    assert signer.verify_bytes(payload, expected, context=context)
    assert not signer.verify_bytes(payload + b"changed", expected, context=context)


def test_signing_and_verification_do_not_duplicate_payload() -> None:
    payload = b"a" * (8 * 1024 * 1024)
    signer = ArtifactSigner(_TEST_KEY)
    tracemalloc.start()
    try:
        signature = signer.sign_bytes(payload)
        assert signer.verify_bytes(payload, signature)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Generous constant allowance, still far below a single full payload copy.
    assert peak < 1024 * 1024
