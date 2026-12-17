from __future__ import annotations

import pytest

from omniforge.core.security import AuditLogger


@pytest.mark.parametrize("suffix", ['[]', 'null', '42', '"text"', '{'])
def test_corrupt_record_returns_verified_prefix_count(tmp_path, suffix):
    path = tmp_path / 'audit.jsonl'
    logger = AuditLogger(path)
    logger.log_event(action='test', resource_type='test', resource_id='one')
    with path.open('a', encoding='utf-8') as handle:
        handle.write(suffix + '\n')
    assert AuditLogger.verify_file(path) == (False, 1)


def test_recent_events_keep_order_and_limit(tmp_path):
    logger = AuditLogger(tmp_path / 'audit.jsonl')
    for index in range(7):
        logger.log_event(action='test', resource_type='test', resource_id=str(index))
    assert [event.resource_id for event in logger.read_events(3)] == ['4', '5', '6']
    assert logger.verify_chain() == (True, 7)


def test_append_streams_large_prefix_and_rechecks_early_bytes(tmp_path, monkeypatch):
    from pathlib import Path

    from omniforge.core.exceptions import SecurityError

    path = tmp_path / "audit.jsonl"
    logger = AuditLogger(path)
    logger.log_event(action="test", resource_type="test", resource_id="first")
    # Whitespace is part of the raw historical digest even though it adds no event.
    with path.open("ab") as handle:
        handle.write(b" \n" * (1024 * 1024))

    reads: list[int] = []
    original_open = Path.open

    class CountReads:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.handle.close()

        def read(self, size=-1):
            assert 0 <= size <= 1024 * 1024
            reads.append(size)
            return self.handle.read(size)

        def __iter__(self):
            return iter(self.handle)

        def tell(self):
            return self.handle.tell()

    def tracked_open(target, mode="r", *args, **kwargs):
        handle = original_open(target, mode, *args, **kwargs)
        return CountReads(handle) if target == path and mode == "rb" else handle

    monkeypatch.setattr(Path, "open", tracked_open)
    logger.log_event(action="test", resource_type="test", resource_id="second")
    reads.clear()
    logger.log_event(action="test", resource_type="test", resource_id="third")
    assert len(reads) >= 3
    assert logger.verify_chain() == (True, 3)

    with path.open("r+b") as handle:
        handle.seek(0)
        handle.write(b"[")
    size = path.stat().st_size
    with pytest.raises(SecurityError, match="historical prefix"):
        logger.log_event(action="test", resource_type="test", resource_id="blocked")
    assert path.stat().st_size == size
