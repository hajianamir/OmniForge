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
