from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from omniforge.core.exceptions import MLOpsError
from omniforge.core.security import ArtifactSigner
from omniforge.mlops.evidence import EvidenceStore
from omniforge.mlops.label_arrivals import LabelArrivalTracker, LabelExpectation


def test_arrival_history_excludes_future_labels_and_other_tenants(tmp_path):
    signer = ArtifactSigner("test-only-" + "x" * 40)
    evidence = EvidenceStore(tmp_path / "evidence.db", tenant_id="one", signer=signer)
    tracker = LabelArrivalTracker(tmp_path / "labels.db", evidence)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    end = start + timedelta(hours=1)
    for prediction in ("a", "b"):
        expectation = LabelExpectation(model_version="model:1", prediction_id=prediction, predicted_at=start, expected_at=end)
        tracker.expect(expectation)
        tracker.expect(expectation)
    tracker.arrive("model:1", "a", arrived_at=end)
    tracker.arrive("model:1", "b", arrived_at=end + timedelta(hours=2))
    tracker.arrive("model:1", "b", arrived_at=end + timedelta(hours=2))
    early = tracker.report("model:1", start=start, end=end, as_of=end)
    result = json.loads(evidence.read(early.evidence_id)[1])
    assert result["counts"] == dict(expected=2, arrived=1, pending=0, overdue=1, arrived_late=0)
    assert result["stale_label_alert"] and result["label_coverage"] == 0.5
    late = tracker.report("model:1", start=start, end=end, as_of=end + timedelta(hours=3))
    result = json.loads(evidence.read(late.evidence_id)[1])
    assert result["counts"]["arrived_late"] == 1 and result["label_coverage"] == 1
    assert tracker.report("model:1", start=start, end=end, as_of=end) == early
    with pytest.raises(MLOpsError, match="different arrival"):
        tracker.arrive("model:1", "a", arrived_at=end + timedelta(minutes=1))
    other = LabelArrivalTracker(tmp_path / "labels.db", EvidenceStore(tmp_path / "evidence.db", tenant_id="two", signer=signer))
    with pytest.raises(MLOpsError, match="no label expectation"):
        other.arrive("model:1", "a", arrived_at=end)
