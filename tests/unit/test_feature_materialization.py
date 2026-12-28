from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from omniforge.core.exceptions import MLOpsError
from omniforge.core.security import ArtifactSigner
from omniforge.data.feature_store import LocalFeatureStore
from omniforge.features.materialization import FeatureMaterializer
from omniforge.mlops.evidence import EvidenceStore
from omniforge.mlops.lifecycle_contracts import FeatureContract


def test_snapshot_recovers_and_serves_same_contract(tmp_path, monkeypatch):
    now = datetime.now(UTC)
    contract = FeatureContract(name="amount", dtype="float64", nullable=False, allowed_range=(0, 100),
                               freshness_sla_seconds=3600, completeness_floor=1, owner="owner", approver="reviewer",
                               version="1", transformation_hash="a" * 64)
    frame = pd.DataFrame({"entity": ["a", "a"], "event": [now - timedelta(minutes=2), now], "amount": [1.0, 2.0]})
    evidence = EvidenceStore(tmp_path / "evidence.db", tenant_id="one", signer=ArtifactSigner("test-only-" + "x" * 40))
    materializer = FeatureMaterializer(tmp_path / "features", evidence)
    options = dict(view="amounts", version="1", join_keys=("entity",), timestamp_column="event", contracts=(contract,), as_of=now)
    original = LocalFeatureStore.materialize_to_online
    with monkeypatch.context() as patch:
        patch.setattr(LocalFeatureStore, "materialize_to_online", lambda *_: (_ for _ in ()).throw(OSError("interrupted")))
        with pytest.raises(OSError):
            materializer.materialize(frame, **options)
    store, record = materializer.materialize(frame, **options)
    assert LocalFeatureStore.materialize_to_online is original
    assert evidence.get(record.evidence_id) == record
    assert store.get_online_features("amounts", [{"entity": "a"}])[0]["amount"] == 2.0
    queries = pd.DataFrame({"entity": ["a"], "prediction_time": [now - timedelta(minutes=1)]})
    historical = store.get_historical_features(queries, ["amounts:amount"], entity_timestamp_col="prediction_time")
    assert historical["amount"].iloc[0] == 1.0
    assert materializer.materialize(frame, **options)[1] == record
    with pytest.raises(MLOpsError, match="different evidence"):
        materializer.materialize(frame.assign(amount=[3.0, 4.0]), **options)
