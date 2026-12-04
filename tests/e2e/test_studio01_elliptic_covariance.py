"""Studio 01 keeps failed elliptic fits observable and non-mutating."""

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.covariance import EllipticEnvelope

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.core.exceptions import DataCleaningError
from omniforge.data import cleaning
from omniforge.data.cleaning import CleaningConfig, DataCleaner


def _full_rank_frame() -> pd.DataFrame:
    rng = np.random.default_rng(71)
    frame = pd.DataFrame(rng.standard_normal((100, 2)), columns=["x", "y"])
    frame.loc[0, "x"] = 30.0
    return frame


@pytest.mark.parametrize("case", ["constant", "collinear", "overwide"])
def test_sdk_rejects_degenerate_training_covariance(case: str) -> None:
    rng = np.random.default_rng(71)
    signal = np.arange(20, dtype=float)
    frame = (
        pd.DataFrame({"x": signal, "y": np.ones(20)}) if case == "constant"
        else pd.DataFrame({"x": signal, "y": signal * 50.0 + 10.0}) if case == "collinear"
        else pd.DataFrame(rng.standard_normal((20, 20)), columns=[f"x{i}" for i in range(20)])
    )
    cleaner = DataCleaner(CleaningConfig(outlier_method="elliptic", outlier_action="flag"))
    cleaner.fit(_full_rank_frame())
    with pytest.raises(DataCleaningError, match="covariance is singular"):
        cleaner.fit(frame)
    with pytest.raises(RuntimeError, match="must be fitted"):
        cleaner.transform(frame)


def test_sdk_sanitizes_estimator_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise ValueError("private estimator diagnostic")

    failure_events = []
    monkeypatch.setattr(EllipticEnvelope, "fit", fail)
    monkeypatch.setattr(cleaning.logger, "warning", lambda event, **fields: failure_events.append((event, fields)))
    cleaner = DataCleaner(CleaningConfig(outlier_method="elliptic", outlier_action="flag"))
    with pytest.raises(DataCleaningError, match="could not estimate") as raised:
        cleaner.fit(_full_rank_frame())
    assert "private estimator diagnostic" not in raised.value.message
    assert failure_events == [(
        "elliptic_envelope_fit_unavailable", {"rows": 100, "columns": 2, "failure_type": "ValueError"},
    )]


def test_sdk_rejects_singular_robust_subset(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = EllipticEnvelope.fit

    def singular_fit(self, values):
        fitted = fit(self, values)
        fitted.covariance_ = np.ones((2, 2))
        return fitted

    monkeypatch.setattr(EllipticEnvelope, "fit", singular_fit)
    cleaner = DataCleaner(CleaningConfig(outlier_method="elliptic", outlier_action="flag"))
    with pytest.raises(DataCleaningError, match="singular robust covariance"):
        cleaner.fit(_full_rank_frame())


@pytest.mark.parametrize("preview", [True, False])
def test_authenticated_covariance_failure_does_not_commit_cleaning(preview: bool) -> None:
    frame = pd.DataFrame({"x": np.arange(40), "y": np.ones(40), "target": np.arange(40) + 10})
    with TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": uuid4().hex}) as client:
        base = "/api/workbench"
        upload = client.post(f"{base}/s01/upload", files={"file": ("numeric.csv", frame.to_csv(index=False), "text/csv")})
        assert upload.status_code == 200, upload.text
        before = client.get(f"{base}/s01/grid").json()
        bad = client.post(f"{base}/s01/clean", json={
            "mode": "custom", "preview_only": preview, "drop_duplicates": False,
            "outlier_method": "elliptic_envelope", "handle_outliers": "flag",
        })
        assert bad.status_code == 400, bad.text
        error = bad.json()
        assert error["error_code"] == "OmniForge-DATA-002"
        assert "covariance is singular" in error["message"] and error["suggestions"]
        assert client.get(f"{base}/s01/grid").json() == before
        assert "s01_clean" not in client.get(f"{base}/results").json()["results"]

        recovered = client.post(f"{base}/s01/clean", json={
            "mode": "custom", "outlier_method": "iqr", "handle_outliers": "flag",
        })
        assert recovered.status_code == 200, recovered.text


def test_sdk_elliptic_flags_match_the_full_rank_estimator() -> None:
    frame = _full_rank_frame()
    expected = EllipticEnvelope(contamination=0.05, random_state=42).fit(frame.to_numpy()).predict(frame.to_numpy()) < 0
    cleaner = DataCleaner(CleaningConfig(outlier_method="elliptic", outlier_action="flag", contamination=0.05))
    output, _ = cleaner.fit_transform(frame)
    assert output["__is_multivariate_outlier"].astype(bool).tolist() == expected.tolist()
