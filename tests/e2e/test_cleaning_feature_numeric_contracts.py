"""Studio 01 and Studio 05 numeric semantics and audit identity through HTTP commits."""

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.preprocessing import PowerTransformer

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app
from omniforge.api.workbench import _sid
from omniforge.core.types import Principal
from omniforge.core.utils import compute_dataframe_checksum as digest
from omniforge.ui.state import get_session_state


def session(frame):
    sid = uuid4().hex
    client = TestClient(create_app(), headers={"X-API-Key": get_api_key(), "X-Session-ID": sid})
    r = client.post("/api/workbench/s01/upload", files={"file": ("rates.csv", frame.to_csv(index=False), "text/csv")})
    assert r.status_code == 200, r.text
    principal = Principal(subject="api_key_principal", roles=["admin"], tenant_id="default-tenant")
    return client, get_session_state(_sid(sid, principal))


def post(client, route, body):
    r = client.post("/api/workbench/" + route, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_clean_report_hash_scope_percentage_policy_and_preview():
    frame = pd.DataFrame(
        {"clock": np.arange(100), "Interest rate": ["25%", "0.25"] * 50, "flat": 9, "target": np.cos(np.arange(100))}
    )
    client, state = session(frame)
    before = state["uap_df"].copy()
    lock = post(
        client,
        "split-lock",
        {
            "strategy": "time_series",
            "time_col": "clock",
            "target_col": "target",
            "gap": 2,
            "test_size": 0.2,
            "cv_folds": 2,
        },
    )["split_lock"]
    options = {
        "mode": "custom",
        "outlier_method": "none",
        "handle_outliers": "none",
        "drop_duplicates": False,
        "drop_constant_columns": True,
        "standardize_column_names": True,
    }
    preview = post(client, "s01/clean", {**options, "preview_only": True})["cleaning_report"]
    assert digest(before) == digest(state["uap_df"])
    report = post(client, "s01/clean", options)["cleaning_report"]
    assert report == preview
    after = state["uap_df"]
    assert report["input_checksum"] == digest(before)
    assert report["output_checksum"] == digest(after)
    assert report["output_shape"] == [100, 3]
    assert after.interest_rate.iloc[:2].tolist() == ["25%", "0.25"]
    assert report["percentage_policies"]["Interest rate"] == "preserved_text_undeclared_unit"
    train, test = lock["train_indices"], lock["test_indices"]
    reserved = sorted(set(range(100)) - set(train) - set(test))
    for name, positions in (("train", train), ("test", test), ("reserved", reserved)):
        part = report["partitions"][name]
        assert part["input_checksum"] == digest(before.iloc[positions])
        assert part["output_checksum"] == digest(after.iloc[positions])
        assert part["fitted_here"] == (name == "train")
    client.close()


@pytest.mark.parametrize(("unit", "expected"), [("fraction", [0.25, 0.25]), ("percentage_points", [0.25, 0.0025])])
def test_declared_percentage_conventions(unit, expected):
    client, state = session(pd.DataFrame({"rate": ["25%", "0.25"] * 20, "target": np.arange(40)}))
    post(client, "split-lock", {"strategy": "time_series", "target_col": "target", "test_size": 0.2, "gap": 2})
    report = post(
        client,
        "s01/clean",
        {
            "percentage_units": {"rate": unit},
            "outlier_method": "none",
            "drop_duplicates": False,
            "drop_constant_columns": False,
        },
    )["cleaning_report"]
    np.testing.assert_allclose(state["uap_df"].rate, expected * 20)
    previous_output = digest(state["uap_df"])
    post(
        client,
        "s01/clean",
        {
            "percentage_units": {"rate": unit},
            "outlier_method": "none",
            "drop_duplicates": False,
            "drop_constant_columns": False,
        },
    )
    assert digest(state["uap_df"]) == previous_output
    assert report["percentage_policies"]["rate"] == f"bare_{unit}_to_fraction"
    client.close()


def test_skew_and_ratio_materialization_and_repetition():
    frame = pd.DataFrame(
        {
            "amount": np.arange(40.0, 140.0),
            "units": [0.0, -2.0, 2.0, 3.0] * 25,
            "metric": np.exp(np.linspace(0, 8, 100)),
            "metric__yeo_johnson": 123,
            "target": np.arange(100),
        }
    )
    client, state = session(frame)
    lock = post(client, "split-lock", {"strategy": "time_series", "target_col": "target", "test_size": 0.2})[
        "split_lock"
    ]
    before = state["uap_df"].copy()
    opts = {"correct_skew": True, "add_interactions": True, "add_polynomials": False, "add_datetime_features": False}
    preview = post(client, "s05/engineer", {**opts, "commit": False})
    assert state["uap_df"].equals(before)
    commit = post(client, "s05/engineer", {**opts, "commit": True})
    assert preview["new_features"] == commit["new_features"]
    after = state["uap_df"]
    assert after["metric__yeo_johnson"].eq(123).all()
    transformer = PowerTransformer(method="yeo-johnson", standardize=False).fit(
        before[["metric"]].iloc[lock["train_indices"]]
    )
    feature = "metric__yeo_johnson_2"
    np.testing.assert_allclose(after[feature], transformer.transform(before[["metric"]]).ravel())
    assert commit["feature_provenance"]["yeo_johnson_lambda"][feature] == transformer.lambdas_[0]
    assert commit["feature_provenance"]["sources"][feature] == ["metric"]
    assert pd.isna(after["amount_div_units"].iloc[0])
    assert after["amount_div_units__invalid"].iloc[:3].tolist() == [True, False, False]
    assert after["amount_div_units"].iloc[1:3].tolist() == [-20.5, 21.0]
    repeated = post(client, "s05/engineer", opts)
    assert repeated["n_created"] == 0 and repeated["updated_features"] == []
    # Simulate a restored pre-correction workspace with the old finite positive ratios.
    state["uap_df"]["amount_div_units"] = after.amount / (after.units.abs() + 1e-6)
    upgraded = post(client, "s05/engineer", opts)
    assert "amount_div_units" in upgraded["updated_features"]
    assert pd.isna(state["uap_df"]["amount_div_units"].iloc[0])
    client.close()
