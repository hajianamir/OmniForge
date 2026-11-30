"""Independent numerical and scope checks for Studio 00 relationships."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy.stats import chi2_contingency

from omniforge.api.auth import get_api_key
from omniforge.api.main import create_app


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(), headers={"X-API-Key": get_api_key()})


def _upload(client: TestClient, frame: pd.DataFrame, number_convention: str | None = None) -> dict[str, str]:
    headers = {"X-Session-ID": uuid4().hex}
    settings = {"number_convention": number_convention} if number_convention else {}
    response = client.post(
        "/api/workbench/s01/upload",
        headers=headers,
        data=settings,
        files={"file": ("relationships.csv", frame.to_csv(index=False).encode(), "text/csv")},
    )
    assert response.status_code == 200, response.text
    return headers


def _relationships(client: TestClient, headers: dict[str, str]) -> dict:
    response = client.get("/api/workbench/s00/data_relationships", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def _pair(payload: dict, a: str, b: str) -> dict:
    return next(row for row in payload["pairs"] if {row["feature_a"], row["feature_b"]} == {a, b})


def test_locale_relationships_require_an_explicit_convention(client: TestClient) -> None:
    prices = ["1,2", "1,23", "1,235", "2,3", "2,34", "2,345", "1,5", "3,50"] * 3
    # The declared convention applies to the whole file, so use integer
    # thousandths as an independent reference without a decimal separator.
    amounts = [round(1000 * float(price.replace(",", "."))) for price in prices]
    frame = pd.DataFrame({"price": prices, "target": amounts})
    reference = np.corrcoef([int(price.replace(",", "")) for price in prices], amounts)[0, 1]
    assert reference < 0.95

    preserved = _relationships(client, _upload(client, frame))
    absent = _pair(preserved, "price", "target")
    assert preserved["unresolved_number_columns"] == ["price"]
    assert absent["association_value"] is absent["pearson"] is absent["eta_squared"] is None
    assert absent["n_complete"] == 24 and absent["n_used"] == 0
    assert "preserved as text" in absent["reason"]
    assert preserved["correlation_matrix"]["columns"] == ["target"]

    resolved = _relationships(client, _upload(client, frame, "comma_decimal"))
    numeric = _pair(resolved, "price", "target")
    assert resolved["unresolved_number_columns"] == []
    assert numeric["pearson"] == pytest.approx(1)
    assert numeric["spearman"] == pytest.approx(1)
    assert numeric["dcor"] == pytest.approx(1)
    assert numeric["n_complete"] == numeric["n_used"] == numeric["dcor_n"] == 24


def test_nominal_associations_are_invariant_to_relabeling(client: TestClient) -> None:
    group = np.repeat(["alpha", "beta", "delta", "epsilon"], 8)
    status = np.array(["yes", "yes", "yes", "yes", "yes", "yes", "yes", "no"] * 2 + ["yes", "no"] * 8)
    amounts = np.repeat([3.0, 5.0, 8.0, 15.0], 8) + np.tile(np.linspace(0, 4, 8), 4)
    original = pd.DataFrame({"group": group, "status": status, "target": amounts})
    relabeled = original.assign(group=original["group"].map({
        "alpha": "ZZZ", "beta": "aaa", "delta": "middle", "epsilon": "bbb",
    }))
    counts = pd.crosstab(group, status).to_numpy()
    n = len(group)
    n_rows, n_cols = counts.shape
    phi_sq_corrected = max(
        0.0, chi2_contingency(counts, correction=False).statistic / n - (n_rows - 1) * (n_cols - 1) / (n - 1),
    )
    cramer_reference = np.sqrt(phi_sq_corrected / min(
        n_rows - 1 - (n_rows - 1) ** 2 / (n - 1), n_cols - 1 - (n_cols - 1) ** 2 / (n - 1),
    ))
    grand_mean = amounts.mean()
    group_sums = sum(
        np.count_nonzero(group == name) * (amounts[group == name].mean() - grand_mean) ** 2
        for name in set(group)
    )
    eta_reference = group_sums / np.sum((amounts - grand_mean) ** 2)

    for frame in (original, relabeled):
        payload = _relationships(client, _upload(client, frame))
        nominal = _pair(payload, "group", "status")
        mixed = _pair(payload, "group", "target")
        assert nominal["association_metric"] == "cramers_v_bias_corrected"
        assert nominal["cramers_v"] == pytest.approx(cramer_reference)
        assert mixed["association_metric"] == "eta_squared"
        assert mixed["eta_squared"] == pytest.approx(eta_reference)
        assert payload["correlation_matrix"]["columns"] == ["target"]
        for result in (nominal, mixed):
            assert result["pearson"] is result["spearman"] is result["dcor"] is None
            assert result["n_complete"] == result["n_used"] == n and result["dcor_n"] == 0


def test_relationships_disclose_pair_denominators_and_unavailable_statistics(client: TestClient) -> None:
    frame = pd.DataFrame({
        "tiny": np.arange(9) * 1e-14,
        "constant": np.ones(9),
        "short": [1.0, 2.0, 3.0, 4.0, None, None, None, None, None],
        "partial": [1.0, None, 3.0, 4.0, 5.0, None, 7.0, 8.0, 9.0],
        "target": np.arange(9, dtype=float),
    })
    payload = _relationships(client, _upload(client, frame))
    pair = _pair(payload, "partial", "target")
    assert pair["n_complete"] == pair["n_used"] == 7
    assert pair["pearson"] == pytest.approx(1.0)
    assert _pair(payload, "tiny", "target")["dcor"] == pytest.approx(1.0)
    null = _pair(payload, "constant", "target")
    assert null["pearson"] is null["association_value"] is None
    assert null["n_complete"] == 9 and null["n_used"] == 0
    assert "constant" in null["reason"]
    insufficient = _pair(payload, "short", "target")
    assert insufficient["pearson"] is None and insufficient["n_complete"] == 4
    matrix = payload["correlation_matrix"]
    target_index, partial_index = (matrix["columns"].index(name) for name in ("target", "partial"))
    assert matrix["n_complete"][target_index][partial_index] == 7
    assert matrix["values"][target_index][partial_index] == pytest.approx(1.0)


def test_distance_correlation_sample_is_independent_of_csv_row_order(client: TestClient) -> None:
    rng = np.random.default_rng(413)
    x = rng.normal(size=515)
    y = 2 * x**2 + rng.normal(scale=0.4, size=len(x))
    frame = pd.DataFrame({"measure": x, "target": y})
    result = _pair(_relationships(client, _upload(client, frame)), "measure", "target")
    reordered = _pair(
        _relationships(client, _upload(client, frame.sample(frac=1, random_state=495))), "measure", "target",
    )
    # Independent empirical distance correlation of the reported 400-pair sample.
    order = np.lexsort((y, x))
    indices = order[np.random.default_rng(42).choice(len(frame), size=400, replace=False)]
    centered = []
    for values in (x[indices], y[indices]):
        distances = np.abs(values[:, None] - values)
        centered.append(distances - distances.mean(axis=0) - distances.mean(axis=1)[:, None] + distances.mean())
    a, b = centered
    reference = np.sqrt(np.sum(a * b) / np.sqrt(np.sum(a**2) * np.sum(b**2)))
    assert result["n_complete"] == 515 and result["dcor_n"] == 400
    assert result["association_metric"] == "distance_correlation"
    assert result["n_used"] == 400
    assert result["dcor"] == pytest.approx(reference, abs=5e-7)
    assert reordered["dcor"] == result["dcor"]


def test_study_scope_reserves_target_slots_and_excludes_cleaning_flags(client: TestClient) -> None:
    rng = np.random.default_rng(27)
    frame = pd.DataFrame(rng.normal(size=(40, 32)), columns=[f"col_{i:02d}" for i in range(32)])
    frame["col_00"] = frame["col_00"].mask(np.arange(len(frame)) % 5 == 0)
    frame["target_a"] = rng.normal(size=len(frame))
    frame["target_b"] = rng.normal(size=len(frame))
    headers = _upload(client, frame)
    for endpoint, payload in (
        ("targets", {"targets": ["target_a", "target_b"]}),
        ("exclusions", {"excluded_columns": ["col_01"]}),
        ("s01/clean", {
            "mode": "custom", "add_missing_indicators": True,
            "standardize_column_names": True, "drop_duplicates": False, "handle_outliers": "flag",
        }),
    ):
        response = client.post(f"/api/workbench/{endpoint}", headers=headers, json=payload)
        assert response.status_code == 200, response.text
    audit_flags = set(response.json()["state"]["audit_only_columns"])
    assert "col_00_is_missing" in audit_flags
    relationships = _relationships(client, headers)
    scope = relationships["scope"]
    considered = set(scope["columns_considered"])
    assert considered.isdisjoint(audit_flags | {"col_01"})
    assert set(relationships["audit_only_columns"]) == audit_flags
    assert {"target_a", "target_b"} <= considered
    assert relationships["n_cols"] == 33
    assert len(considered) == 30 and len(scope["columns_omitted"]) == 3
    assert len(relationships["correlation_matrix"]["columns"]) == 12
    assert scope["pairs_considered"] == 435 and scope["pairs_returned"] == 200
    assert scope["target_pairs_returned"] == 56
    target_pairs = relationships["target_relationships"]
    assert {pair["target"] for pair in target_pairs} == {"target_a", "target_b"}
    assert all(pair["feature"] not in {"target_a", "target_b"} for pair in target_pairs)
