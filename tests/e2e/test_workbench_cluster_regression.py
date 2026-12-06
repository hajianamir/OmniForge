"""Independent regression, resampling, and authenticated study-scope checks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import product
from threading import Event
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from fastapi import Response
from fastapi.testclient import TestClient
from scipy import stats

from omniforge.api import workbench
from omniforge.api.auth import WORKBENCH_CSRF_COOKIE, issue_local_workbench_cookies, jwt_manager
from omniforge.api.main import create_app
from omniforge.api.studios import cluster_regression
from omniforge.core.types import Principal
from omniforge.ui.state import set_audit_only_columns, study_lock

WB = "/api/workbench"
URL = WB + "/s04/cluster-regression"
CR1 = {"method": "cr1"}
WCR = {"method": "wild_cluster", "seed": 73, "draws": 127}


def _principal(subject: str = "analyst", tenant: str = "cluster-study", role: str = "data_scientist") -> Principal:
    return Principal(subject=subject, tenant_id=tenant, roles=[role])


def _headers(sid: str, principal: Principal | None = None) -> dict[str, str]:
    return {"Authorization": f"Bearer {jwt_manager.create_token(principal or _principal())}", "X-Session-ID": sid}


def _data(n_groups: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(274)
    counts = 3 + np.arange(n_groups) % 6
    g = np.repeat(np.arange(n_groups), counts)
    z, x, noise = rng.normal(size=(3, len(g)))
    x += g * 0.13
    y = 0.8 + 0.62 * x - 0.25 * z + rng.normal(size=n_groups)[g] + noise * 0.4
    frame = pd.DataFrame({"outcome": y, "control": z, "exposure": x, "site": [f"site-{n_groups - k:02d}" for k in g]})
    return frame.iloc[rng.permutation(len(g))].copy()


def _setup(n_groups: int = 7) -> tuple[str, dict[str, Any], pd.DataFrame]:
    sid = uuid4().hex
    state = workbench.get_session_state(workbench._sid(sid, _principal()))
    state["uap_df"] = frame = _data(n_groups)
    return sid, state, frame


def _body(**changes: Any) -> dict[str, Any]:
    return {"outcome_column": "outcome", "cluster_column": "site", "predictors": ["control", "exposure"],
            "coefficient_column": "exposure", "include_intercept": True, "confirmed_design": True,
            "confidence": 0.90, "null_value": 0.4, "analysis": CR1, **changes}


def _design(frame: pd.DataFrame, intercept: bool = True) -> np.ndarray:
    correct = frame[["control", "exposure"]].to_numpy()
    return np.column_stack([np.ones(len(frame)), correct]) if intercept else correct


@pytest.mark.parametrize("intercept", [True, False])
@pytest.mark.parametrize("coefficient", ["exposure", "control"])
def test_cr1_statsmodels_and_independent_leverage(intercept: bool, coefficient: str) -> None:
    sid, _, frame = _setup()
    x = _design(frame, intercept)
    j = ["control", "exposure"].index(coefficient) + int(intercept)
    model = sm.OLS(frame["outcome"], x).fit(cov_type="cluster", cov_kwds={"groups": frame["site"]}, use_t=True)
    contrast = model.t_test((np.eye(x.shape[1])[[j]], 0.4))
    units = frame["site"].unique()
    sizes = frame["site"].value_counts().to_numpy()
    # Explicit hat diagonals and independent FWL regression on nuisance columns.
    h = np.diag(x @ np.linalg.inv(x.T @ x) @ x.T)
    q = np.delete(x, j, axis=1)
    residual = x[:, j] - q @ np.linalg.lstsq(q, x[:, j], rcond=None)[0]
    full = [sum(h[frame["site"] == unit]) / x.shape[1] for unit in units]
    partial = [sum(residual[frame["site"] == unit] ** 2) / (residual @ residual) for unit in units]
    with TestClient(create_app(), headers=_headers(sid)) as client:
        before = client.get(WB + "/state").json()
        response = client.post(URL, json=_body(include_intercept=intercept, coefficient_column=coefficient))
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "no-store"
        data = response.json()
        assert data["method"] == "cr1" and data["study_scope"] == "active_analysis_rows"
        assert data["design"]["include_intercept"] is intercept and data["design"]["coefficient_column"] == coefficient
        result = data["result"]
        assert result["coefficient_index"] == j and result["rows"] == len(frame)
        assert result["clusters"] == 7 and result["degrees_of_freedom"] == 6 and result["small_cluster_warning"] is True
        assert result["estimate"] == pytest.approx(model.params.iloc[j])
        assert result["standard_error"] == pytest.approx(model.bse.iloc[j])
        assert result["statistic"] == pytest.approx(contrast.tvalue.item())
        assert result["p_value"] == pytest.approx(contrast.pvalue.item())
        assert result["confidence_interval"] == pytest.approx(model.conf_int(alpha=0.1).iloc[j].tolist())
        d = data["diagnostics"]
        assert d == {"smallest_cluster_size": int(sizes.min()), "largest_cluster_size": int(sizes.max()),
                     "largest_cluster_row_share": pytest.approx(sizes.max() / len(frame)),
                     "max_design_leverage_share": pytest.approx(max(full)), "max_coefficient_partial_leverage": pytest.approx(max(partial)),
                     "partial_leverage_effective_clusters": pytest.approx(1 / sum(v**2 for v in partial))}
        assert "site-01" not in response.text
        assert client.get(WB + "/state").json() == before


@pytest.mark.parametrize("groups", [7, 11])
def test_wild_cluster_matches_explicit_null_restriction_and_refits(groups: int) -> None:
    sid, _, frame = _setup(groups)
    x, y = _design(frame), frame["outcome"].to_numpy()
    null = 0.4
    code, clusters = pd.factorize(frame["site"], sort=False)
    nuisance = x[:, :-1]
    fitted_null = x[:, -1] * null + nuisance @ np.linalg.lstsq(nuisance, y - x[:, -1] * null, rcond=None)[0]
    residuals = y - fitted_null
    inverse = np.linalg.inv(x.T @ x)
    multiplier = groups / (groups - 1) * (len(y) - 1) / (len(y) - x.shape[1])

    def t_stat(values: np.ndarray) -> float:
        estimate = np.linalg.lstsq(x, values, rcond=None)[0]
        row_scores = x * (values - x @ estimate)[:, None]
        score = np.stack([row_scores[code == k].sum(axis=0) for k in range(len(clusters))])
        cov = multiplier * inverse @ (score.T @ score) @ inverse
        return float((estimate[-1] - null) / np.sqrt(cov[-1, -1]))

    rng = np.random.default_rng(73)
    exact = groups <= 10
    masks = product((-1, 1), repeat=groups) if exact else (
        2 * rng.integers(0, 2, size=groups, dtype=np.int8) - 1 for _ in range(127))
    observed = t_stat(y)
    extreme = sum(abs(t_stat(fitted_null + np.asarray(w)[code] * residuals)) >= abs(observed) - 1e-12 for w in masks)
    loadings = x @ inverse[:, -1] * residuals
    expected_sd = np.sqrt(sum(loadings[code == j].sum()**2 for j in range(groups)))
    with TestClient(create_app(), headers=_headers(sid)) as client:
        body = _body(analysis=WCR)
        response = client.post(URL, json=body)
        assert response.status_code == 200, response.text
        data = response.json()
        actual = data["result"]
        draws = 2**groups if exact else 127
        correction = int(not exact)
        assert data["seed"] == (None if exact else 73)
        assert actual["enumerated"] is exact and actual["draws"] == draws and actual["extreme_draws"] == extreme
        assert actual["p_value"] == (extreme + correction) / (draws + correction)
        assert actual["null_bootstrap_standard_error"] == pytest.approx(expected_sd)
        cr1 = client.post(URL, json=_body()).json()["result"]
        assert actual["contrast"] == cr1
        assert actual["contrast"]["p_value"] == pytest.approx(2 * stats.t.sf(abs(observed), groups - 1))
        assert client.post(URL, json=body).json() == data


@pytest.mark.parametrize("changes", [
    {"confirmed_design": False}, {"include_intercept": "true"}, {"predictors": []}, {"predictors": ["exposure"] * 13},
    {"predictors": ["exposure", "exposure"]}, {"predictors": ["exposure", "site"]}, {"coefficient_column": "outcome"},
    {"outcome_column": "site"}, {"confidence": 1}, {"null_value": "0"}, {"analysis": {**WCR, "seed": 2**32}},
    {"analysis": {**WCR, "draws": 99}}, {"analysis": {**WCR, "draws": True}},
])
def test_invalid_or_ambiguous_plans_fail_closed(changes: dict[str, Any]) -> None:
    sid, _, _ = _setup()
    with TestClient(create_app(), headers=_headers(sid)) as client:
        response = client.post(URL, json=_body(**changes))
        assert response.status_code == 422 and response.headers["cache-control"] == "no-store", response.text


@pytest.mark.parametrize("failure,message", [
    ("missing", "missing measurements"), ("nonfinite", "finite real"), ("precision", "lose precision"),
    ("non_numeric", "numeric columns"), ("blank_cluster", "blank"), ("null_cluster", "missing for active"),
    ("mixed_cluster", "homogeneous"), ("rank", "full column-rank"), ("exact_fit", "exact OLS fit"),
    ("rows", "unique row identities"), ("few", "at least 6 independent"),
])
def test_invalid_design_data_are_not_trimmed_or_reencoded(failure: str, message: str) -> None:
    sid, _, frame = _setup(5 if failure == "few" else 7)
    first = frame.index[0]
    if failure == "missing":
        frame.loc[first, "outcome"] = np.nan
    elif failure == "nonfinite":
        frame.loc[first, "control"] = np.inf
    elif failure == "precision":
        frame["exposure"] = np.arange(len(frame), dtype=np.uint64) + np.uint64(2**63 + 1)
    elif failure == "non_numeric":
        frame["exposure"] = "unknown"
    elif failure == "blank_cluster":
        frame.loc[first, "site"] = " "
    elif failure == "null_cluster":
        frame.loc[first, "site"] = None
    elif failure == "mixed_cluster":
        frame["site"] = frame["site"].astype(object)
        frame.loc[first, "site"] = 4
    elif failure == "rank":
        frame["control"] = frame["exposure"] * 2
    elif failure == "exact_fit":
        frame["outcome"] = frame["exposure"] * 2 + frame["control"]
    elif failure == "rows":
        frame.index = [0] * len(frame)
    with TestClient(create_app(), headers=_headers(sid)) as client:
        response = client.post(URL, json=_body(analysis=WCR if failure == "few" else CR1))
        assert response.status_code == 422 and message in response.text, response.text
        if failure == "few":
            assert client.post(URL, json=_body()).status_code == 200


def test_bounds_preserve_cr1_and_use_actual_sign_count(monkeypatch: pytest.MonkeyPatch) -> None:
    sid, _, frame = _setup()
    with TestClient(create_app(), headers=_headers(sid)) as client:
        exact_work = 2**7 * len(frame) * (2 * 3 + 8)
        monkeypatch.setattr(cluster_regression, "MAX_BOOTSTRAP_WORK", exact_work)
        # Must ignore the requested 5,000 when it enumerates 128 signs.
        body = _body(analysis={**WCR, "draws": 5000})
        assert client.post(URL, json=body).status_code == 200
        monkeypatch.setattr(cluster_regression, "MAX_BOOTSTRAP_WORK", exact_work - 1)
        response = client.post(URL, json=body)
        assert response.status_code == 422 and "work limit" in response.text
        assert client.post(URL, json=_body()).status_code == 200
        monkeypatch.setattr(cluster_regression, "MAX_ROWS", len(frame) - 1)
        response = client.post(URL, json=_body())
        assert response.status_code == 422 and "no subsampling" in response.text


def test_owner_permission_csrf_exclusions_and_audit_only_scope() -> None:
    sid, _, frame = _setup()
    with TestClient(create_app()) as client:
        assert client.post(URL, json=_body()).status_code == 401
        viewer = _headers(sid, _principal(role="viewer"))
        assert client.post(URL, headers=viewer, json=_body()).status_code == 200
        for outsider in [_headers(sid, _principal(subject="other")), _headers(sid, _principal(tenant="other")), _headers(uuid4().hex)]:
            assert client.post(URL, headers=outsider, json=_body()).status_code == 400
        set_audit_only_columns(frame, ["site"])
        assert "available analysis columns" in client.post(URL, headers=viewer, json=_body()).text
        set_audit_only_columns(frame, [])
        assert client.post(WB + "/exclusions", headers=_headers(sid), json={"excluded_columns": ["control"]}).is_success
        assert "available analysis columns" in client.post(URL, headers=viewer, json=_body()).text
        issued = Response()
        issue_local_workbench_cookies(issued)
        for value in issued.headers.getlist("set-cookie"):
            name, cookie = value.split(";", 1)[0].split("=", 1)
            client.cookies.set(name, cookie)
        assert client.post(URL, json=_body()).status_code == 403
        assert client.post(URL, headers={"X-CSRF-Token": client.cookies.get(WORKBENCH_CSRF_COOKIE)}, json=_body()).status_code == 400


def test_discards_an_in_flight_fit_after_study_replacement(monkeypatch: pytest.MonkeyPatch) -> None:
    sid, state, frame = _setup()
    original = cluster_regression.cluster_robust_ols

    def changed(*args: Any, **kwargs: Any) -> Any:
        fitted = original(*args, **kwargs)
        state["uap_df"] = frame.copy()
        return fitted

    monkeypatch.setattr(cluster_regression, "cluster_robust_ols", changed)
    with TestClient(create_app(), headers=_headers(sid)) as client:
        response = client.post(URL, json=_body())
        assert response.status_code == 409 and "changed" in response.text and "estimate" not in response.text


@pytest.mark.parametrize(("analysis", "calculator"), [(CR1, "cluster_robust_ols"), (WCR, "wild_cluster_bootstrap_test")])
@pytest.mark.parametrize("field", ["outcome", "control", "exposure", "site", "unrelated"])
def test_cluster_fit_withholds_results_if_selected_input_changes_in_place(
    analysis: dict[str, Any], calculator: str, field: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid, state, frame = _setup()
    frame["unrelated"] = 0
    original = getattr(cluster_regression, calculator)
    with TestClient(create_app(), headers=_headers(sid)) as client:
        body = _body(analysis=analysis)
        before = client.post(URL, json=body)
        assert before.status_code == 200, before.text

        def edited(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            with study_lock(state):
                frame.loc[frame.index[0], field] = "new-site" if field == "site" else 91
            assert state["uap_df"] is frame
            return result

        monkeypatch.setattr(cluster_regression, calculator, edited)
        actual = client.post(URL, json=body)
        assert actual.headers["cache-control"] == "no-store"
        if field == "unrelated":
            assert actual.status_code == 200 and actual.json() == before.json()
        else:
            assert actual.status_code == 409 and set(actual.json()) == {"detail"}, actual.text
            monkeypatch.setattr(cluster_regression, calculator, original)
            fresh = client.post(URL, json=body)
            assert fresh.status_code == 200 and fresh.json() != before.json(), fresh.text


def test_cluster_regression_allows_concurrent_writer_but_withholds_old_result(monkeypatch: pytest.MonkeyPatch) -> None:
    sid, state, frame = _setup()
    entered, resume = Event(), Event()
    original = cluster_regression.wild_cluster_bootstrap_test

    def paused(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert resume.wait(timeout=10), "calculation was not released"
        return original(*args, **kwargs)

    monkeypatch.setattr(cluster_regression, "wild_cluster_bootstrap_test", paused)
    with TestClient(create_app(), headers=_headers(sid)) as client, ThreadPoolExecutor(max_workers=2) as workers:
        request = workers.submit(client.post, URL, json=_body(analysis=WCR))
        try:
            assert entered.wait(timeout=10), "calculation was not reached"

            def edit() -> None:
                with study_lock(state):
                    frame.loc[frame.index[0], "outcome"] = 91

            workers.submit(edit).result(timeout=5)
        finally:
            resume.set()
        rejected = request.result(timeout=10)
        assert rejected.status_code == 409 and rejected.headers["cache-control"] == "no-store", rejected.text
        assert set(rejected.json()) == {"detail"}
