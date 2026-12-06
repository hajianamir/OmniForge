"""Release-surface statistical and study-scope checks for fixed-horizon inference."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from math import gamma, sqrt
from threading import Event
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi import Response
from fastapi.testclient import TestClient
from scipy import stats

from omniforge.api import workbench
from omniforge.api.auth import WORKBENCH_CSRF_COOKIE, issue_local_workbench_cookies, jwt_manager
from omniforge.api.main import create_app
from omniforge.api.studios import mean_comparison
from omniforge.core.types import Principal
from omniforge.ui.state import set_audit_only_columns, study_lock

WB = "/api/workbench"
URL = WB + "/s04/mean-comparison"
GROUPED = {"design": "independent", "outcome_column": "value", "group_column": "cohort", "first_group": "A", "second_group": "B"}
PAIRED = {"design": "paired", "first_column": "after", "second_column": "before"}
BASE_ROWS = "value,cohort,before,after\n4,A,10,11\n7,A,12,12\n9,A,15,15\n2,B,11,12\n5,B,14,14\n6,B,18,19\n10,B,22,22\n100,Other,23,23\n"


def _principal(subject: str = "analyst", tenant: str = "mean-study", role: str = "data_scientist") -> Principal:
    return Principal(subject=subject, tenant_id=tenant, roles=[role])


def _credentials(sid: str, *, subject: str = "analyst", tenant: str = "mean-study", role: str = "data_scientist") -> dict[str, str]:
    token = jwt_manager.create_token(_principal(subject, tenant, role))
    return {"Authorization": f"Bearer {token}", "X-Session-ID": sid}


def _upload(client: TestClient, text: str = BASE_ROWS) -> None:
    response = client.post(WB + "/s01/upload", files={"file": ("fixed-study.csv", text.encode(), "text/csv")})
    assert response.status_code == 200, response.text


def _request(sample: dict[str, Any], **analysis: Any) -> dict[str, Any]:
    return {"sample": sample, "analysis": analysis, "confirmed_design": True}


def test_effect_sizes_preserve_first_minus_second_and_disclose_unselected_rows() -> None:
    x, y = [4, 7, 9], [2, 5, 6, 10]
    df = len(x) + len(y) - 2
    sd = sqrt(((len(x) - 1) * np.var(x, ddof=1) + (len(y) - 1) * np.var(y, ddof=1)) / df)
    expected = {"cliffs_delta": sum((a > b) - (a < b) for a in x for b in y) / (len(x) * len(y)),
                "hedges_g": (np.mean(x) - np.mean(y)) / sd * gamma(df / 2) / (sqrt(df / 2) * gamma((df - 1) / 2))}
    with TestClient(create_app(), headers=_credentials(uuid4().hex)) as client:
        _upload(client)
        state_before = client.get(WB + "/state").json()
        for method, reference in expected.items():
            response = client.post(URL, json=_request(GROUPED, method=method))
            assert response.status_code == 200, response.text
            assert response.headers["cache-control"] == "no-store"
            result = response.json()
            assert result["method"] == method and result["order"] == "first_minus_second"
            assert result["sample"] == {"design": "independent", "study_rows": 8, "first_size": 3,
                                        "second_size": 4, "rows_in_other_groups": 1}
            assert result["result"] == {"estimate": pytest.approx(reference)}
            reversed_groups = {**GROUPED, "first_group": "B", "second_group": "A"}
            assert client.post(URL, json=_request(reversed_groups, method=method)).json()["result"]["estimate"] == pytest.approx(-reference)
        assert client.get(WB + "/state").json() == state_before


@pytest.mark.parametrize("design", ["independent", "paired"])
def test_equivalence_matches_independent_scipy_shifted_null_and_interval(design: str) -> None:
    low, high, alpha = (-4.0, 5.0, 0.05) if design == "independent" else (-1.0, 2.0, 0.05)
    with TestClient(create_app(), headers=_credentials(uuid4().hex)) as client:
        _upload(client)
        response = client.post(URL, json=_request(GROUPED if design == "independent" else PAIRED, method="equivalence",
                                                  lower_margin=low, upper_margin=high, alpha=alpha))
        assert response.status_code == 200, response.text
        result = response.json()["result"]
    if design == "independent":
        x, y = np.array([4, 7, 9]), np.array([2, 5, 6, 10])
        expected_low = stats.ttest_ind(x - low, y, equal_var=False, alternative="greater").pvalue
        expected_high = stats.ttest_ind(x - high, y, equal_var=False, alternative="less").pvalue
        interval = stats.ttest_ind(x, y, equal_var=False).confidence_interval(1 - 2 * alpha)
    else:
        differences = [1, 0, 0, 1, 0, 1, 0, 0]
        expected_low = stats.ttest_1samp(differences, low, alternative="greater").pvalue
        expected_high = stats.ttest_1samp(differences, high, alternative="less").pvalue
        interval = stats.ttest_1samp(differences, 0).confidence_interval(1 - 2 * alpha)
    assert result["p_lower"] == pytest.approx(expected_low)
    assert result["p_upper"] == pytest.approx(expected_high)
    assert result["p_value"] == pytest.approx(max(expected_low, expected_high))
    assert result["confidence_interval"] == pytest.approx(interval)
    assert result["equivalent"] == bool(max(expected_low, expected_high) < alpha)


@pytest.mark.parametrize("direction,boundary,alternative", [("higher", -0.25, "greater"), ("lower", 0.25, "less")])
def test_noninferiority_uses_direction_specific_null_and_one_sided_bound(direction: str, boundary: float, alternative: str) -> None:
    with TestClient(create_app(), headers=_credentials(uuid4().hex)) as client:
        _upload(client)
        response = client.post(URL, json=_request(PAIRED, method="non_inferiority", alpha=0.05, direction=direction, tolerated_loss=0.25))
        assert response.status_code == 200, response.text
        result = response.json()["result"]
    oracle = stats.ttest_1samp([1, 0, 0, 1, 0, 1, 0, 0], boundary, alternative=alternative)
    interval = oracle.confidence_interval(0.95)
    assert result["null_boundary"] == boundary
    assert result["direction"] == direction
    assert result["p_value"] == pytest.approx(oracle.pvalue)
    assert result["confidence_bound"] == pytest.approx(interval.low if direction == "higher" else interval.high)
    assert result["non_inferior"] == bool(oracle.pvalue < 0.05)


def test_study_scope_is_owner_isolated_honors_exclusions_and_is_read_only() -> None:
    sid = uuid4().hex
    body = _request(GROUPED, method="cliffs_delta")
    with TestClient(create_app()) as client:
        assert client.post(URL, json=body).status_code == 401
        headers = _credentials(sid)
        assert client.post(WB + "/s01/upload", headers=headers, files={"file": ("fixed.csv", BASE_ROWS.encode(), "text/csv")}).is_success
        assert client.post(URL, headers=_credentials(sid, role="viewer"), json=body).status_code == 200
        for outsider in (_credentials(sid, subject="other"), _credentials(sid, tenant="other"), _credentials(uuid4().hex)):
            response = client.post(URL, headers=outsider, json=body)
            assert response.status_code == 400 and response.headers["cache-control"] == "no-store"
        assert client.post(WB + "/exclusions", headers=headers, json={"excluded_columns": ["cohort"]}).is_success
        blocked = client.post(URL, headers=headers, json=body)
        assert blocked.status_code == 422 and "available analysis columns" in blocked.text


def test_cookie_read_post_still_requires_csrf() -> None:
    issued = Response()
    issue_local_workbench_cookies(issued)
    with TestClient(create_app(), headers={"X-Session-ID": uuid4().hex}) as client:
        for value in issued.headers.getlist("set-cookie"):
            name, cookie = value.split(";", 1)[0].split("=", 1)
            client.cookies.set(name, cookie)
        body = _request(GROUPED, method="cliffs_delta")
        assert client.post(URL, json=body).status_code == 403
        client.headers["X-CSRF-Token"] = client.cookies.get(WORKBENCH_CSRF_COOKIE)
        _upload(client)
        assert client.post(URL, json=body).status_code == 200


@pytest.mark.parametrize("body", [
    {**_request(GROUPED, method="cliffs_delta"), "confirmed_design": False},
    {**_request(GROUPED, method="cliffs_delta"), "confirmed_design": "true"},
    _request(PAIRED, method="hedges_g"),
    _request({**PAIRED, "second_column": "after"}, method="equivalence", alpha=0.05, lower_margin=-1, upper_margin=1),
    _request({**GROUPED, "second_group": "A"}, method="cliffs_delta"),
    _request({**GROUPED, "first_group": "a"}, method="cliffs_delta"),
    _request(PAIRED, method="non_inferiority", alpha=True, tolerated_loss=1, direction="higher"),
    _request(PAIRED, method="equivalence", alpha=0.05, lower_margin=3, upper_margin=1),
])
def test_invalid_or_ambiguous_analysis_inputs_fail_closed(body: dict[str, Any]) -> None:
    with TestClient(create_app(), headers=_credentials(uuid4().hex)) as client:
        _upload(client)
        response = client.post(URL, json=body)
        assert response.status_code == 422, response.text


def test_missing_is_not_silently_trimmed_but_other_groups_are_not_the_population() -> None:
    with TestClient(create_app(), headers=_credentials(uuid4().hex)) as client:
        _upload(client, BASE_ROWS.replace("100,Other", ",Other"))
        assert client.post(URL, json=_request(GROUPED, method="cliffs_delta")).status_code == 200
        _upload(client, BASE_ROWS.replace("4,A", ",A"))
        reported = client.post(URL, json=_request(GROUPED, method="cliffs_delta"))
        assert reported.status_code == 422 and "missing measurements" in reported.text
        _upload(client, BASE_ROWS.replace("10,11", "10,"))
        reported = client.post(URL, json=_request(PAIRED, method="equivalence", alpha=0.05, lower_margin=-1, upper_margin=1))
        assert reported.status_code == 422 and "missing measurements" in reported.text


def test_analysis_keeps_exact_integer_effect_order_and_rejects_scope_and_row_ambiguity(monkeypatch: pytest.MonkeyPatch) -> None:
    sid = uuid4().hex
    frame = pd.DataFrame({"value": np.array([2**63 + 1, 2**63], dtype=np.uint64), "cohort": ["A", "B"]})
    state = workbench.get_session_state(workbench._sid(sid, _principal()))
    state["uap_df"] = frame
    body = _request(GROUPED, method="cliffs_delta")
    with TestClient(create_app(), headers=_credentials(sid)) as client:
        assert client.post(URL, json=body).json()["result"]["estimate"] == 1.0
        set_audit_only_columns(frame, ["cohort"])
        assert client.post(URL, json=body).status_code == 422
        set_audit_only_columns(frame, [])
        frame.index = [5, 5]
        assert "unique row identities" in client.post(URL, json=body).text
        frame.index = [5, 6]
        frame["cohort"] = [1, 2]
        numeric_labels = {**GROUPED, "first_group": "1", "second_group": "2"}
        assert client.post(URL, json=_request(numeric_labels, method="cliffs_delta")).json()["result"]["estimate"] == 1.0
        frame["value"] = [np.inf, 1.0]
        assert "finite real numeric" in client.post(URL, json=_request(numeric_labels, method="cliffs_delta")).text
        frame["cohort"] = [1, "1"]
        assert "homogeneous" in client.post(URL, json=body).text
        monkeypatch.setattr(mean_comparison, "MAX_STUDY_ROWS", 1)
        cap = client.post(URL, json=body)
        assert cap.status_code == 422 and "no subsampling" in cap.text


BOOTSTRAP = {"confidence": 0.90, "draws": 999, "seed": 42}
CLUSTER = {"method": "cluster_percentile", "cluster_column": "site", **BOOTSTRAP}
DIFFERENCES = np.array([-4, 9, 0, 2, 7, 7, -1, 3, -3, 4, 2, 12, 8, 3, 1])
# Interleaved, unequal cluster sizes; first-appearance order differs from lexical order.
SITES = np.array(list("ZFZZFARPQAPAPPA"))


def _paired_csv() -> str:
    rows = ["after,before,site"]
    for i, (delta, site) in enumerate(zip(DIFFERENCES, SITES, strict=True)):
        baseline = 100 * (i + 1)
        rows.append(f"{baseline + delta},{baseline},{site}")
    return "\n".join(rows)


def test_paired_bca_matches_scipy_and_keeps_large_integer_pairing() -> None:
    sid = uuid4().hex
    state = workbench.get_session_state(workbench._sid(sid, _principal()))
    baseline = np.arange(DIFFERENCES.size, dtype=np.uint64) + np.uint64(2**63)
    state["uap_df"] = pd.DataFrame({"before": baseline, "after": [int(x) + int(d) for x, d in zip(baseline, DIFFERENCES, strict=True)]})
    oracle = stats.bootstrap((DIFFERENCES,), np.mean, method="BCa", confidence_level=0.90, n_resamples=999,
                             rng=np.random.default_rng(42))
    with TestClient(create_app(), headers=_credentials(sid)) as client:
        response = client.post(URL, json=_request(PAIRED, method="bca", **BOOTSTRAP))
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "no-store"
        body = response.json()
        assert body["order"] == "first_minus_second" and body["resampling_unit"] == "matched_pair"
        assert body["method"] == "bca" and body["seed"] == 42
        assert body["sample"] == {"design": "paired", "study_rows": 15, "first_size": 15, "second_size": 15, "rows_in_other_groups": 0}
        result = body["result"]
        assert (result["lower"], result["upper"]) == pytest.approx(oracle.confidence_interval)
        assert result["estimate"] == pytest.approx(DIFFERENCES.mean())
        assert (result["units"], result["draws"], result["confidence_level"]) == (15, 999, 0.9)
        assert result["acceleration"] is not None and result["bias_correction"] is not None
        assert "p_value" not in result


def test_whole_cluster_percentile_matches_seeded_sum_over_row_count_oracle() -> None:
    labels = list(dict.fromkeys(SITES))
    counts = np.array([sum(SITES == label) for label in labels])
    totals = np.array([DIFFERENCES[SITES == label].sum() for label in labels])
    selected = np.random.default_rng(42).integers(len(labels), size=(999, len(labels)))
    weighted_means = totals[selected].sum(axis=1) / counts[selected].sum(axis=1)
    oracle = np.quantile(weighted_means, [0.05, 0.95])
    with TestClient(create_app(), headers=_credentials(uuid4().hex)) as client:
        _upload(client, _paired_csv())
        before = client.get(WB + "/state").json()
        request = _request(PAIRED, **CLUSTER)
        response = client.post(URL, json=request)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["resampling_unit"] == "cluster" and body["method"] == "cluster_percentile"
        result = body["result"]
        assert result["units"] == len(labels) == 6
        assert result["estimate"] == pytest.approx(DIFFERENCES.mean())
        assert result["estimate"] != pytest.approx(np.mean(totals / counts))
        assert (result["lower"], result["upper"]) == pytest.approx(oracle)
        assert result["quantile_levels"] == pytest.approx([0.05, 0.95])
        assert client.post(URL, json=request).json() == body
        assert client.get(WB + "/state").json() == before


@pytest.mark.parametrize("method", ["bca", "cluster_percentile"])
def test_bootstrap_rejects_constant_differences_and_unresolved_quantiles(method: str) -> None:
    analysis = (CLUSTER if method == "cluster_percentile" else {**BOOTSTRAP, "method": method})
    with TestClient(create_app(), headers=_credentials(uuid4().hex)) as client:
        # The same representable decimal at every baseline, without cancellation noise.
        _upload(client, "after,before,site\n" + "\n".join(f"0.1,0,{site}" for site in SITES))
        response = client.post(URL, json=_request(PAIRED, **analysis))
        assert response.status_code == 422 and "constant" in response.text
        _upload(client, _paired_csv())
        response = client.post(URL, json=_request(PAIRED, **{**analysis, "draws": 100, "confidence": 0.9999}))
        assert response.status_code == 422 and "Monte Carlo resolution" in response.text


@pytest.mark.parametrize("change", [
    {"confidence": 1}, {"confidence": False}, {"draws": 99}, {"draws": 5001}, {"draws": 100.5},
    {"seed": -1}, {"seed": 2**32}, {"seed": "42"}, {"cluster_column": "site"},
])
def test_bca_request_rejects_invalid_configuration(change: dict[str, Any]) -> None:
    with TestClient(create_app(), headers=_credentials(uuid4().hex)) as client:
        response = client.post(URL, json=_request(PAIRED, method="bca", **{**BOOTSTRAP, **change}))
        assert response.status_code == 422, response.text


def test_cluster_labels_are_complete_distinct_and_available() -> None:
    sid = uuid4().hex
    state = workbench.get_session_state(workbench._sid(sid, _principal()))
    frame = pd.DataFrame({"after": DIFFERENCES, "before": 0, "site": SITES})
    state["uap_df"] = frame
    with TestClient(create_app(), headers=_credentials(sid)) as client:
        for sample, analysis, message in [
            (GROUPED, CLUSTER, "same-row matched"),
            (PAIRED, {**CLUSTER, "cluster_column": "after"}, "distinct from both"),
            (PAIRED, {**CLUSTER, "cluster_column": "before"}, "distinct from both"),
        ]:
            response = client.post(URL, json=_request(sample, **analysis))
            assert response.status_code == 422 and message in response.text
        request = _request(PAIRED, **CLUSTER)
        set_audit_only_columns(frame, ["site"])
        assert "available analysis columns" in client.post(URL, json=request).text
        set_audit_only_columns(frame, [])
        for bad, message in [(None, "missing"), (" ", "blank"), (1, "homogeneous"), ("F", "at least 6")]:
            frame["site"] = np.where(SITES == "Z", bad, SITES) if bad != 1 else [1 if site == "Z" else site for site in SITES]
            response = client.post(URL, json=request)
            assert response.status_code == 422 and message in response.text
        frame["site"] = pd.factorize(SITES)[0]
        assert client.post(URL, json=request).status_code == 200
        frame.loc[0, "before"] = np.nan
        assert "missing measurements" in client.post(URL, json=request).text


def test_bootstrap_work_guards_include_jackknife_and_worst_case_clusters(monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app(), headers=_credentials(uuid4().hex)) as client:
        _upload(client, _paired_csv())
        bca = _request(PAIRED, method="bca", **BOOTSTRAP)
        cluster = _request(PAIRED, **CLUSTER)
        for payload, boundary in [(bca, 15 * 999 + 15 * 14), (cluster, 4 * 6 * 999)]:
            monkeypatch.setattr(mean_comparison, "MAX_RESAMPLED_ROWS", boundary)
            assert client.post(URL, json=payload).status_code == 200
            monkeypatch.setattr(mean_comparison, "MAX_RESAMPLED_ROWS", boundary - 1)
            response = client.post(URL, json=payload)
            assert response.status_code == 422 and "work limit" in response.text
        monkeypatch.setattr(mean_comparison, "MAX_BOOTSTRAP_ROWS", 14)
        response = client.post(URL, json=bca)
        assert response.status_code == 422 and "no subsampling" in response.text
        assert client.post(URL, json=_request(PAIRED, method="equivalence", lower_margin=-1, upper_margin=1, alpha=0.05)).status_code == 200


@pytest.mark.parametrize("first,second", [([1.7e308, 2, 3], [-1.7e308, 0, 0]), ([2**62 + 1, 2, 3], [0, 0, 0])])
def test_bootstrap_rejects_unrepresentable_paired_differences(first: list, second: list) -> None:
    sid = uuid4().hex
    workbench.get_session_state(workbench._sid(sid, _principal()))["uap_df"] = pd.DataFrame({"after": first, "before": second})
    with TestClient(create_app(), headers=_credentials(sid)) as client:
        response = client.post(URL, json=_request(PAIRED, method="bca", **BOOTSTRAP))
        assert response.status_code == 422 and "represented safely" in response.text


@pytest.mark.parametrize(("calculator", "sample", "analysis", "column"), [
    ("cliffs_delta", GROUPED, {"method": "cliffs_delta"}, "cohort"),
    ("hedges_g", GROUPED, {"method": "hedges_g"}, "value"),
    ("tost_equivalence", PAIRED, {"method": "equivalence", "alpha": 0.05, "lower_margin": -4, "upper_margin": 4}, "before"),
    ("non_inferiority_test", PAIRED, {"method": "non_inferiority", "alpha": 0.05, "direction": "higher", "tolerated_loss": 1}, "after"),
    ("bca_interval", PAIRED, {"method": "bca", **BOOTSTRAP}, "before"),
    ("cluster_bootstrap_interval", PAIRED, CLUSTER, "site"),
])
def test_no_comparison_result_if_named_input_changes_in_place_during_calculation(
    calculator: str, sample: dict[str, Any], analysis: dict[str, Any], column: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid = uuid4().hex
    original = getattr(mean_comparison, calculator)
    with TestClient(create_app(), headers=_credentials(sid)) as client:
        _upload(client, _paired_csv() if column == "site" else BASE_ROWS)
        state = workbench.get_session_state(workbench._sid(sid, _principal()))
        active = state["uap_df"]
        req = _request(sample, **analysis)
        before = client.post(URL, json=req)
        assert before.status_code == 200, before.text

        def edited(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            with study_lock(state):
                active.loc[active.index[0], column] = {"cohort": "B", "site": "Q"}.get(column, 75)
            assert state["uap_df"] is active
            return result

        monkeypatch.setattr(mean_comparison, calculator, edited)
        rejected = client.post(URL, json=req)
        assert rejected.status_code == 409 and rejected.headers["cache-control"] == "no-store", rejected.text
        assert set(rejected.json()) == {"detail"} and "changed during the comparison" in rejected.json()["detail"]
        monkeypatch.setattr(mean_comparison, calculator, original)
        current = client.post(URL, json=req)
        assert current.status_code == 200 and current.json() != before.json(), current.text


@pytest.mark.parametrize("change", ["identical-replacement", "row-identities", "object-row-identities", "unused-cell", "unselected-outcome", "other-membership"])
def test_mean_publication_checks_study_identity_and_scored_rows_but_allows_unused_edit(
    change: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid = uuid4().hex
    plan = _request(GROUPED, method="cliffs_delta")
    original = mean_comparison.cliffs_delta
    with TestClient(create_app(), headers=_credentials(sid)) as client:
        _upload(client)
        state = workbench.get_session_state(workbench._sid(sid, _principal()))
        if change == "object-row-identities":
            active = state["uap_df"]
            active.index = pd.Index([0, *(f"unit-{i}" for i in range(1, len(active)))], dtype=object)
        before = client.post(URL, json=plan)
        assert before.status_code == 200, before.text

        def edited(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            with study_lock(state):
                active = state["uap_df"]
                if change == "identical-replacement":
                    state["uap_df"] = active.copy(deep=True)
                elif change == "row-identities":
                    active.index = active.index + 100
                elif change == "object-row-identities":
                    active.index = pd.Index(["0", *active.index[1:]], dtype=object)
                elif change == "unused-cell":
                    active.loc[active.index[0], "before"] = 75
                else:
                    unselected = active.index[active["cohort"] == "Other"]
                    assert len(unselected) == 1
                    if change == "unselected-outcome":
                        active.loc[unselected, "value"] = 75
                    else:
                        active.loc[unselected, "cohort"] = "Alternate"
            return result

        monkeypatch.setattr(mean_comparison, "cliffs_delta", edited)
        actual = client.post(URL, json=plan)
        if change in {"unused-cell", "unselected-outcome"}:
            assert actual.status_code == 200 and actual.json() == before.json()
        else:
            assert actual.status_code == 409 and set(actual.json()) == {"detail"}


def test_paired_bootstrap_allows_concurrent_writer_but_withholds_old_result(monkeypatch: pytest.MonkeyPatch) -> None:
    sid = uuid4().hex
    entered, resume = Event(), Event()
    original = mean_comparison.bca_interval

    def paused(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert resume.wait(timeout=10), "calculation was not released"
        return original(*args, **kwargs)

    monkeypatch.setattr(mean_comparison, "bca_interval", paused)
    with TestClient(create_app(), headers=_credentials(sid)) as client, ThreadPoolExecutor(max_workers=2) as workers:
        _upload(client, _paired_csv())
        state = workbench.get_session_state(workbench._sid(sid, _principal()))
        request = workers.submit(client.post, URL, json=_request(PAIRED, method="bca", **BOOTSTRAP))
        try:
            assert entered.wait(timeout=10), "calculation was not reached"

            def edit() -> None:
                with study_lock(state):
                    frame = state["uap_df"]
                    frame.loc[frame.index[0], "after"] = 75

            workers.submit(edit).result(timeout=5)
        finally:
            resume.set()
        rejected = request.result(timeout=10)
        assert rejected.status_code == 409 and rejected.headers["cache-control"] == "no-store", rejected.text
        assert set(rejected.json()) == {"detail"}
