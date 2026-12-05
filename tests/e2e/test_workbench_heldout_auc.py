"""Independent numerical and provenance checks for Studio 04 AUC evidence."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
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
from omniforge.api.studios import heldout_auc
from omniforge.core.types import Principal
from omniforge.evaluation.auc_evidence import NativeAUCEvidence
from omniforge.models.baselines import LogisticBaseline
from omniforge.ui.state import (
    StudySnapshot,
    export_workspace_project_bytes,
    record_active_holdout,
    set_audit_only_columns,
    study_lock,
)

WB = "/api/workbench"
PATH = WB + "/s04/heldout-auc"
TRUTH = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype=float)
FIRST = np.array([0.2, 0.1, 0.7, 0.4, 0.7, 0.3, 0.9, 0.4])
SECOND = np.array([0.2, 0.9, 0.4, 0.2, 0.2, 0.7, 0.4, 0.7])
SWAP = {"method": "paired_swap", "alternative": "two-sided", "draws": 999, "seed": 42}
DELONG = {"method": "delong", "confidence": 0.93}


def _principal(subject: str = "researcher", tenant: str = "auc", role: str = "data_scientist") -> Principal:
    return Principal(subject=subject, tenant_id=tenant, roles=[role])


def _headers(sid: str, p: Principal | None = None) -> dict[str, str]:
    return {"Authorization": f"Bearer {jwt_manager.create_token(p or _principal())}", "X-Session-ID": sid}


def _pair(sid: str, repeats: int = 1) -> tuple[dict[str, Any], NativeAUCEvidence]:
    state = workbench.get_session_state(workbench._sid(sid, _principal()))
    truth = np.tile(TRUTH, repeats)
    frame = pd.DataFrame({"signal": np.arange(truth.size), "outcome": np.where(truth == 1, "positive", "negative")},
                         index=np.arange(3, 3 + truth.size * 2, 2)[::-1])
    state["uap_df"] = frame
    state["uap_active_X_test"], state["uap_active_y_test"] = frame[["signal"]], frame["outcome"]
    state["uap_active_model"] = model = LogisticBaseline()
    state["uap_active_model_target"] = "outcome"
    record_active_holdout(state)
    capture = NativeAUCEvidence(frame.index, NativeAUCEvidence.fingerprints(frame[["signal"]], frame["outcome"].to_numpy()), truth,
                                np.tile(FIRST, repeats), np.tile(SECOND, repeats), "positive", "reference", "internal_split")
    _bind(state, capture, model, frame)
    return state, capture


def _bind(state: dict[str, Any], capture: NativeAUCEvidence, model: LogisticBaseline, frame: pd.DataFrame) -> None:
    heldout_auc.bind_native_auc(state, capture, model=model, model_name="champion", target="outcome",
                               study=StudySnapshot.capture(state, frame))


def _plan(client: TestClient, analysis: dict[str, Any]) -> dict[str, Any]:
    scope = client.get(PATH)
    assert scope.status_code == 200 and scope.json()["status"] == "available", scope.text
    assert scope.headers["cache-control"] == "no-store"
    return {"evidence_id": scope.json()["evidence_id"], "analysis": analysis, "confirmed_design": True}


def _wins(y: np.ndarray, scores: np.ndarray) -> np.ndarray:
    a, b = scores[y == 1, None], scores[y == 0][None, :]
    return 2 * (a > b) + (a == b)


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_exact_score_swaps_match_integer_pair_enumeration(alternative: str) -> None:
    sid = uuid4().hex
    _pair(sid)
    first, second = int(_wins(TRUTH, FIRST).sum()), int(_wins(TRUTH, SECOND).sum())
    direction = {"two-sided": abs, "greater": lambda n: n, "less": lambda n: -n}[alternative]
    extreme = 0
    for bits in product([False, True], repeat=len(TRUTH)):
        a, b = np.where(bits, SECOND, FIRST), np.where(bits, FIRST, SECOND)
        delta = int((_wins(TRUTH, a) - _wins(TRUTH, b)).sum())
        extreme += direction(delta) >= direction(first - second)
    with TestClient(create_app(), headers=_headers(sid)) as client:
        response = client.post(PATH, json=_plan(client, {**SWAP, "alternative": alternative}))
        assert response.status_code == 200, response.text
        assert response.headers["cache-control"] == "no-store"
        payload = response.json()
        assert payload['seed'] is None and payload['scope']['order'] == 'first_minus_second'
        assert payload['scope']['rows'] == 8 and payload['scope']['positive_class'] == 'positive'
        assert payload['result'] == {"exact": True, "first_score": first / 32, "second_score": second / 32,
                                     "difference": (first - second) / 32, "p_value": extreme / 256, "alternative": alternative,
                                     "resampling_unit": "row", "units": 8, "permutations": 256, "extreme_permutations": extreme}


def test_monte_carlo_matches_seeded_plus_one_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    sid = uuid4().hex
    _, evidence = _pair(sid, repeats=2)
    y, a, b = evidence.truth, evidence.champion_scores, evidence.baseline_scores
    observed = abs(int((_wins(y, a) - _wins(y, b)).sum()))
    rng = np.random.default_rng(42)
    extreme = 0
    for _ in range(999):
        mask = rng.integers(0, 2, size=len(y), dtype=np.int8).astype(bool)
        delta = int((_wins(y, np.where(mask, b, a)) - _wins(y, np.where(mask, a, b))).sum())
        extreme += abs(delta) >= observed
    with TestClient(create_app(), headers=_headers(sid)) as client:
        body = _plan(client, SWAP)
        response = client.post(PATH, json=body)
        assert response.status_code == 200, response.text
        assert response.json()["seed"] == 42
        assert response.json()["result"]["p_value"] == (extreme + 1) / 1000
        assert response.json()["result"]["extreme_permutations"] == extreme
        assert not response.json()["result"]["exact"]
        assert response.json() == client.post(PATH, json=body).json()
        monkeypatch.setattr(heldout_auc, "_MAX_SORT_WORK", 2 * 999 * 16 * 4 - 1)
        limited = client.post(PATH, json=body)
        assert limited.status_code == 422 and "No held-out rows were removed" in limited.text
        assert client.post(PATH, json={**body, "analysis": DELONG}).status_code == 200


def test_delong_matches_correlated_placement_covariance_and_is_read_only() -> None:
    sid = uuid4().hex
    _pair(sid)
    a, b = _wins(TRUTH, FIRST) / 2, _wins(TRUTH, SECOND) / 2
    covariance = np.cov([a.mean(axis=0), b.mean(axis=0)], ddof=1) / 4 + np.cov([a.mean(axis=1), b.mean(axis=1)], ddof=1) / 4
    se = float(np.sqrt(np.array([1, -1]) @ covariance @ np.array([1, -1])))
    gap = a.mean() - b.mean()
    radius = stats.norm.ppf(0.965) * se
    with TestClient(create_app(), headers=_headers(sid)) as client:
        before = client.get(WB + "/state").json()
        body = _plan(client, DELONG)
        response = client.post(PATH, json=body)
        assert response.status_code == 200, response.text
        assert response.json()["result"] == {"first_auc": a.mean(), "second_auc": b.mean(), "difference": gap,
                                              "standard_error": pytest.approx(se), "p_value": pytest.approx(2 * stats.norm.sf(abs(gap / se))),
                                              "confidence_interval": pytest.approx([gap - radius, gap + radius]),
                                              "confidence_level": 0.93, "positives": 4, "negatives": 4}
        assert client.get(WB + "/state").json() == before
        assert "row_ids" not in response.text and "champion_scores" not in response.text


def test_auth_csrf_scope_and_stale_evidence_fail_closed() -> None:
    sid = uuid4().hex
    state, _ = _pair(sid)
    with TestClient(create_app()) as client:
        assert client.get(PATH).status_code == 401
        owner = _headers(sid, _principal(role="viewer"))
        scope = client.get(PATH, headers=owner).json()
        body = {"evidence_id": scope["evidence_id"], "analysis": DELONG, "confirmed_design": True}
        assert client.post(PATH, headers=owner, json=body).status_code == 200
        for outsider in (_headers(sid, _principal(subject="other")), _headers(sid, _principal(tenant="other")), _headers(uuid4().hex)):
            assert client.get(PATH, headers=outsider).json()["status"] == "unavailable"
            denial = client.post(PATH, headers=outsider, json=body)
            assert denial.status_code == 409 and denial.headers["cache-control"] == "no-store"
        issued = Response()
        issue_local_workbench_cookies(issued)
        for value in issued.headers.getlist("set-cookie"):
            name, cookie = value.split(";", 1)[0].split("=", 1)
            client.cookies.set(name, cookie)
        assert client.post(PATH, json=body).status_code == 403
        assert client.post(PATH, headers={"X-CSRF-Token": client.cookies.get(WORKBENCH_CSRF_COOKIE)}, json=body).status_code == 409
        set_audit_only_columns(state["uap_df"], ["signal"])
        assert client.get(PATH, headers=owner).json()["status"] == "unavailable"
        set_audit_only_columns(state["uap_df"], [])
        state["uap_active_y_test"] = state["uap_active_y_test"].iloc[::-1]
        assert client.post(PATH, headers=owner, json=body).status_code == 409


@pytest.mark.parametrize("change", ["model", "split", "outcome_content", "predictor_content", "new_run", "during"])
def test_holdout_stales_if_provenance_changes(change: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sid = uuid4().hex
    state, evidence = _pair(sid)
    with TestClient(create_app(), headers=_headers(sid)) as client:
        body = _plan(client, DELONG)
        if change == "model":
            state["uap_active_model"] = LogisticBaseline()
        elif change == "split":
            state["uap_split_lock"] = {"active": True}
        elif change == "outcome_content":
            state["uap_active_y_test"] = state["uap_active_y_test"].replace({"negative": "other"})
        elif change == "predictor_content":
            state["uap_active_X_test"] = state["uap_active_X_test"] + 1
        elif change == "new_run":
            record_active_holdout(state)
            _bind(state, evidence, state["uap_active_model"], state["uap_df"])
        else:
            original = heldout_auc.delong_auc_test

            def swap_model(*args: Any, **kwargs: Any) -> Any:
                result = original(*args, **kwargs)
                state["uap_active_model"] = LogisticBaseline()
                return result

            monkeypatch.setattr(heldout_auc, "delong_auc_test", swap_model)
        response = client.post(PATH, json=body)
        assert response.status_code == 409, response.text



@pytest.mark.parametrize("phase", ["before", "during"])
def test_raw_source_only_edit_never_releases_old_auc_result(phase: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sid = uuid4().hex
    state, evidence = _pair(sid)
    row_id = evidence.row_ids[0]
    frozen_y = state["uap_active_y_test"].copy(deep=True)
    state["uap_active_y_test"] = frozen_y
    original = heldout_auc.delong_auc_test

    def change_source() -> None:
        with study_lock(state):
            state["uap_df"].loc[row_id, "outcome"] = "positive"
        assert frozen_y.loc[row_id] == "negative"

    def edit_after_result(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        change_source()
        return result

    with TestClient(create_app(), headers=_headers(sid)) as client:
        body = _plan(client, DELONG)
        if phase == "before":
            change_source()
        else:
            monkeypatch.setattr(heldout_auc, "delong_auc_test", edit_after_result)
        response = client.post(PATH, json=body)
        assert response.status_code == 409 and response.headers["cache-control"] == "no-store", response.text
        assert set(response.json()) == {"detail"}
        assert client.get(PATH).json()["status"] == "unavailable"

def test_binding_rejects_same_ids_with_changed_payload_and_bad_design() -> None:
    sid = uuid4().hex
    state, evidence = _pair(sid)
    with TestClient(create_app(), headers=_headers(sid)) as client:
        body = _plan(client, DELONG)
        assert client.post(PATH, json={**body, "confirmed_design": False}).status_code == 422
        assert client.post(PATH, json={**body, "analysis": {**DELONG, "scores": [1, 0]}}).status_code == 422
        for mismatch in [replace(evidence, row_ids=evidence.row_ids[::-1]), replace(evidence, payload_fingerprints=("x", "y"))]:
            record_active_holdout(state)
            _bind(state, mismatch, state["uap_active_model"], state["uap_df"])
            assert client.get(PATH).json()["status"] == "unavailable"


@pytest.mark.parametrize("bad", [{"target_col": "other"}, {"strategy": "group"}, {"audit_report": None},
                                 {"audit_report": {"passed": True, "exact_duplicate_leak_count": 1}}])
def test_split_lock_binding_requires_audited_independent_partition_for_the_same_outcome(bad: dict[str, Any]) -> None:
    sid = uuid4().hex
    state, evidence = _pair(sid)
    record_active_holdout(state)
    state["uap_split_lock"] = {"active": True, "strategy": "stratified", "target_col": "outcome",
                              "audit_report": {"passed": True, "exact_duplicate_leak_count": 0}, **bad}
    _bind(state, replace(evidence, source="split_lock"), state["uap_active_model"], state["uap_df"])
    with TestClient(create_app(), headers=_headers(sid)) as client:
        assert client.get(PATH).json()["status"] == "unavailable"


@pytest.mark.parametrize("strategy", [None, "stratified", "time_series"])
def test_real_native_training_publishes_only_supported_test_evidence(strategy: str | None) -> None:
    sid = uuid4().hex
    rng = np.random.default_rng(67)
    n = 126
    x, z = rng.normal(size=(2, n))
    y = np.where(x * z + rng.normal(size=n) * 0.45 > 0, "case", "control")
    frame = pd.DataFrame({"reading": x, "load": z, "outcome": y})
    state = workbench.get_session_state(workbench._sid(sid, _principal()))
    with TestClient(create_app(), headers=_headers(sid)) as client:
        upload = client.post(WB + "/s01/upload", files={"file": ("auc-study.csv", frame.to_csv(index=False).encode(), "text/csv")})
        assert upload.is_success, upload.text
        if strategy:
            lock = client.post(WB + "/split-lock", json={"strategy": strategy, "target_col": "outcome"})
            assert lock.is_success, lock.text
        train = client.post(WB + "/s06/automl", json={"target": "outcome", "time_budget_seconds": 10})
        assert train.is_success, train.text
        assert "auc_holdout" not in train.text and "champion_scores" not in train.text
        scope = client.get(PATH).json()
        if strategy == "time_series":
            assert scope["status"] == "unavailable"
            assert state["uap_automl"].auc_holdout is None
            return
        assert scope["status"] == "available", scope
        assert scope["source"] == ("split_lock" if strategy else "internal_split")
        assert scope["second_model"] == "Baseline_L1LogisticRegression"
        capture = state["_uap_native_auc_holdout"].capture
        assert state["uap_automl"].auc_holdout is None
        _, manifest = export_workspace_project_bytes(state)
        assert "_uap_native_auc_holdout" not in manifest.saved_keys
        assert capture.row_ids.equals(state["uap_active_X_test"].index)
        assert capture.row_ids.equals(state["uap_active_y_test"].index)
        assert scope["rows"] == train.json()["metadata"]["evaluation"]["n_test"]
        np.testing.assert_array_equal(capture.truth, state["uap_active_y_test"].eq(scope["positive_class"]))
        with pytest.raises(ValueError):
            capture.champion_scores.flags.writeable = True
        response = client.post(PATH, json=_plan(client, SWAP))
        assert response.status_code == 200, response.text
        result = response.json()["result"]
        assert result["first_score"] == pytest.approx(_wins(capture.truth, capture.champion_scores).mean() / 2)
        assert result["second_score"] == pytest.approx(_wins(capture.truth, capture.baseline_scores).mean() / 2)
        if strategy == "stratified":
            assert client.delete(WB + "/split-lock").is_success
            assert client.get(PATH).json()["status"] == "unavailable"
