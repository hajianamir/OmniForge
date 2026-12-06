"""Actual Workbench auth, storage, and statistical integration for Phase 1."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from math import log
from pathlib import Path
from sqlite3 import connect
from threading import Event
from uuid import UUID, uuid4

import pytest
from fastapi import Response
from fastapi.testclient import TestClient

from omniforge.api.auth import WORKBENCH_CSRF_COOKIE, issue_local_workbench_cookies, jwt_manager
from omniforge.api.main import create_app
from omniforge.api.studios import experiments as experiments_api
from omniforge.config.settings import get_settings
from omniforge.core.types import Principal
from omniforge.evaluation.bayesian_experiment import BayesianABResult, bayesian_ab_test
from omniforge.experiments import ExperimentDesign, ExperimentLedger

URL = "/api/workbench/s04/experiments"
DESIGN = {"experiment_id": "study-alpha", "allocations": [{"arm": "control", "weight": 1}, {"arm": "variant", "weight": 1}]}
KEY = hashlib.sha256(b"isolated workbench integration fixture").hexdigest()


def _auth(subject: str = "owner", tenant: str = "test-tenant", role: str = "data_scientist") -> dict[str, str]:
    token = jwt_manager.create_token(Principal(subject=subject, tenant_id=tenant, roles=[role]))
    return {"Authorization": f"Bearer {token}", "X-Session-ID": "same-session"}


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("OMNIFORGE_PATHS__WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setenv("OMNIFORGE_EXPERIMENT_ASSIGNMENT_KEY", KEY)
    get_settings.cache_clear()
    try:
        yield tmp_path
    finally:
        get_settings.cache_clear()


def test_registration_is_owner_scoped_restart_safe_and_read_only_on_misses(workspace: Path) -> None:
    outsider = [_auth(subject="coworker", role="admin"), _auth(tenant="different-tenant", role="platform_admin")]
    with TestClient(create_app()) as client:
        assert client.get(URL).status_code == 401
        assert client.post(URL, json=DESIGN).status_code == 401
        assert client.get(URL, headers=_auth(role="viewer")).json() == {"experiments": [], "next_after": None}
        assert client.post(URL, json=DESIGN, headers=_auth(role="viewer")).status_code == 403
        assert client.get(f"{URL}/study-alpha", headers=_auth()).status_code == 404
        assert not (workspace / "workbench_experiments").exists()
        assert client.post(URL, json=DESIGN, headers=_auth()).json() == DESIGN
        assert client.post(URL, json=DESIGN, headers=_auth()).json() == DESIGN
        changed = {**DESIGN, "allocations": DESIGN["allocations"][::-1]}
        assert client.post(URL, json=changed, headers=_auth()).status_code == 409
        assert client.post(URL, json={**DESIGN, "experiment_id": "study-beta"}, headers=_auth()).status_code == 200
        page = client.get(URL, headers=_auth(), params={"limit": 1})
        assert page.headers["cache-control"] == "no-store"
        assert page.json() == {"experiments": [DESIGN], "next_after": "study-alpha"}
        assert client.get(URL, headers=_auth(), params={"limit": 1, "after": "study-alpha"}).json()["next_after"] is None
        before = set(workspace.rglob("ledger.sqlite3"))
        assert len(before) == 1
        for headers in outsider:
            assert client.get(URL, headers=headers).json()["experiments"] == []
            miss = client.get(f"{URL}/study-alpha", headers=headers)
            assert miss.status_code == 404 and miss.headers["cache-control"] == "no-store"
            assert client.post(f"{URL}/study-alpha/assignment", json={"unit_ref": str(uuid4())}, headers=headers).status_code == 404
        assert set(workspace.rglob("ledger.sqlite3")) == before
    with TestClient(create_app()) as fresh:
        found = fresh.get(f"{URL}/study-alpha", headers={**_auth(role="viewer"), "X-Session-ID": "different-session"})
        assert found.json()["design"] == DESIGN
        assert found.json()["sample_ratio"] == {
            "status": "insufficient", "assigned": 0, "expected_counts": [0., 0.], "p_value": None,
        }


def test_workbench_assignment_outcome_srm_and_posterior_share_one_registered_ledger(workspace: Path) -> None:
    path = f"{URL}/study-alpha"
    headers = _auth()
    with TestClient(create_app(), headers=headers) as client:
        assert client.post(URL, json=DESIGN).status_code == 200
        assert client.post(path + "/bayesian", json={}).status_code == 409
        addresses = {"control": [], "variant": []}
        for i in range(24):
            unit = str(UUID(int=i + 1, version=4))
            response = client.post(path + "/assignment", json={"unit_ref": unit})
            assert response.status_code == 200, response.text
            event = response.json()
            assert set(event) == {"sequence", "arm", "kind", "event_time", "value"}
            assert client.post(path + "/assignment", json={"unit_ref": unit}).json() == event
            addresses[event["arm"]].append(unit)
        assert all(addresses.values())
        missing = client.get(path).json()
        assert sum(a["observed"] for a in missing["arms"]) == 0
        assert missing["sample_ratio"]["assigned"] == 24
        assert missing["sample_ratio"]["status"] == "evaluated"
        assert client.post(path + "/outcome", json={"unit_ref": str(uuid4()), "value": 1}).status_code == 409
        for arm, units in addresses.items():
            value = int(arm == "variant")
            for unit in units:
                body = {"unit_ref": unit, "value": value}
                response = client.post(path + "/outcome", json=body)
                assert response.status_code == 200, response.text
                assert client.post(path + "/outcome", json=body).json() == response.json()
                assert client.post(path + "/outcome", json={**body, "value": 1 - value}).status_code == 409
        result = client.post(path + "/bayesian", json={"practical_margin": 0.05})
        assert result.status_code == 200, result.text
        n0, n1 = map(lambda arm: len(addresses[arm]), ("control", "variant"))
        oracle = bayesian_ab_test(0, n0, n1, n1, practical_margin=0.05)
        assert result.json()["observed"] == [n0, n1]
        assert result.json()["result"]["probability_second_wins"] == pytest.approx(oracle.probability_second_wins)
    data = next(workspace.rglob("ledger.sqlite3")).read_bytes()
    assert KEY.encode() not in data
    assert all(unit.encode() not in data for units in addresses.values() for unit in units)
    with TestClient(create_app(), headers=headers) as client:
        assert client.get(path).json()["sample_ratio"]["assigned"] == 24


def test_workbench_cookie_csrf_and_sanitized_inputs(workspace: Path) -> None:
    issued = Response()
    issue_local_workbench_cookies(issued)
    with TestClient(create_app()) as client:
        for value in issued.headers.getlist("set-cookie"):
            key, cookie = value.split(";", 1)[0].split("=", 1)
            client.cookies.set(key, cookie)
        assert client.post(URL, json=DESIGN).status_code == 403
        csrf = {"X-CSRF-Token": client.cookies.get(WORKBENCH_CSRF_COOKIE)}
        assert client.post(URL, json=DESIGN, headers=csrf).status_code == 200
        invalid = client.post(f"{URL}/study-alpha/assignment", headers=csrf, json={"unit_ref": "do-not-echo@email.test"})
        assert invalid.status_code == 422 and "do-not-echo" not in invalid.text
        assert invalid.headers["cache-control"] == "no-store"
        changed = {**DESIGN, "allocations": [{"arm": "control", "weight": True}, {"arm": "variant", "weight": 2}]}
        assert client.post(URL, json=changed, headers=csrf).status_code == 422
        assert client.post(URL, json={**DESIGN, "subject": "other"}, headers=csrf).status_code == 422


def test_production_key_is_required_and_rotation_reads_fail_closed(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with TestClient(create_app(), headers=_auth()) as client:
        monkeypatch.setenv("OMNIFORGE_ENVIRONMENT", "production")
        monkeypatch.delenv("OMNIFORGE_EXPERIMENT_ASSIGNMENT_KEY")
        assert client.post(URL, json=DESIGN).status_code == 503
        assert not (workspace / "workbench_experiments").exists()
        monkeypatch.setenv("OMNIFORGE_EXPERIMENT_ASSIGNMENT_KEY", KEY)
        assert client.post(URL, json=DESIGN).status_code == 200
        monkeypatch.setenv("OMNIFORGE_EXPERIMENT_ASSIGNMENT_KEY", hashlib.sha256(b"rotated fixture").hexdigest())
        assert client.get(f"{URL}/study-alpha").status_code == 503
        assert client.post(f"{URL}/study-alpha/assignment", json={"unit_ref": str(uuid4())}).status_code == 503


def test_existing_sdk_ledger_is_migrated_without_overwriting_assignments(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    design = ExperimentDesign("study-alpha", (("a", 2), ("b", 1)))
    sdk_key = hashlib.sha256(KEY.encode()).digest()
    original = ExperimentLedger(path, design, key=sdk_key)
    event = original.assign("historical-unit")
    with closing(connect(path)) as db:
        # The prior SDK stored fingerprints and events but no catalog table.
        db.execute("DROP TABLE experiment_catalog")
    assert ExperimentLedger.get_design(path, design.experiment_id) is None
    assert ExperimentLedger.list_designs(path) == ()
    migrated = ExperimentLedger(path, design, key=sdk_key)
    assert migrated.assign("historical-unit") == event
    assert ExperimentLedger.get_design(path, design.experiment_id) == design
    assert ExperimentLedger.list_designs(path) == (design,)
    assert ExperimentLedger(path, design, key=sdk_key, create=False).events() == (event,)


def test_concurrent_retries_commit_exactly_one_design_assignment_and_outcome(workspace: Path) -> None:
    path = f"{URL}/study-alpha"
    ref = str(uuid4())
    with TestClient(create_app(), headers=_auth()) as client, ThreadPoolExecutor(max_workers=8) as pool:
        def post_many(url: str, json: dict) -> list[dict]:
            responses = list(pool.map(lambda _: client.post(url, json=json), range(12)))
            assert all(response.status_code == 200 for response in responses), [r.text for r in responses]
            values = [response.json() for response in responses]
            assert all(value == values[0] for value in values)
            return values

        post_many(URL, DESIGN)
        assignment = post_many(path + "/assignment", {"unit_ref": ref})[0]
        outcome = post_many(path + "/outcome", {"unit_ref": ref, "value": 1})[0]
        assert outcome["sequence"] == assignment["sequence"] + 1
        arms = client.get(path).json()["arms"]
        assert sum(a["assigned"] for a in arms) == sum(a["observed"] for a in arms) == 1


def test_corrupt_registered_storage_fails_closed_without_replacing_it(workspace: Path) -> None:
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.post(URL, json=DESIGN).status_code == 200
        stored = next(workspace.rglob("ledger.sqlite3"))
        stored.write_bytes(b"invalid SQLite file")
        for response in (client.get(URL), client.get(f"{URL}/study-alpha"), client.post(URL, json=DESIGN)):
            assert response.status_code == 503, response.text
            assert response.headers["cache-control"] == "no-store"
            assert str(stored) not in response.text
        assert stored.read_bytes() == b"invalid SQLite file"


MONITORING = {"arm": "control", "method": "confidence_sequence", "max_trials": 2, "alpha": 0.05}


def _enroll_arms(client: TestClient, path: str, *, target: int, seed_offset: int = 800) -> dict[str, list[str]]:
    units: dict[str, list[str]] = {"control": [], "variant": []}
    for i in range(128):
        ref = str(UUID(int=i + seed_offset, version=4))
        response = client.post(path + "/assignment", json={"unit_ref": ref})
        assert response.status_code == 200, response.text
        units[response.json()["arm"]].append(ref)
        if len(units["control"]) >= target and units["variant"]:
            return units
    pytest.fail("Deterministic fixture did not enroll enough units in each arm.")


def _record(client: TestClient, path: str, ref: str, value: int) -> None:
    response = client.post(path + "/outcome", json={"unit_ref": ref, "value": value})
    assert response.status_code == 200, response.text


def test_sequential_confidence_uses_one_contiguous_capped_arm_prefix(workspace: Path) -> None:
    path = f"{URL}/study-alpha"
    endpoint = path + "/monitoring"
    body = {**DESIGN, "monitoring": MONITORING}
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.get(endpoint).status_code == 404
        assert client.post(URL, json=body).json() == DESIGN
        initial = client.get(endpoint)
        assert initial.headers["cache-control"] == "no-store"
        assert initial.json() == {
            "method": "confidence_sequence", "arm": "control", "alpha": 0.05, "max_trials": 2,
            "prefix_state": "accepting", "prefix_trials": 0,
            "result": {"trials": 0, "successes": 0, "lower": 0.0, "upper": 1.0, "confidence_level": 0.95},
        }
        units = _enroll_arms(client, path, target=3)
        first, second, beyond, *_ = units["control"]
        _record(client, path, units["variant"][0], 0)
        _record(client, path, second, 1)
        _record(client, path, beyond, 0)
        blocked = client.get(endpoint).json()
        assert blocked["prefix_state"] == "blocked_by_missing_outcome" and blocked["prefix_trials"] == 0
        _record(client, path, first, 1)
        final = client.get(endpoint).json()
        assert final["prefix_state"] == "trial_limit_reached" and final["prefix_trials"] == 2
        assert final["result"]["trials"] == final["result"]["successes"] == 2
        # With two successes the Jeffreys mixture mass is E[p²] = 3/8.
        # Inverting (3/8)/p² = 1/alpha gives the upper-tail-only interval.
        assert final["result"]["lower"] == pytest.approx((0.05 * 3 / 8) ** 0.5, rel=1e-14)
        assert final["result"]["upper"] == 1.0
        assert all(ref not in client.get(endpoint).text for arm_refs in units.values() for ref in arm_refs)
        assert client.post(URL, json=body).status_code == 200
        assert client.post(URL, json=DESIGN).status_code == 409
        assert client.post(URL, json={**body, "monitoring": {**MONITORING, "alpha": 0.1}}).status_code == 409
    with TestClient(create_app()) as fresh:
        assert fresh.get(endpoint, headers=_auth(role="viewer")).json() == final
        assert fresh.get(endpoint).status_code == 401
        for headers in (_auth(subject="other"), _auth(tenant="other")):
            assert fresh.get(endpoint, headers=headers).status_code == 404


def test_sprt_first_crossing_replays_assignment_order_despite_late_and_contrary_outcomes(workspace: Path) -> None:
    path = f"{URL}/study-alpha"
    endpoint = path + "/monitoring"
    plan = {**MONITORING, "method": "sprt", "max_trials": 8, "alpha": 0.2, "beta": 0.2,
            "null_probability": 0.2, "alternative_probability": 0.8}
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.post(URL, json={**DESIGN, "monitoring": plan}).status_code == 200
        units = _enroll_arms(client, path, target=8)["control"]
        # Arrival order would cross the opposite boundary before success arrives.
        for ref in units[2:8]:
            _record(client, path, ref, 0)
        _record(client, path, units[1], 1)
        waiting = client.get(endpoint).json()
        assert waiting["prefix_trials"] == 0 and waiting["result"]["status"] == "continue"
        _record(client, path, units[0], 1)
        report = client.get(endpoint).json()
        assert report["prefix_trials"] == 8 and report["prefix_state"] == "trial_limit_reached"
        assert report["result"]["status"] == "reject_null"
        assert report["result"]["trials"] == report["result"]["successes"] == 2
        assert report["result"]["log_likelihood_ratio"] == pytest.approx(2 * log(4))
        assert report["result"]["upper_boundary"] == pytest.approx(log(5))
        assert report["result"]["lower_boundary"] == pytest.approx(log(0.2))
        assert client.get(endpoint).json() == report


@pytest.mark.parametrize("options", [
    {**MONITORING, "arm": "unknown"}, {**MONITORING, "max_trials": 100001}, {**MONITORING, "max_trials": True},
    {**MONITORING, "alpha": "0.05"}, {**MONITORING, "alpha": True}, {**MONITORING, "beta": 0.2},
    {**MONITORING, "method": "sprt", "beta": 0.2, "null_probability": 0.6, "alternative_probability": 0.6},
    {**MONITORING, "method": "sprt", "beta": 0.2, "null_probability": 0, "alternative_probability": 0.6},
])
def test_invalid_monitoring_config_fails_before_storage(workspace: Path, options: dict) -> None:
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.post(URL, json={**DESIGN, "monitoring": options}).status_code == 422
        assert not (workspace / "workbench_experiments").exists()


def test_legacy_workbench_ledger_stays_readable_without_retroactive_monitoring(workspace: Path) -> None:
    path = f"{URL}/study-alpha"
    endpoint = path + "/monitoring"
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.post(URL, json=DESIGN).status_code == 200
        stored = next(workspace.rglob("ledger.sqlite3"))
        with closing(connect(stored)) as db:
            db.execute("DROP TABLE experiment_monitoring")
            db.execute("DROP INDEX experiment_arm_assignments")
        baseline = stored.read_bytes()
        assert client.get(endpoint).json() == {"method": "not_configured"}
        assert stored.read_bytes() == baseline
        # No retroactive registration even with no assignments yet.
        assert client.post(URL, json={**DESIGN, "monitoring": MONITORING}).status_code == 409
        ref = str(uuid4())
        assert client.post(path + "/assignment", json={"unit_ref": ref}).status_code == 200
        assert client.get(endpoint).json() == {"method": "not_configured"}


def test_racing_different_monitoring_registrations_cannot_replace_the_winner(workspace: Path) -> None:
    endpoint = f"{URL}/study-alpha/monitoring"
    configs = [{**MONITORING, "alpha": x} for x in (0.05, 0.1)]
    with TestClient(create_app(), headers=_auth()) as client, ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda plan: client.post(URL, json={**DESIGN, "monitoring": plan}), configs))
        assert sorted(r.status_code for r in results) == [200, 409]
        winner = configs[0 if results[0].is_success else 1]
        assert client.get(endpoint).json()["alpha"] == winner["alpha"]
        assert client.post(URL, json={**DESIGN, "monitoring": winner}).status_code == 200


def _cuped_body(target: int = 12) -> dict:
    return {**DESIGN, "cuped": {
        "covariate_name": "prior visits", "closed_at": "2024-01-01T00:00:00Z",
        "target_assignments": target, "confidence": 0.9, "confirmed_history": True,
        "historical": [{"unit_ref": str(uuid4()), "covariate": x, "outcome": y}
                       for x, y in [(-2, 0), (-1, 1), (0, 0), (2, 1), (4, 1)]],
    }}


def _routed_units(design: ExperimentDesign, counts: tuple[int, int]) -> list[str]:
    from omniforge.api.studios.experiments import _assignment_key, _scope
    from omniforge.experiments import assign_arm

    _, identity = _scope(Principal(subject="owner", tenant_id="test-tenant", roles=["data_scientist"]))
    key = _assignment_key(identity)
    units: dict[str, list[str]] = {arm: [] for arm, _ in design.allocations}
    limits = dict(zip(units, counts, strict=True))
    for ref in (str(UUID(int=i, version=4)) for i in range(1000)):
        arm = assign_arm(design, key, ref)
        if len(units[arm]) < limits[arm]:
            units[arm].append(ref)
        if sum(map(len, units.values())) == sum(counts):
            return [unit for group in units.values() for unit in group]
    raise AssertionError("fixture routing did not reach required allocation")


def test_fixed_cuped_provenance_and_independent_welch_oracle(workspace: Path) -> None:
    import numpy as np
    from scipy.stats import linregress, ttest_ind

    request = _cuped_body()
    path = f"{URL}/study-alpha"
    report_path = f"{path}/cuped"
    design = ExperimentDesign("study-alpha", (("control", 1), ("variant", 1)))
    refs = _routed_units(design, (7, 5))
    history = request["cuped"]["historical"]
    inputs = [0, -1, 2, 1.5, 4, 4.5, 0.5, -3, -1.5, 1, 1, 0]
    values = [1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1]
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.post(URL, json=request).json() == DESIGN
        request["cuped"]["historical"] = list(reversed(history))
        request["cuped"]["closed_at"] = "2023-12-31T19:00:00-05:00"
        assert client.post(URL, json=request).status_code == 200
        assert client.post(URL, json=DESIGN).status_code == 409
        for altered in ({"confidence": 0.95}, {"target_assignments": 13}, {"covariate_name": "different"},
                        {"historical": [{**history[0], "unit_ref": str(uuid4())}, *history[1:]]}):
            assert client.post(URL, json={**request, "cuped": {**request["cuped"], **altered}}).status_code == 409
        historic_ref = history[0]["unit_ref"].upper()
        for route, payload in [("cuped/covariate", {"unit_ref": historic_ref, "value": 3}),
                               ("assignment", {"unit_ref": historic_ref})]:
            assert client.post(f"{path}/{route}", json=payload).status_code == 409
        for actor in [_auth(subject="other", role="admin"), _auth(tenant="elsewhere", role="platform_admin")]:
            assert client.get(report_path, headers=actor).status_code == 404
            assert client.post(f"{report_path}/covariate", headers=actor, json={"unit_ref": refs[0], "value": 1}).status_code == 404
        viewer = _auth(role="viewer")
        assert client.get(report_path, headers=viewer).status_code == 200
        assert client.post(f"{report_path}/covariate", headers=viewer, json={"unit_ref": refs[0], "value": 1}).status_code == 403
        assert client.get(f"{path}/monitoring").json() == {"method": "not_configured"}
        assert client.post(f"{path}/assignment", json={"unit_ref": refs[0]}).status_code == 409
        for bad in [True, "1", None, 1_000_001]:
            r = client.post(f"{report_path}/covariate", json={"unit_ref": refs[0], "value": bad})
            assert r.status_code == 422 and refs[0] not in r.text
        assert client.post(f"{report_path}/covariate", json={"unit_ref": refs[0], "value": 1, "captured_at": "2024-01-01T00:00:00Z"}).status_code == 422
        for i, (ref, covariate, value) in enumerate(zip(refs, inputs, values, strict=True)):
            receipt = client.post(f"{report_path}/covariate", json={"unit_ref": ref, "value": covariate})
            assert receipt.status_code == 200 and receipt.headers["cache-control"] == "no-store"
            assert set(receipt.json()) == {"captured_at"}
            assigned = client.post(f"{path}/assignment", json={"unit_ref": ref.upper()})
            assert assigned.status_code == 200 and assigned.json()["event_time"] > receipt.json()["captured_at"]
            if i != 0:
                assert client.post(f"{path}/outcome", json={"unit_ref": ref, "value": value}).status_code == 200
            current = client.get(report_path)
            assert current.headers["cache-control"] == "no-store"
            assert current.json()["result"] is None
            assert current.json()["status"] == ("enrolling" if i < 11 else "awaiting_outcomes")
            assert client.post(f"{path}/bayesian", json={}).status_code == 409
            summary = client.get(path).json()
            assert all(arm["successes"] is None for arm in summary["arms"])
            assert summary["sample_ratio"]["status"] == "awaiting_cuped_horizon"
            assert client.post(f"{report_path}/covariate", json={"unit_ref": ref, "value": covariate}).json() == receipt.json()
            assert client.post(f"{report_path}/covariate", json={"unit_ref": ref, "value": covariate + 1}).status_code == 409
        assert client.post(f"{report_path}/covariate", json={"unit_ref": str(uuid4()), "value": 2}).status_code == 409
        assert client.post(f"{path}/assignment", json={"unit_ref": refs[-1]}).status_code == 200
        assert client.post(f"{path}/outcome", json={"unit_ref": refs[0], "value": values[0]}).status_code == 200
        reply = client.get(report_path)
        data = reply.json()
        assert data["status"] == "evaluated"
        assert not any(ref in reply.text for ref in [*refs, *(row["unit_ref"] for row in history)])
        assert not {"history_digest", "reference_tokens", "rows"} & data.keys()
        hx = [row["covariate"] for row in history]
        fit = linregress(hx, [row["outcome"] for row in history])
        assert data["coefficient"] == pytest.approx(fit.slope)
        assert data["center"] == pytest.approx(np.mean(hx))
        adjusted = np.array(values) - fit.slope * (np.array(inputs) - np.mean(hx))
        result = ttest_ind(adjusted[:7], adjusted[7:], equal_var=False)
        contrast = data["result"]
        assert (contrast["first_arm"], contrast["second_arm"]) == ("control", "variant")
        assert contrast["raw_difference"] == pytest.approx(np.mean(values[:7]) - np.mean(values[7:]))
        assert contrast["adjusted_difference"] == pytest.approx(adjusted[:7].mean() - adjusted[7:].mean())
        assert contrast["degrees_of_freedom"] == pytest.approx(result.df)
        assert contrast["confidence_interval"] == pytest.approx(result.confidence_interval(confidence_level=0.9))
        assert contrast["p_value"] == pytest.approx(result.pvalue)
        assert client.post(f"{path}/bayesian", json={}).status_code == 200
    db = next(workspace.rglob("ledger.sqlite3"))
    with closing(connect(db)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert len(conn.execute("SELECT unit_token FROM experiment_cuped_history").fetchall()) == len(history)
        assert all(address.encode() not in db.read_bytes() for address in [*refs, *(r["unit_ref"] for r in history)])
    with TestClient(create_app(), headers=_auth()) as restarted:
        assert restarted.get(report_path).json() == data


@pytest.mark.parametrize("case", ["future", "numeric-cutoff", "string-timestamp", "missing-zone", "false-attestation", "string-attestation",
                                  "duplicate", "constant", "bad-binary", "small-horizon", "large-horizon", "confidence",
                                  "combined-monitoring", "three-arms", "overflow-utc", "unknown-field", "too-many-history"])
def test_invalid_cuped_registration_is_atomic(workspace: Path, case: str) -> None:
    body = _cuped_body()
    plan = body["cuped"]
    match case:
        case "future":
            plan["closed_at"] = "2099-01-01T00:00:00Z"
        case "numeric-cutoff":
            plan["closed_at"] = 1700000000
        case "string-timestamp":
            plan["closed_at"] = "1700000000"
        case "missing-zone":
            plan["closed_at"] = "2024-01-01T00:00:00"
        case "false-attestation":
            plan["confirmed_history"] = False
        case "string-attestation":
            plan["confirmed_history"] = "true"
        case "duplicate":
            plan["historical"][1]["unit_ref"] = plan["historical"][0]["unit_ref"].upper()
        case "constant":
            for pair in plan["historical"]:
                pair["covariate"] = 0
        case "bad-binary":
            plan["historical"][0]["outcome"] = True
        case "small-horizon":
            plan["target_assignments"] = 3
        case "large-horizon":
            plan["target_assignments"] = 10001
        case "confidence":
            plan["confidence"] = 1
        case "combined-monitoring":
            body["monitoring"] = {"method": "confidence_sequence", "arm": "control", "max_trials": 10}
        case "three-arms":
            body["allocations"] = [*DESIGN["allocations"], {"arm": "third", "weight": 1}]
        case "overflow-utc":
            plan["closed_at"] = "0001-01-01T00:00:00+01:00"
        case "unknown-field":
            plan["historical"][0]["captured_at"] = "2023-01-01T00:00:00Z"
        case "too-many-history":
            plan["historical"] *= 401
    path = f"{URL}/study-alpha"
    with TestClient(create_app(), headers=_auth()) as client:
        bad = client.post(URL, json=body)
        assert bad.status_code == 422, bad.text
        assert all(row["unit_ref"] not in bad.text for row in plan["historical"])
        assert client.get(path).status_code == 404
        assert client.post(URL, json=DESIGN).status_code == 200
        assert client.get(f"{path}/cuped").json() == {"status": "not_configured"}
        assert client.post(f"{path}/cuped/covariate", json={"unit_ref": str(uuid4()), "value": 0}).status_code == 409
        assert client.post(URL, json=_cuped_body()).status_code == 409


@pytest.mark.parametrize(("allocation", "status"), [((3, 1), "insufficient_arm_size"), ((2, 2), "unavailable_precision")])
def test_cuped_terminal_unavailable_is_not_a_null_result(workspace: Path, allocation: tuple[int, int], status: str) -> None:
    refs = _routed_units(ExperimentDesign("study-alpha", (("control", 1), ("variant", 1))), allocation)
    path = f"{URL}/study-alpha"
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.post(URL, json=_cuped_body(4)).status_code == 200
        for ref in refs:
            assert client.post(f"{path}/cuped/covariate", json={"unit_ref": ref, "value": 1}).status_code == 200
            assert client.post(f"{path}/assignment", json={"unit_ref": ref}).status_code == 200
            assert client.post(f"{path}/outcome", json={"unit_ref": ref, "value": 0}).status_code == 200
        response = client.get(f"{path}/cuped").json()
        assert (response["status"], response["result"]) == (status, None)


def test_cookie_csrf_on_cuped_covariate(workspace: Path) -> None:
    issued = Response()
    issue_local_workbench_cookies(issued)
    with TestClient(create_app()) as client:
        for value in issued.headers.getlist("set-cookie"):
            key, cookie = value.split(";", 1)[0].split("=", 1)
            client.cookies.set(key, cookie)
        csrf = {"X-CSRF-Token": client.cookies.get(WORKBENCH_CSRF_COOKIE)}
        assert client.post(URL, headers=csrf, json=_cuped_body()).status_code == 200
        path = f"{URL}/study-alpha/cuped"
        payload = {"unit_ref": str(uuid4()), "value": 0}
        assert client.get(path).status_code == 200
        assert client.post(f"{path}/covariate", json=payload).status_code == 403
        assert client.post(f"{path}/covariate", headers=csrf, json=payload).status_code == 200


@pytest.mark.skipif(os.name != "posix", reason="POSIX recovery baseline")
def test_isolated_recovery_preserves_keyed_experiments_and_does_not_reassign(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.experiment_ledger_recovery import RecoveryError, transfer_ledger, verify_ledger_snapshot

    first = f"{URL}/study-alpha"
    second = f"{URL}/sequential-recovery"
    monitor = {**DESIGN, "experiment_id": "sequential-recovery", "monitoring": {
        "method": "confidence_sequence", "arm": "control", "max_trials": 32, "alpha": 0.05,
    }}
    design = ExperimentDesign("study-alpha", (("control", 1), ("variant", 1)))
    refs = _routed_units(design, (2, 2))
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.post(URL, json=_cuped_body(4)).status_code == 200
        assert client.post(URL, json=monitor).status_code == 200
        for index, ref in enumerate(refs):
            receipt = client.post(f"{first}/cuped/covariate", json={"unit_ref": ref, "value": index})
            assigned = client.post(f"{first}/assignment", json={"unit_ref": ref})
            assert receipt.status_code == assigned.status_code == 200
            if index < len(refs) - 1:
                outcome = client.post(f"{first}/outcome", json={"unit_ref": ref, "value": index % 2})
                assert outcome.status_code == 200
        assignment = assigned.json()
        monitor_unit = _routed_units(ExperimentDesign("sequential-recovery", design.allocations), (1, 0))[0]
        assert client.post(f"{second}/assignment", json={"unit_ref": monitor_unit}).json()["arm"] == "control"
        assert client.post(f"{second}/outcome", json={"unit_ref": monitor_unit, "value": 1}).status_code == 200
        cuped_before = client.get(f"{first}/cuped").json()
        seq_before = client.get(f"{second}/monitoring").json()
        assert cuped_before["status"] == "awaiting_outcomes" and seq_before["prefix_trials"] == 1
    original = next(workspace.rglob("ledger.sqlite3"))
    archive = workspace / "archive"
    offline = workspace / "isolated-restore"
    relative = original.relative_to(workspace)
    final = offline / relative
    for directory in (archive, offline, final.parent.parent, final.parent):
        directory.mkdir(mode=0o700)
    snapshot = archive / "snapshot.sqlite3"
    transfer_ledger("backup", original, snapshot)
    digest = verify_ledger_snapshot(snapshot, check_receipts=True)
    transfer_ledger("restore", snapshot, final, expected_sha256=digest, check_receipts=True)
    offline_hash = hashlib.sha256(final.read_bytes()).hexdigest()
    with monkeypatch.context() as env:
        env.setenv("OMNIFORGE_PATHS__WORKSPACE_DIR", str(offline))
        get_settings.cache_clear()
        try:
            with TestClient(create_app(), headers=_auth()) as client:
                assert client.get(first, headers=_auth(subject="not-owner", role="admin")).status_code == 404
                assert client.get(first, headers=_auth(tenant="another-tenant", role="platform_admin")).status_code == 404
                env.setenv("OMNIFORGE_EXPERIMENT_ASSIGNMENT_KEY", "f" * 64)
                assert client.get(f"{first}/cuped").status_code == 503
                assert client.post(f"{first}/assignment", json={"unit_ref": refs[-1]}).status_code == 503
                assert hashlib.sha256(final.read_bytes()).hexdigest() == offline_hash
                env.setenv("OMNIFORGE_EXPERIMENT_ASSIGNMENT_KEY", KEY)
                assert client.get(f"{first}/cuped").json() == cuped_before
                assert client.get(f"{second}/monitoring").json() == seq_before
                assert client.post(f"{first}/assignment", json={"unit_ref": refs[-1]}).json() == assignment
                assert client.post(f"{first}/cuped/covariate", json={"unit_ref": refs[-1], "value": 20}).status_code == 409
                assert client.post(f"{first}/outcome", json={"unit_ref": refs[-1], "value": 1}).status_code == 200
                assert client.get(f"{first}/cuped").json()["status"] == "evaluated"
                # A logical receipt fault is not made valid by restoring its container.
                # Damage only the isolated copy, after the valid replay and completion.
                with closing(connect(final)) as db, db:
                    db.execute("DROP TRIGGER experiment_events_no_update")
                    db.execute("UPDATE experiment_events SET event_time='not-a-canonical-receipt' WHERE kind='outcome'")
                damaged = archive / "damaged.sqlite3"
                transfer_ledger("backup", final, damaged)
                with pytest.raises(RecoveryError, match="receipts"):
                    verify_ledger_snapshot(damaged, check_receipts=True)
                for endpoint in (f"{first}/cuped", f"{second}/monitoring"):
                    rejected = client.get(endpoint)
                    assert rejected.status_code == 503 and rejected.headers["cache-control"] == "no-store"
                    assert "result" not in rejected.json() and "not-a-canonical-receipt" not in rejected.text
        finally:
            get_settings.cache_clear()
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.get(f"{first}/cuped").json() == cuped_before


@pytest.mark.parametrize("problem", ["swapped-arms", "orphan-outcome", "predated-outcome", "unknown-arm"])
def test_summary_and_posterior_fail_closed_on_inconsistent_receipts(workspace: Path, problem: str) -> None:
    path = f"{URL}/study-alpha"
    design = ExperimentDesign("study-alpha", (("control", 1), ("variant", 1)))
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.post(URL, json=DESIGN).status_code == 200
        for i, unit in enumerate(_routed_units(design, (1, 1))):
            assert client.post(f"{path}/assignment", json={"unit_ref": unit}).status_code == 200
            assert client.post(f"{path}/outcome", json={"unit_ref": unit, "value": i}).status_code == 200
        assert client.get(path).status_code == 200
        assert client.post(f"{path}/bayesian", json={}).status_code == 200
        damaged = "private-fixture-value-that-must-not-be-returned"
        with closing(connect(next(workspace.rglob("ledger.sqlite3")))) as db, db:
            db.execute("DROP TRIGGER experiment_events_no_update")
            match problem:
                case "swapped-arms":
                    # Both marginal denominators are unchanged.
                    db.execute("""UPDATE experiment_events SET arm=CASE arm WHEN 'control' THEN 'variant' ELSE 'control' END
                                  WHERE kind='outcome'""")
                case "orphan-outcome":
                    db.execute("UPDATE experiment_events SET unit_token=? WHERE kind='outcome' AND arm='control'", (damaged,))
                case "predated-outcome":
                    db.execute("UPDATE experiment_events SET event_time='2000-01-01T00:00:00.000000+00:00' WHERE kind='outcome'")
                case "unknown-arm":
                    db.execute("UPDATE experiment_events SET arm=? WHERE arm='control'", (damaged,))
        for response in (client.get(path), client.post(f"{path}/bayesian", json={})):
            assert response.status_code == 503 and response.headers["cache-control"] == "no-store", response.text
            assert damaged not in response.text and "SELECT" not in response.text
            assert not {"result", "arms", "sample_ratio", "observed"}.intersection(response.json())



def test_bayesian_in_flight_report_retains_its_committed_denominators(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = f"{URL}/study-alpha"
    design = ExperimentDesign("study-alpha", (("control", 1), ("variant", 1)))
    ready, release = Event(), Event()
    first, another_first, second = _routed_units(design, (2, 1))

    def paused(s1: int, n1: int, s2: int, n2: int, *, practical_margin: float, credibility: float) -> BayesianABResult:
        assert (s1, n1, s2, n2) == (0, 1, 1, 1)
        ready.set()
        assert release.wait(timeout=10)
        return bayesian_ab_test(s1, n1, s2, n2, practical_margin=practical_margin, credibility=credibility)

    with TestClient(create_app(), headers=_auth()) as client, ThreadPoolExecutor(max_workers=1) as worker:
        assert client.post(URL, json=DESIGN).status_code == 200
        for unit, value in [(first, 0), (second, 1)]:
            assert client.post(f"{path}/assignment", json={"unit_ref": unit}).status_code == 200
            assert client.post(f"{path}/outcome", json={"unit_ref": unit, "value": value}).status_code == 200
        monkeypatch.setattr(experiments_api, "bayesian_ab_test", paused)
        future = worker.submit(client.post, f"{path}/bayesian", json={})
        try:
            assert ready.wait(timeout=10)
            assert client.post(f"{path}/assignment", json={"unit_ref": another_first}).status_code == 200
            current = client.get(path).json()
            assert [(row["assigned"], row["observed"]) for row in current["arms"]] == [(2, 1), (1, 1)]
        finally:
            release.set()
        previous = future.result(timeout=10)
        assert previous.status_code == 200 and previous.headers["cache-control"] == "no-store"
        assert previous.json()["observed"] == [1, 1]
        assert client.post(f"{path}/bayesian", json={}).status_code == 409


@pytest.mark.parametrize("method", ["confidence_sequence", "sprt"])
def test_monitoring_http_does_not_treat_invalid_receipt_as_gap_or_evidence(workspace: Path, method: str) -> None:
    path = f"{URL}/study-alpha"
    plan = {"method": method, "arm": "control", "max_trials": 5, "alpha": 0.05}
    if method == "sprt":
        plan.update(beta=0.2, null_probability=0.4, alternative_probability=0.6)
    design = ExperimentDesign("study-alpha", (("control", 1), ("variant", 1)))
    with TestClient(create_app(), headers=_auth()) as client:
        assert client.post(URL, json={**DESIGN, "monitoring": plan}).status_code == 200
        unit = _routed_units(design, (1, 0))[0]
        assert client.post(f"{path}/assignment", json={"unit_ref": unit}).status_code == 200
        assert client.post(f"{path}/outcome", json={"unit_ref": unit, "value": 1}).status_code == 200
        endpoint = f"{path}/monitoring"
        assert client.get(endpoint).json()["prefix_trials"] == 1
        with closing(connect(next(workspace.rglob("ledger.sqlite3")))) as db, db:
            db.execute("DROP TRIGGER experiment_events_no_update")
            db.execute("PRAGMA ignore_check_constraints=ON")
            db.execute("UPDATE experiment_events SET value=NULL WHERE kind='outcome'")
        rejected = client.get(endpoint, headers=_auth(role="viewer"))
        assert rejected.status_code == 503 and rejected.headers["cache-control"] == "no-store", rejected.text
        assert not {"prefix_trials", "prefix_state", "result"}.intersection(rejected.json())
