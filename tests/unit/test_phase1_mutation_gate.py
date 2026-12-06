"""Verify the gate treats only completed, reviewed evidence as success."""

from __future__ import annotations

import json
import subprocess
from hashlib import sha256
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from audit import check_phase1_mutations as gate

ROOT = Path(__file__).resolve().parents[2]


def test_selected_manifest_has_unique_pinned_ids_and_explicit_test_paths() -> None:
    reviews = gate._load_reviews(ROOT)
    names = tuple(r.name for r in reviews)
    assert len(names) == len(set(names)) == 123
    assert sum(name.startswith("scripts.experiment_ledger_recovery.") for name in names) == 13
    assert sum(name.startswith("omniforge.experiments.cuped.") for name in names) == 10
    assert sum(r.decision == "equivalent" for r in reviews) == 2
    assert sum(name.startswith("omniforge.api.studios.heldout_auc.") for name in names) == 8
    assert sum(name.startswith("omniforge.api.studios.study_inputs.") for name in names) == 8
    assert sum(name.startswith("omniforge.evaluation.bayesian_experiment.") for name in names) == 13
    assert sum("ǁmonitoring_prefix__" in name for name in names) == 3
    assert sum("x__monitoring_outcome__" in name for name in names) == 5
    assert sum("x__receipt_time__" in name or "ǁcuped_snapshot__" in name for name in names) == 2
    assert sum("ǁ_summary_arms__" in name or "ǁsummary_snapshot__" in name for name in names) == 6
    assert sum(name.startswith("omniforge.experiments.monitoring.") for name in names) == 5
    assert "omniforge.evaluation.sequential.x_bernoulli_sprt__mutmut_48" in names
    assert "tests/unit/test_phase1_statistical_properties.py" in gate._test_paths(ROOT)
    assert "tests/unit/test_phase1_sequential_contract.py" in gate._test_paths(ROOT)
    assert "tests/unit/test_phase1_bayesian_contract.py" in gate._test_paths(ROOT)
    assert "tests/unit/test_phase1_heldout_provenance.py" in gate._test_paths(ROOT)
    assert "tests/unit/test_phase1_study_cohort.py" in gate._test_paths(ROOT)
    assert "tests/unit/test_phase1_experiment_receipts.py" in gate._test_paths(ROOT)
    assert "tests/unit/test_experiment_ledger_recovery.py" in gate._test_paths(ROOT)
    assert all((ROOT / path).is_file() for path in gate._test_paths(ROOT))
    gate._check_equivalence_context(ROOT, reviews)


def test_parser_preserves_timeouts_and_rejects_unknown_or_missing_statuses() -> None:
    names = ("required-a", "required-b", "required-c", "required-d", "required-e")
    output = " irrelevant: killed\n required-a: timeout\n required-b: killed\n required-c:\n required-e: something new\n"
    assert gate._read_selected_results(output, names) == {
        "required-a": "timeout", "required-b": "killed", "required-c": "invalid result", "required-d": "missing", "required-e": "invalid result",
    }
    with pytest.raises(ValueError, match="Duplicate result"):
        gate._read_selected_results("required-a: killed\nrequired-a: killed", names)
    with pytest.raises(ValueError, match="nonempty set of unique IDs"):
        gate._read_selected_results("", ())


def test_patch_fingerprint_covers_edits_and_requires_matching_tool_status() -> None:
    name = "omniforge.evaluation.mean_inference.x_cliffs_delta__mutmut_18"
    path = "src/omniforge/evaluation/mean_inference.py"
    patch = f"# {name}: survived\n--- {path}\n+++ {path}\n@@ -2,2 +2,2 @@\n context\n-    old\n+    new\n"
    fingerprint = gate._patch_digest(patch, name, "survived")
    assert gate._patch_digest(patch.replace("-2,2 +2,2", "-5,2 +5,2"), name, "survived") != fingerprint
    assert gate._patch_digest(patch.replace("context", "different context"), name, "survived") != fingerprint
    assert gate._patch_digest(patch.replace("survived", "killed"), name, "killed") == fingerprint
    with pytest.raises(ValueError, match="Unexpected patch source"):
        gate._patch_digest(patch.replace(path, "src/wrong.py"), name, "survived")
    with pytest.raises(ValueError, match="incomplete patch"):
        gate._patch_digest(patch.replace("+    new\n", ""), name, "survived")
    assert gate._patch_digest(patch.replace("new", "different"), name, "survived") != fingerprint
    with pytest.raises(ValueError, match="does not match"):
        gate._patch_digest(patch, name, "killed")
    with pytest.raises(ValueError, match="Missing or incomplete patch evidence"):
        gate._patch_digest(patch.split("@@")[0], name, "survived")


def test_equivalence_is_anchored_to_reviewed_source(tmp_path: Path) -> None:
    reviews = gate._load_reviews(ROOT)
    changed = tmp_path / "src/omniforge/experiments/design.py"
    changed.parent.mkdir(parents=True)
    changed.write_text("# changed upstream contract\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Re-review equivalence"):
        gate._check_equivalence_context(tmp_path, reviews)


@pytest.mark.parametrize("case", ["duplicate", "duplicate-key", "bad-digest", "unanchored", "wrong-policy", "unsafe-id"])
def test_malformed_review_manifest_fails_closed(tmp_path: Path, case: str) -> None:
    file = tmp_path / gate._MANIFEST
    file.parent.mkdir()
    records = json.loads((ROOT / gate._MANIFEST).read_text(encoding="utf-8"))
    match case:
        case "duplicate":
            records.append(records[0])
        case "bad-digest":
            records[0]["patch_sha256"] = "anything"
        case "unanchored":
            next(record for record in records if record["decision"] == "equivalent").pop("source_sha256")
        case "wrong-policy":
            records[0]["decision"] = "accept_survivors"
        case "unsafe-id":
            records[0]["name"] = "../../another-module"
    file.write_text(json.dumps(records), encoding="utf-8")
    if case == "duplicate-key":
        contents = file.read_text(encoding="utf-8").replace('"decision":', '"decision": "equivalent", "decision":', 1)
        file.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="mutation review|reviewed equivalences"):
        gate._load_reviews(tmp_path)


@pytest.mark.parametrize("special_status", ["killed", "survived", "timeout", "no tests", "missing", "not checked", "suspicious"])
def test_required_mutant_status_controls_report_and_exit_code(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, special_status: str) -> None:
    report = tmp_path / "report.json"
    reviews = gate._load_reviews(ROOT)
    selected = next(review for review in reviews if review.decision == "require_kill")
    equivalent = {review.name for review in reviews if review.decision == "equivalent"}

    def fake(_root: Path, names: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
        assert set(names) == {review.name for review in reviews}
        statuses = {name: "survived" if name in equivalent else "killed" for name in names}
        statuses[selected.name] = special_status
        return statuses, {r.name: r.patch_sha256 for r in reviews}

    monkeypatch.setattr(gate, "_campaign", fake)
    success = special_status == "killed"
    assert gate.main(["--report", str(report)]) == (0 if success else 1)
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["schema_version"] == 3 and data["tool_version"] == "3.10.0" and data["scope"] == "phase1-selected"
    assert data["patch_format"] == "mutmut-function-context-v1"
    assert data["passed"] is success and data["error"] is None
    assert len(data["targets"]) == 121 and not equivalent.intersection(data["targets"])
    assert data["targets"][selected.name] == special_status and data["reviews"][selected.name]["verdict"] == special_status
    assert all(data["reviews"][name]["verdict"] == "equivalent" for name in equivalent)


@pytest.mark.parametrize(("status", "drift", "verdict"), [("survived", True, "patch_mismatch"), ("killed", False, "equivalence_conflict"),
                                                          ("timeout", False, "timeout"), ("missing", False, "missing")])
def test_equivalence_cannot_mask_uncertain_results_or_patch_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, drift: bool, verdict: str,
) -> None:
    report = tmp_path / "report.json"
    reviews = gate._load_reviews(ROOT)
    equivalent = [r for r in reviews if r.decision == "equivalent"]

    def fake(_root: Path, names: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
        statuses = dict.fromkeys(names, "killed")
        statuses.update(dict.fromkeys([r.name for r in equivalent], "survived"))
        statuses[equivalent[0].name] = status
        digests = {r.name: r.patch_sha256 for r in reviews}
        if drift:
            digests[equivalent[0].name] = "0" * 64
        return statuses, digests

    monkeypatch.setattr(gate, "_campaign", fake)
    assert gate.main(["--report", str(report)]) == 1
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["error"] is None and not data["passed"]
    assert data["reviews"][equivalent[0].name]["verdict"] == verdict
    assert set(data["targets"].values()) == {"killed"}


@pytest.mark.parametrize("error", [PackageNotFoundError("mutmut"), subprocess.CalledProcessError(4, ["mutmut"]),
                                   subprocess.TimeoutExpired(["mutmut", "show"], 60)])
def test_tool_failure_does_not_masquerade_as_mutant_survival_or_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception,
) -> None:
    def fail(*_args: object) -> None:
        raise error

    monkeypatch.setattr(gate, "_campaign", fail)
    report = tmp_path / "report.json"
    assert gate.main(["--report", str(report)]) == 1
    result = json.loads(report.read_text(encoding="utf-8"))
    assert not result["passed"] and result["error"]
    assert set(result["targets"].values()) == {"not verified"}
    assert {item["verdict"] for item in result["reviews"].values()} == {"not verified"}


def test_child_does_not_inherit_source_overrides_or_shared_workbench_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "outside checkout")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k no_matching_test")
    monkeypatch.setenv("OMNIFORGE_PATHS__WORKSPACE_DIR", "outside workspace")
    env = gate._isolated_env(tmp_path)
    assert "PYTHONPATH" not in env and "PYTEST_ADDOPTS" not in env
    assert env["OMNIFORGE_PATHS__WORKSPACE_DIR"] == str(tmp_path / "workspace")
    assert env["OMNIFORGE_KEY_DIR"] == str(tmp_path / "keys")


@pytest.mark.parametrize("change", ["legacy-deletion", "cuped-deletion", "sequential-deletion", "bayesian-deletion", "holdout-deletion", "cohort-deletion", "receipt-deletion", "recovery-deletion", "same-size-substitution"])
def test_cannot_drop_reviewed_panel_members_and_report_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    file = tmp_path / gate._MANIFEST
    file.parent.mkdir()
    records = json.loads((ROOT / gate._MANIFEST).read_text(encoding="utf-8"))
    if change == "same-size-substitution":
        records[0]["name"] = "omniforge.evaluation.mean_inference.x_cliffs_delta__mutmut_9999"
    else:
        index = 0 if change == "legacy-deletion" else -1
        if change == "bayesian-deletion":
            index = next(i for i, record in enumerate(records) if ".bayesian_experiment." in record["name"])
        elif change == "sequential-deletion":
            index = next(i for i, record in enumerate(records) if ".monitoring." in record["name"])
        elif change == "cuped-deletion":
            index = next(i for i, record in enumerate(records) if ".cuped." in record["name"])
        elif change == "holdout-deletion":
            index = next(i for i, record in enumerate(records) if ".heldout_auc." in record["name"])
        elif change == "cohort-deletion":
            index = next(i for i, record in enumerate(records) if ".study_inputs." in record["name"])
        elif change == "receipt-deletion":
            index = next(i for i, record in enumerate(records) if "ǁsummary_snapshot__" in record["name"])
        elif change == "recovery-deletion":
            index = next(i for i, record in enumerate(records) if record["name"].startswith("scripts.experiment_ledger_recovery."))
        records.pop(index)
    file.write_text(json.dumps(records), encoding="utf-8")
    monkeypatch.setattr(gate, "__file__", str(tmp_path / "audit/check_phase1_mutations.py"))

    def unexpected(*_args: object) -> None:
        pytest.fail("A changed panel must not reach the campaign")

    monkeypatch.setattr(gate, "_campaign", unexpected)
    report = tmp_path / "report.json"
    assert gate.main(["--report", str(report)]) == 1
    data = json.loads(report.read_text(encoding="utf-8"))
    assert not data["passed"] and "panel membership or decision changed" in data["error"]


@pytest.mark.parametrize(("digest", "verdict"), [(None, "patch_missing"), ("0" * 64, "patch_mismatch")])
def test_kill_without_matching_patch_fails_even_for_a_former_legacy_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, digest: str | None, verdict: str,
) -> None:
    reviews = gate._load_reviews(ROOT)
    name = "omniforge.evaluation.mean_inference.x_cliffs_delta__mutmut_18"

    def fake(_root: Path, names: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
        statuses = dict.fromkeys(names, "killed")
        for review in reviews:
            if review.decision == "equivalent":
                statuses[review.name] = "survived"
        return statuses, {r.name: (digest if r.name == name else r.patch_sha256)
                          for r in reviews if r.name != name or digest is not None}

    monkeypatch.setattr(gate, "_campaign", fake)
    report = tmp_path / "report.json"
    assert gate.main(["--report", str(report)]) == 1
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["targets"][name] == "killed" and data["reviews"][name]["verdict"] == verdict
    assert not data["passed"]


def test_recovery_patch_cannot_claim_a_different_source_file() -> None:
    name = "scripts.experiment_ledger_recovery.x__snapshot_digest__mutmut_10"
    path = "scripts/experiment_ledger_recovery.py"
    patch = f"# {name}: killed\n--- {path}\n+++ {path}\n@@ -4 +4 @@\n-    old\n+    new\n"
    assert len(gate._patch_digest(patch, name, "killed")) == 64
    with pytest.raises(ValueError, match="Unexpected patch source"):
        gate._patch_digest(patch.replace(path, f"src/{path}"), name, "killed")
    assert gate._ID.fullmatch(name)
    assert gate._ID.fullmatch("scripts.unreviewed.x_target__mutmut_1") is None


@pytest.mark.parametrize("outcome", ["passed", "timeout", "patch_mismatch", "setup_error"])
def test_hosted_gate_evidence_matches_report_without_exposing_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], outcome: str,
) -> None:
    report = tmp_path / "phase1-mutations.json"
    summary = tmp_path / "step-summary"
    summary.write_text("Existing job summary\n", encoding="utf-8")
    reviews = gate._load_reviews(ROOT)
    required = next(r.name for r in reviews if r.decision == "require_kill")
    diagnostic = "raw campaign detail\n::notice::this is not an evidence annotation"

    def campaign(_root: Path, _names: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
        if outcome == "setup_error":
            raise ValueError(diagnostic)
        statuses = {r.name: "survived" if r.decision == "equivalent" else "killed" for r in reviews}
        digests = {r.name: r.patch_sha256 for r in reviews}
        if outcome == "timeout":
            statuses[required] = "timeout"
            digests.pop(required)
        if outcome == "patch_mismatch":
            digests[required] = "0" * 64
        return statuses, digests

    monkeypatch.setattr(gate, "_campaign", campaign)
    assert gate.main(["--report", str(report), "--github-summary", str(summary)]) == (0 if outcome == "passed" else 1)
    payload = report.read_bytes()
    digest = sha256(payload).hexdigest()
    assert json.loads(payload)["passed"] is (outcome == "passed")
    contents = summary.read_text(encoding="utf-8")
    assert contents.startswith("Existing job summary\n\n## Phase 1 mutation evidence\n")
    assert digest in contents and gate._PANEL_SHA256 in contents
    assert "phase1-mutations" in contents and diagnostic not in contents
    assert "not an overall mutation score" in contents
    result = capsys.readouterr()
    annotations = [line for line in result.out.splitlines() if line.startswith("::")]
    assert len(annotations) == 1
    annotation = annotations[0]
    level = "notice" if outcome == "passed" else "error"
    assert annotation.startswith(f"::{level} file=audit/check_phase1_mutations.py,line=1,title=Phase 1 mutation evidence::")
    assert digest in annotation and gate._PANEL_SHA256 in annotation
    expected_killed = 121 if outcome == "passed" else 0 if outcome == "setup_error" else 120
    expected_equivalent = 0 if outcome == "setup_error" else 2
    assert f"required_killed={expected_killed}/121" in annotation
    assert f"equivalents_confirmed={expected_equivalent}/2" in annotation
    assert f"campaign_error={'yes' if outcome == 'setup_error' else 'no'}" in annotation
    if outcome == "setup_error":
        assert diagnostic not in result.err
        assert json.loads(payload)["error"] == diagnostic
        assert "not verified" in contents
    if outcome in ("timeout", "patch_mismatch"):
        assert f"| `{outcome}` | 1 |" in contents


@pytest.mark.parametrize("kind", ["missing-report", "same-path", "hardlink"])
def test_hosted_evidence_rejects_missing_or_shared_output_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], kind: str,
) -> None:
    def unexpected(*_args: object) -> None:
        pytest.fail("An invalid output configuration must not start the campaign")

    monkeypatch.setattr(gate, "_campaign", unexpected)
    report = tmp_path / "report.json"
    summary = tmp_path / "summary.md"
    if kind == "same-path":
        summary = report
    elif kind == "hardlink":
        report.write_bytes(b"preserve this content")
        summary.hardlink_to(report)
    args = ["--github-summary", str(summary)]
    if kind != "missing-report":
        args.extend(["--report", str(report)])
    with pytest.raises(SystemExit) as error:
        gate.main(args)
    assert error.value.code == 2
    output = capsys.readouterr()
    if kind == "missing-report":
        assert "requires --report" in output.err
    else:
        assert "distinct files" in output.err
    if kind == "hardlink":
        assert report.read_bytes() == b"preserve this content"
    else:
        assert not report.exists() and not summary.exists()


def test_hosted_evidence_write_error_fails_without_clobbering_report_or_emitting_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    reviews = gate._load_reviews(ROOT)

    def campaign(_root: Path, _names: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
        return ({r.name: "survived" if r.decision == "equivalent" else "killed" for r in reviews},
                {r.name: r.patch_sha256 for r in reviews})

    monkeypatch.setattr(gate, "_campaign", campaign)
    summary = tmp_path / "directory"
    summary.mkdir()
    report = tmp_path / "report.json"
    assert gate.main(["--report", str(report), "--github-summary", str(summary)]) == 1
    assert json.loads(report.read_bytes())["passed"] is True  # campaign passed; publication failed
    output = capsys.readouterr()
    assert "Could not append GitHub job evidence" in output.err
    assert "::notice" not in output.out
    assert list(summary.iterdir()) == []
