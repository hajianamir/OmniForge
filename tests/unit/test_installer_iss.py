"""Guards for the Inno Setup installer script.

These tests exist because ISCC only reports one error at a time and only on Windows:
a 30-second edit/compile loop turned into three separate aborted builds while authoring the
tiered installer. `scripts/check_iss.py` encodes Inno's rules so CI (and developers on any OS)
catch the whole class before invoking ISCC.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ISS_PATH = PROJECT_ROOT / "installer" / "omniforge_installer_tiers.iss"


def _load_checker():
    """Import scripts/check_iss.py without requiring it to be a package."""
    spec = importlib.util.spec_from_file_location("check_iss", PROJECT_ROOT / "scripts" / "check_iss.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def checker():
    return _load_checker()


def test_identifier_rules_match_inno(checker):
    """Inno allows only alphanumerics, '_', '/' and '\\'; hyphens are rejected."""
    assert checker.check_identifier("core_runtime", "component") is None
    assert checker.check_identifier("data_io", "component") is None
    assert "may not start with a digit" in checker.check_identifier("1core", "component")
    assert "reserved" in checker.check_identifier("and", "component")
    for bad in ("core-runtime", "data-io", "api-server"):
        error = checker.check_identifier(bad, "component")
        assert error is not None and "'-'" in error, bad


def test_real_installer_has_no_identifier_errors(checker):
    """The shipped script itself must be free of identifier errors (regression guard)."""
    issues = checker.validate(ISS_PATH)
    errors = [i for i in issues if i.level == "error" and "name" in i.message]
    assert errors == [], "\n".join(str(i) for i in errors)


def test_installer_has_no_setup_directive_typos(checker):
    issues = [i for i in checker.validate(ISS_PATH) if "unknown [Setup] directive" in i.message]
    assert issues == []


def test_every_code_reference_exists(checker):
    issues = [i for i in checker.validate(ISS_PATH) if "{code:" in i.message]
    assert issues == [], "\n".join(str(i) for i in issues)


def test_optional_packs_are_all_wired_into_pascal(checker):
    """Every optional component must be readable by GetPackList, else ticking it is a no-op."""
    issues = [i for i in checker.validate(ISS_PATH) if "never referenced in [Code]" in i.message]
    assert issues == [], "\n".join(str(i) for i in issues)


def test_missing_payload_is_reported_not_crashed(checker, tmp_path):
    """A fresh clone has no dist/ payload: validation must flag it, not explode."""
    issues = checker.validate(ISS_PATH, stage=tmp_path)
    assert any("payload" in i.message for i in issues)


# ---------------------------------------------------------------------------
# Payload/installer consistency. Every assertion below corresponds to a real
# aborted ISCC run, not a hypothetical.
# ---------------------------------------------------------------------------


def _staged_payload() -> Path | None:
    """Return the staged payload if one exists (CI builds it; a fresh clone has none)."""
    staged = PROJECT_ROOT / "dist" / "omniforge-bootstrap"
    return staged if (staged / "app" / "LICENSE").exists() else None


def test_license_file_points_at_a_txt_twin(checker):
    """Regression: `Line 73: Could not read ...app\\LICENSE.txt`.

    Inno's [Setup] LicenseFile accepts only .txt/.rtf, so the payload derives LICENSE.txt
    from LICENSE. The .iss and the payload must agree on that name.
    """
    text = ISS_PATH.read_text(encoding="utf-8")
    match = __import__("re").search(r"^LicenseFile=(.+)$", text, __import__("re").MULTILINE)
    assert match, "LicenseFile directive missing"
    value = match.group(1).strip()
    assert value.lower().endswith((".txt", ".rtf")), value
    assert "LICENSE.txt" in value, value


def test_staged_payload_satisfies_every_iss_reference(checker):
    """Every Source:/LicenseFile/SetupIconFile the installer reads must exist."""
    staged = _staged_payload()
    if staged is None:
        pytest.skip("no staged payload (run scripts/build_bootstrap.py first)")
    issues = [i for i in checker.validate(ISS_PATH, stage=staged) if i.level == "error"]
    assert issues == [], "\n".join(str(i) for i in issues)
    required = [
        "app/LICENSE",
        "app/LICENSE.txt",
        "app/omniforge.py",
        "app/installer/provision.py",
        "app/packaging/assets/omniforge.ico",
        "runtime/python/python.exe",
        "runtime/python/Lib/venv/__init__.py",
        "locks/advanced.lock",
    ]
    missing = [rel for rel in required if not (staged / rel).exists()]
    assert missing == [], f"payload is missing {missing}"


def test_bootstrap_copies_current_entrypoint_and_license(tmp_path):
    from scripts.build_bootstrap import copy_app

    (tmp_path / "LICENSE.txt").write_text("stale", encoding="utf-8")
    (tmp_path / "omniforge.py").write_text("stale", encoding="utf-8")
    copy_app(tmp_path)
    assert (tmp_path / "LICENSE.txt").read_bytes() == (tmp_path / "LICENSE").read_bytes()
    assert "launcher_main(sys.argv[1:])" in (tmp_path / "omniforge.py").read_text(encoding="utf-8")


def test_bundle_requires_native_venv_support(tmp_path):
    from scripts.build_bootstrap import python_payload_complete

    for name in ("python.exe", "pythonw.exe", "Lib/venv/__init__.py", "Lib/venv/scripts/nt/venvlauncher.exe"):
        payload_file = tmp_path / name
        payload_file.parent.mkdir(parents=True, exist_ok=True)
        payload_file.touch()
    assert python_payload_complete(tmp_path)
    (tmp_path / "python313._pth").touch()
    assert not python_payload_complete(tmp_path)


def test_advanced_pack_union_uses_one_hash_pinned_sync(tmp_path, monkeypatch):
    from installer import provision

    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    for name in ("advanced", "everything", "pack-boosting", "pack-automl"):
        (lock_dir / f"{name}.lock").touch()
    monkeypatch.setattr(provision, "find_python", lambda _: tmp_path / "python.exe")
    monkeypatch.setattr(provision, "find_uv", lambda _: tmp_path / "uv.exe")
    commands = []

    def run(command, **_):
        commands.append(command)
        return 0

    monkeypatch.setattr(provision, "_run", run)
    parser = provision.build_parser()
    params = ["--app-dir", str(tmp_path), "--data-dir", str(tmp_path / "profile")]
    plan = provision.build_plan(parser.parse_args([*params, "--tier", "advanced", "--packs", "automl,boosting"]))
    assert {lock.name for lock in plan.lock_files} == {"pack-boosting.lock", "pack-automl.lock"}
    provision.install_packs(plan, tmp_path / "venv")
    sync, check = commands
    assert sync[1:5] == ["pip", "sync", "--require-hashes", "--no-build"]
    assert all(str(lock) in sync for lock in plan.lock_files)
    assert check[1:3] == ["pip", "check"]
    everything = provision.build_plan(parser.parse_args([*params, "--tier", "everything", "--packs", "automl"]))
    assert [lock.name for lock in everything.lock_files] == ["everything.lock"]
    (lock_dir / "pack-automl.lock").unlink()
    with pytest.raises(FileNotFoundError, match="pack-automl.lock"):
        provision.build_plan(parser.parse_args([*params, "--packs", "automl"]))


def test_repair_recreates_venv_when_its_base_interpreter_changed(tmp_path, monkeypatch):
    import os
    from subprocess import CompletedProcess

    from installer import provision

    venv_dir = tmp_path / "profile" / "venv"
    python_in_venv = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python_in_venv.parent.mkdir(parents=True)
    python_in_venv.touch()
    plan = provision.ProvisionPlan(
        app_dir=tmp_path, data_dir=venv_dir.parent, tier="advanced",
        packs=[], requirements=[], python_exe=tmp_path / "python.exe",
        uv_exe=tmp_path / "uv.exe", lock_files=(),
    )
    monkeypatch.setattr(
        provision.subprocess, "run",
        lambda cmd, **_: CompletedProcess(cmd, 0, stdout=str(tmp_path / "old-python.exe")),
    )

    def recreate(command, **_):
        assert command[:4] == [str(plan.python_exe), "-m", "venv", "--without-pip"]
        assert not python_in_venv.exists()
        python_in_venv.parent.mkdir(parents=True)
        python_in_venv.touch()
        return 0

    monkeypatch.setattr(provision, "_run", recreate)
    assert provision.create_venv(plan) == venv_dir
    assert python_in_venv.is_file()
