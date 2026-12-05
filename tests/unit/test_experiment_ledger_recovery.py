"""Operational SQLite recovery contract, including an active WAL source."""

from __future__ import annotations

import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import pytest

from omniforge.experiments import ExperimentDesign, ExperimentLedger
from scripts import experiment_ledger_recovery as recovery

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX recovery baseline")
KEY = bytes(range(32))
DESIGN = ExperimentDesign("recovery", (("first", 1), ("second", 1)))


def _private(path: Path) -> Path:
    path.mkdir(mode=0o700)
    return path.resolve()


@pytest.fixture
def locations(tmp_path: Path) -> tuple[Path, Path, Path]:
    return (_private(tmp_path / "active") / "ledger.sqlite3", _private(tmp_path / "archive") / "save.sqlite3",
            _private(tmp_path / "offline") / "ledger.sqlite3")


def test_wal_snapshot_includes_commits_but_not_inflight_changes(locations: tuple[Path, Path, Path]) -> None:
    source, backup, restored = locations
    ledger = ExperimentLedger(source, DESIGN, key=KEY)
    expected = ledger.assign("committed")
    with closing(sqlite3.connect(source)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        db.execute("PRAGMA wal_autocheckpoint = 0")
        db.execute("BEGIN")
        assert db.execute("SELECT COUNT(*) FROM experiment_events").fetchone() == (1,)
        prior = ledger.record_outcome("committed", 1)
        db.rollback()
        # Leave a write transaction open during backup. A successful online
        # copy can see the committed outcome in the WAL, but not this marker.
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE not_committed_at_backup (marker INTEGER)")
        db.execute("INSERT INTO not_committed_at_backup VALUES (37)")
        assert source.with_name("ledger.sqlite3-wal").stat().st_size > 0
        recovery.transfer_ledger("backup", source, backup, timeout_seconds=5)
        assert db.in_transaction
        db.commit()
        assert db.execute("SELECT marker FROM not_committed_at_backup").fetchone() == (37,)
    recovery.transfer_ledger("restore", backup, restored)
    with closing(sqlite3.connect(restored)) as copy:
        assert copy.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert copy.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert copy.execute("PRAGMA foreign_key_check").fetchall() == []
        assert copy.execute("SELECT 1 FROM sqlite_schema WHERE name='not_committed_at_backup'").fetchone() is None
    reopened = ExperimentLedger(restored, DESIGN, key=KEY, create=False)
    assert reopened.events() == (expected, prior)
    assert reopened.assign("committed") == expected
    assert reopened.record_outcome("committed", 1) == prior
    for asset in (backup, restored):
        assert stat.S_IMODE(asset.stat().st_mode) == 0o600
        assert not any(path.exists() for path in recovery._sidecars(asset))


@pytest.mark.parametrize("fault", ["missing", "malformed", "foreign-key", "wrong-schema", "destination", "sidecar", "source-symlink",
                                  "parent-symlink", "public-parent", "timeout", "name"])
def test_does_not_publish_invalid_or_ambiguous_snapshot(locations: tuple[Path, Path, Path], fault: str) -> None:
    source, backup, _ = locations
    timeout = 60.0
    match fault:
        case "malformed":
            source.write_text("this is not a database", encoding="utf-8")
        case "wrong-schema":
            with closing(sqlite3.connect(source)) as db:
                db.execute("CREATE TABLE unrelated (value INTEGER)")
        case "missing":
            pass
        case _:
            ledger = ExperimentLedger(source, DESIGN, key=KEY)
            ledger.assign("one")
    match fault:
        case "foreign-key":
            with closing(sqlite3.connect(source)) as db, db:
                db.execute("PRAGMA foreign_keys=OFF")
                db.execute("INSERT INTO experiment_catalog VALUES ('unknown', '[]')")
        case "destination":
            backup.write_bytes(b"do not replace")
        case "sidecar":
            backup.with_name(backup.name + "-wal").write_bytes(b"do not replace")
        case "source-symlink":
            candidate = source.with_name("real.sqlite3")
            source.rename(candidate)
            source.symlink_to(candidate)
        case "parent-symlink":
            link = source.parent.with_name("alias")
            link.symlink_to(source.parent, target_is_directory=True)
            source = link / source.name
        case "public-parent":
            backup.parent.chmod(0o755)
        case "timeout":
            timeout = 1e-12
        case "name":
            candidate = source.with_name("not-the-workbench-name.sqlite3")
            source.rename(candidate)
            source = candidate
    with pytest.raises(recovery.RecoveryError):
        recovery.transfer_ledger("backup", source, backup, timeout_seconds=timeout)
    assert not list(backup.parent.glob(".ledger-transfer-*"))
    if fault == "destination":
        assert backup.read_bytes() == b"do not replace"
    else:
        assert not backup.exists()
    if fault == "sidecar":
        assert backup.with_name(backup.name + "-wal").read_bytes() == b"do not replace"


def test_atomic_publication_does_not_overwrite_racing_operator(locations: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    source, backup, _ = locations
    ExperimentLedger(source, DESIGN, key=KEY)
    link = os.link

    def competitor(stage: Path, destination: Path, *, follow_symlinks: bool) -> None:
        destination.write_bytes(b"other operator's publication")
        link(stage, destination, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(recovery.os, "link", competitor)
    with pytest.raises(recovery.RecoveryError, match="appeared during publication"):
        recovery.transfer_ledger("backup", source, backup)
    assert backup.read_bytes() == b"other operator's publication"
    assert not list(backup.parent.glob(".ledger-transfer-*"))


def test_restore_rejects_wal_input_and_does_not_modify_source(locations: tuple[Path, Path, Path]) -> None:
    source, backup, restored = locations
    ExperimentLedger(source, DESIGN, key=KEY)
    with closing(sqlite3.connect(source)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    before = source.read_bytes()
    with pytest.raises(recovery.RecoveryError, match="standalone snapshot"):
        recovery.transfer_ledger("restore", source, restored)
    assert source.read_bytes() == before
    assert not restored.exists() and not backup.exists()


def test_cli_exit_codes_redact_storage_paths(locations: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    source, backup, _ = locations
    assert recovery.main(["backup", str(source), str(backup)]) == 1
    assert str(source) not in capsys.readouterr().err
    ExperimentLedger(source, DESIGN, key=KEY)
    assert recovery.main(["backup", str(source), str(backup)]) == 0
    assert "integrity" in capsys.readouterr().out


def test_exclusive_rollback_writer_does_not_hang_backup(locations: tuple[Path, Path, Path]) -> None:
    source, backup, _ = locations
    ExperimentLedger(source, DESIGN, key=KEY)
    with closing(sqlite3.connect(source)) as writer:
        assert writer.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        writer.execute("BEGIN EXCLUSIVE")
        with pytest.raises(recovery.RecoveryError, match="deadline|Could not open"):
            recovery.transfer_ledger("backup", source, backup, timeout_seconds=0.15)
        assert writer.in_transaction
        assert not backup.exists()
        assert not list(backup.parent.glob(".ledger-transfer-*"))
        writer.rollback()
    recovery.transfer_ledger("backup", source, backup)
    assert backup.is_file()


def test_failure_to_sync_after_publication_is_not_reported_as_no_output(
    locations: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, backup, _ = locations
    ExperimentLedger(source, DESIGN, key=KEY)
    fsync = os.fsync

    def fail_after_link(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode) and backup.exists():
            raise OSError("injected durability failure")
        fsync(fd)

    monkeypatch.setattr(recovery.os, "fsync", fail_after_link)
    with pytest.raises(recovery.RecoveryError, match="published but final durability"):
        recovery.transfer_ledger("backup", source, backup)
    assert backup.is_file() and not list(backup.parent.glob(".ledger-transfer-*"))
