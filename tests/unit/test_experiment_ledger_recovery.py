"""Operational SQLite recovery contract, including an active WAL source."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime
from io import BufferedReader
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


def _sealed_snapshot(locations: tuple[Path, Path, Path]) -> tuple[Path, Path, str]:
    source, backup, restored = locations
    ledger = ExperimentLedger(source, DESIGN, key=KEY)
    ledger.assign("one")
    recovery.transfer_ledger("backup", source, backup)
    return backup, restored, hashlib.sha256(backup.read_bytes()).hexdigest()


def test_verify_reports_exact_file_digest_without_touching_the_snapshot(locations: tuple[Path, Path, Path]) -> None:
    backup, restored, expected = _sealed_snapshot(locations)
    before = backup.stat()
    assert recovery.verify_ledger_snapshot(backup) == expected
    assert recovery.verify_ledger_snapshot(backup, expected_sha256=expected.upper()) == expected
    after = backup.stat()
    assert (after.st_ino, after.st_mtime_ns, after.st_ctime_ns) == (before.st_ino, before.st_mtime_ns, before.st_ctime_ns)
    assert list(backup.parent.iterdir()) == [backup] and not restored.exists()
    recovery.transfer_ledger("restore", backup, restored, expected_sha256=expected)
    assert ExperimentLedger(restored, DESIGN, key=KEY, create=False).events()[0].kind == "assignment"
    assert hashlib.sha256(backup.read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("operation", ["verify", "restore"])
def test_wrong_expected_digest_refuses_valid_snapshot_without_publication(
    locations: tuple[Path, Path, Path], operation: str, capsys: pytest.CaptureFixture[str],
) -> None:
    backup, restored, expected = _sealed_snapshot(locations)
    wrong = ("0" if expected[0] != "0" else "1") + expected[1:]
    args = [operation, str(backup)] + ([str(restored)] if operation == "restore" else [])
    assert recovery.main([*args, "--expected-sha256", wrong]) == 1
    output = capsys.readouterr()
    assert not output.out and "does not match the expected SHA-256" in output.err
    assert not any(value in output.err for value in (str(backup), wrong, expected))
    assert not list(restored.parent.iterdir())


@pytest.mark.parametrize("digest", ["", "0" * 63, "0" * 65, "g" * 64, "0" * 64 + "\n"])
def test_verify_rejects_incorrect_digest_syntax_before_touching_storage(digest: str, tmp_path: Path) -> None:
    with pytest.raises(recovery.RecoveryError, match="64 hexadecimal digits"):
        recovery.verify_ledger_snapshot(tmp_path / "missing", expected_sha256=digest)


def test_checksum_agreement_is_not_structural_verification(locations: tuple[Path, Path, Path]) -> None:
    _, invalid, _ = locations
    with closing(sqlite3.connect(invalid)) as db, db:
        db.execute("CREATE TABLE unrelated (value INTEGER)")
    expected = hashlib.sha256(invalid.read_bytes()).hexdigest()
    with pytest.raises(recovery.RecoveryError, match="not a recognized Workbench"):
        recovery.verify_ledger_snapshot(invalid, expected_sha256=expected)


@pytest.mark.parametrize("artifact", ["-wal", "-shm", "-journal", "wal-mode", "dangling-sidecar"])
def test_verify_and_restore_refuse_ambiguous_sqlite_artifacts(locations: tuple[Path, Path, Path], artifact: str) -> None:
    backup, restored, _ = _sealed_snapshot(locations)
    if artifact == "wal-mode":
        with closing(sqlite3.connect(backup)) as db:
            assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    elif artifact == "dangling-sidecar":
        backup.with_name(backup.name + "-journal").symlink_to(backup.with_name("nonexistent"))
    else:
        backup.with_name(backup.name + artifact).write_bytes(b"not part of the snapshot")
    before = set(backup.parent.iterdir())
    with pytest.raises(recovery.RecoveryError, match="standalone snapshot"):
        recovery.verify_ledger_snapshot(backup)
    assert set(backup.parent.iterdir()) == before
    with pytest.raises(recovery.RecoveryError, match="standalone snapshot"):
        recovery.transfer_ledger("restore", backup, restored)
    assert set(backup.parent.iterdir()) == before and not list(restored.parent.iterdir())


@pytest.mark.parametrize("operation", ["verify", "restore"])
@pytest.mark.parametrize("change", ["replace", "sidecar"])
def test_replaced_or_no_longer_standalone_snapshot_cannot_pass(
    locations: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, operation: str, change: str,
) -> None:
    backup, restored, expected = _sealed_snapshot(locations)
    digest = recovery._snapshot_digest

    def race(file: BufferedReader, want: str | None) -> str:
        result = digest(file, want)
        if change == "replace":
            substitute = backup.with_name("other.sqlite3")
            file.seek(0)
            substitute.write_bytes(file.read())
            substitute.replace(backup)
        else:
            backup.with_name(backup.name + "-journal").write_bytes(b"created during inspection")
        return result

    monkeypatch.setattr(recovery, "_snapshot_digest", race)
    with pytest.raises(recovery.RecoveryError, match="snapshot changed|standalone snapshot"):
        if operation == "verify":
            recovery.verify_ledger_snapshot(backup, expected_sha256=expected)
        else:
            recovery.transfer_ledger("restore", backup, restored, expected_sha256=expected)
    assert not list(restored.parent.iterdir())


@pytest.mark.parametrize("operation", ["verify", "restore"])
def test_uses_a_read_lock_during_byte_inspection(
    locations: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, operation: str,
) -> None:
    backup, restored, expected = _sealed_snapshot(locations)
    digest = recovery._snapshot_digest
    writer_code = """
import sqlite3, sys
with sqlite3.connect(sys.argv[1], timeout=0) as db:
    try:
        db.execute('BEGIN EXCLUSIVE')
    except sqlite3.OperationalError as exc:
        assert exc.sqlite_errorcode == sqlite3.SQLITE_BUSY
        raise SystemExit(7)
"""

    def inspect(file: BufferedReader, want: str | None) -> str:
        result = subprocess.run([sys.executable, "-c", writer_code, str(backup)], timeout=10, check=False)
        assert result.returncode == 7
        return digest(file, want)

    monkeypatch.setattr(recovery, "_snapshot_digest", inspect)
    if operation == "verify":
        assert recovery.verify_ledger_snapshot(backup, expected_sha256=expected) == expected
    else:
        recovery.transfer_ledger("restore", backup, restored, expected_sha256=expected)
        assert restored.is_file()
    subprocess.run([sys.executable, "-c", writer_code, str(backup)], timeout=10, check=True)


def test_verify_cli_receipt_has_one_digest_and_no_storage_path(
    locations: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str],
) -> None:
    backup, restored, expected = _sealed_snapshot(locations)
    assert recovery.main(["verify", str(backup)]) == 0
    output = capsys.readouterr()
    assert output.out.splitlines()[-1] == f"SHA-256: {expected}"
    assert not output.err and str(backup) not in output.out
    assert recovery.main(["restore", str(backup), str(restored), "--expected-sha256", expected]) == 0
    assert restored.is_file()


@pytest.mark.parametrize("fault", ["cross-arm", "orphan", "predated", "reversed-sequence", "noncanonical-clock", "unknown-arm",
                                  "foreign-experiment", "changed-allocation", "noncanonical-token", "invalid-date", "subsecond-order"])
def test_opt_in_does_not_publish_structurally_valid_but_bad_receipts(locations: tuple[Path, Path, Path], fault: str) -> None:
    source, backup, restored = locations
    ledger = ExperimentLedger(source, DESIGN, key=KEY)
    other = ExperimentLedger(source, ExperimentDesign("other-ledger", DESIGN.allocations), key=KEY)
    assigned = ledger.assign("assigned")
    elsewhere = other.assign("outside")
    ledger.record_outcome("assigned", 1)
    with closing(sqlite3.connect(source)) as db, db:
        db.execute("DROP TRIGGER experiment_events_no_update")
        db.execute("DROP TRIGGER experiment_catalog_no_update")
        alternate = next(arm for arm, _ in DESIGN.allocations if arm != assigned.arm)
        match fault:
            case "cross-arm":
                db.execute("UPDATE experiment_events SET arm=? WHERE experiment_id=? AND kind='outcome'", (alternate, DESIGN.experiment_id))
            case "orphan":
                db.execute("UPDATE experiment_events SET unit_token=? WHERE experiment_id=? AND kind='outcome'", ("f" * 64, DESIGN.experiment_id))
            case "predated":
                db.execute("UPDATE experiment_events SET event_time='0001-01-01T00:00:00.000000+00:00' WHERE kind='outcome'")
            case "reversed-sequence":
                db.execute("UPDATE experiment_events SET sequence=sequence+10 WHERE experiment_id=? AND kind='assignment'", (DESIGN.experiment_id,))
            case "noncanonical-clock":
                # Lowercase t still sorts after the assignment, so ordering
                # cannot accidentally detect this canonical-format fault.
                db.execute("UPDATE experiment_events SET event_time=replace(event_time,'T','t') WHERE kind='outcome'")
            case "invalid-date":
                db.execute("UPDATE experiment_events SET event_time='9999-02-30T00:00:00.000000+00:00' WHERE kind='outcome'")
            case "subsecond-order":
                db.execute("UPDATE experiment_events SET event_time=CASE kind WHEN 'assignment' THEN '2024-02-29T00:00:00.000001+00:00' "
                           "ELSE '2024-02-29T00:00:00.000000+00:00' END WHERE experiment_id=?", (DESIGN.experiment_id,))
            case "unknown-arm":
                db.execute("UPDATE experiment_events SET arm='private-fixture-arm' WHERE experiment_id=?", (DESIGN.experiment_id,))
            case "foreign-experiment":
                db.execute("UPDATE experiment_events SET unit_token=?,arm=? WHERE experiment_id=? AND kind='outcome'",
                           (elsewhere.unit_token, elsewhere.arm, DESIGN.experiment_id))
            case "changed-allocation":
                db.execute("UPDATE experiment_catalog SET allocations='[[\"first\",3],[\"second\",1]]' WHERE experiment_id=?", (DESIGN.experiment_id,))
            case "noncanonical-token":
                db.execute("UPDATE experiment_events SET unit_token=upper(unit_token) WHERE experiment_id=?", (DESIGN.experiment_id,))
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    recovery.transfer_ledger("backup", source, backup)
    digest = recovery.verify_ledger_snapshot(backup)
    for check in (
        lambda: recovery.verify_ledger_snapshot(backup, expected_sha256=digest, check_receipts=True),
        lambda: recovery.transfer_ledger("restore", backup, restored, expected_sha256=digest, check_receipts=True),
    ):
        with pytest.raises(recovery.RecoveryError, match="receipt|allocation") as failure:
            check()
        assert "private-fixture-arm" not in str(failure.value) and str(backup) not in str(failure.value)
    assert list(backup.parent.iterdir()) == [backup] and not list(restored.parent.iterdir())
    assert hashlib.sha256(backup.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("fault", ["duplicate-receipt", "duplicate-sequence", "missing-catalog", "uncataloged-events",
                                  "duplicate-spec", "duplicate-catalog", "nonbinary", "case-mismatch"])
def test_optional_receipt_check_refuses_ambiguous_legacy_tables(locations: tuple[Path, Path, Path], fault: str) -> None:
    source, backup, restored = locations
    with closing(sqlite3.connect(source)) as db, db:
        db.executescript("""
            CREATE TABLE experiment_specs(experiment_id TEXT COLLATE NOCASE, fingerprint TEXT, key_check TEXT);
            CREATE TABLE experiment_catalog(experiment_id TEXT COLLATE NOCASE, allocations TEXT);
            CREATE TABLE experiment_events(sequence INTEGER, experiment_id TEXT, unit_token TEXT, arm TEXT,
                                           kind TEXT, event_time TEXT, value INTEGER);
        """)
        experiment = DESIGN.experiment_id
        db.execute("INSERT INTO experiment_specs VALUES (?,?,'not-read-by-verification')", (experiment, DESIGN.fingerprint))
        if fault != "missing-catalog":
            db.execute("INSERT INTO experiment_catalog VALUES (?,'[[\"first\",1],[\"second\",1]]')", (experiment,))
        stamp = "2024-02-29T23:59:59.999999+00:00"
        if fault != "missing-catalog":
            db.execute("INSERT INTO experiment_events VALUES (1,?,?,'first','assignment',?,NULL)", (experiment, "a"*64, stamp))
        if fault == "duplicate-receipt":
            db.execute("INSERT INTO experiment_events VALUES (2,?,?,'first','assignment',?,NULL)", (experiment, "a"*64, stamp))
        elif fault == "duplicate-sequence":
            db.execute("INSERT INTO experiment_events VALUES (1,?,?,'first','assignment',?,NULL)", (experiment, "b"*64, stamp))
        elif fault == "uncataloged-events":
            db.execute("INSERT INTO experiment_events VALUES (2,'outside',?,'first','assignment',?,NULL)", ("b"*64, stamp))
        elif fault == "duplicate-spec":
            db.execute("INSERT INTO experiment_specs SELECT * FROM experiment_specs")
        elif fault == "duplicate-catalog":
            db.execute("INSERT INTO experiment_catalog SELECT * FROM experiment_catalog")
        elif fault == "nonbinary":
            db.execute("INSERT INTO experiment_events VALUES (2,?,?,'first','outcome',?,2)", (experiment, "a"*64, stamp))
        elif fault == "case-mismatch":
            db.execute("UPDATE experiment_catalog SET experiment_id=upper(experiment_id)")
    recovery.transfer_ledger("backup", source, backup)
    assert recovery.verify_ledger_snapshot(backup) == hashlib.sha256(backup.read_bytes()).hexdigest()
    with pytest.raises(recovery.RecoveryError, match="[Rr]eceipt|allocation"):
        recovery.transfer_ledger("restore", backup, restored, check_receipts=True)
    assert not list(restored.parent.iterdir())


def test_receipt_check_uses_verified_read_and_staged_copy(locations: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    source, backup, restored = locations
    design = ExperimentDesign("étude", (("témoins", 1), ("実験", 2)))
    reader = ExperimentLedger(source, design, key=KEY)
    ExperimentLedger(source, DESIGN, key=KEY).assign("unobserved")
    at = datetime(2024, 2, 29, 23, 59, 59, 999999, tzinfo=UTC)
    expected = (reader.assign("same-time", assigned_at=at), reader.record_outcome("same-time", 0, observed_at=at))
    recovery.transfer_ledger("backup", source, backup)
    original = recovery._check_receipts
    checked: list[tuple[Path, bool]] = []

    def deny_key_reads(action: int, table: str | None, column: str | None, _database: str | None, _origin: str | None) -> int:
        if action == sqlite3.SQLITE_READ and (table, column) == ("experiment_specs", "key_check"):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def capture(db: sqlite3.Connection) -> None:
        file = Path(db.execute("PRAGMA database_list").fetchone()[2])
        checked.append((file, db.in_transaction))
        db.set_authorizer(deny_key_reads)
        try:
            original(db)
        finally:
            db.set_authorizer(None)

    monkeypatch.setattr(recovery, "_check_receipts", capture)
    with pytest.raises(recovery.RecoveryError, match="expected SHA-256"):
        recovery.transfer_ledger("restore", backup, restored, expected_sha256="0"*64, check_receipts=True)
    assert not checked and not list(restored.parent.iterdir())
    digest = recovery.verify_ledger_snapshot(backup, check_receipts=True)
    recovery.transfer_ledger("restore", backup, restored, expected_sha256=digest, check_receipts=True)
    assert checked[0] == (backup, True)
    assert len(checked) == 2 and checked[1][1] and checked[1][0].parent == restored.parent
    assert checked[1][0].name.startswith(".ledger-transfer-")
    assert ExperimentLedger(restored, design, key=KEY, create=False).events() == expected
    assert list(backup.parent.iterdir()) == [backup] and list(restored.parent.iterdir()) == [restored]


def test_receipt_cli_is_standalone_and_does_not_inspect_keys(locations: tuple[Path, Path, Path]) -> None:
    backup, restored, expected = _sealed_snapshot(locations)
    command = [sys.executable, "-I", "-S", str(Path(recovery.__file__).resolve())]
    verified = subprocess.run([*command, "verify", str(backup), "--check-receipts", "--expected-sha256", expected],
                              check=True, capture_output=True, text=True, cwd=restored.parent)
    assert "receipt checks passed" in verified.stdout and verified.stdout.splitlines()[-1] == f"SHA-256: {expected}"
    assert not verified.stderr and str(backup) not in verified.stdout
    unsupported = subprocess.run([*command, "backup", str(backup), str(restored), "--check-receipts"],
                                 capture_output=True, text=True, cwd=restored.parent)
    assert unsupported.returncode == 1 and not restored.exists() and "standalone snapshot" in unsupported.stderr
    result = subprocess.run([*command, "restore", str(backup), str(restored), "--check-receipts", "--expected-sha256", expected],
                            check=True, capture_output=True, text=True, cwd=restored.parent)
    assert "receipt checks passed" in result.stdout and not result.stderr
    assert ExperimentLedger(restored, DESIGN, key=KEY, create=False).summary() == ExperimentLedger(backup, DESIGN, key=KEY, create=False).summary()
