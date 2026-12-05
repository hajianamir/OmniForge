"""Snapshot or restore one OmniForge Workbench SQLite ledger on a private POSIX volume."""

from __future__ import annotations

import argparse
import math
import os
import sqlite3
import stat
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path
from typing import Literal

Operation = Literal["backup", "restore"]
_LEDGER_NAME = "ledger.sqlite3"
_SIDECARS = ("-wal", "-shm", "-journal")
_REQUIRED_COLUMNS = {
    "experiment_specs": frozenset({"experiment_id", "fingerprint", "key_check"}),
    "experiment_catalog": frozenset({"experiment_id", "allocations"}),
    "experiment_events": frozenset({"sequence", "experiment_id", "unit_token", "arm", "kind", "event_time", "value"}),
}


class RecoveryError(Exception):
    """The snapshot or restore could not meet its local storage contract."""


def _private_path(path: Path, uid: int) -> Path:
    absolute = Path(os.path.abspath(path))
    if absolute != absolute.resolve():
        raise RecoveryError("Use canonical paths without symbolic links.")
    parent = absolute.parent.stat()
    if not stat.S_ISDIR(parent.st_mode) or parent.st_uid != uid or stat.S_IMODE(parent.st_mode) != 0o700:
        raise RecoveryError("Source and destination directories must be private and owned by the operating account (mode 0700).")
    return absolute


def _file(path: Path, uid: int) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_uid != uid:
        raise RecoveryError("The ledger and any SQLite sidecars must be regular files owned by the operating account.")
    return True


def _sidecars(path: Path) -> tuple[Path, ...]:
    return tuple(path.with_name(path.name + suffix) for suffix in _SIDECARS)


def _unoccupied(path: Path) -> None:
    if any(os.path.lexists(candidate) for candidate in (path, *_sidecars(path))):
        raise RecoveryError("Destination already has a ledger, file, or SQLite sidecar; nothing was replaced.")


def _check_snapshot(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA trusted_schema = OFF")
    for table, required in _REQUIRED_COLUMNS.items():
        kind = db.execute("SELECT type FROM sqlite_schema WHERE name = ?", (table,)).fetchone()
        columns = {row[1] for row in db.execute("SELECT * FROM pragma_table_info(?)", (table,))}
        if kind != ("table",) or not required <= columns:
            raise RecoveryError("Source is not a recognized Workbench experiment ledger.")
    if db.execute("PRAGMA integrity_check(1)").fetchall() != [("ok",)]:
        raise RecoveryError("The copied ledger failed SQLite integrity verification.")
    if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise RecoveryError("The copied ledger has inconsistent foreign keys.")
    # A historical schema may not have declared foreign keys for its catalog.
    if db.execute("""
        SELECT 1 FROM experiment_catalog c LEFT JOIN experiment_specs s USING(experiment_id)
        WHERE s.experiment_id IS NULL LIMIT 1
    """).fetchone():
        raise RecoveryError("The copied ledger contains a catalog entry without a design.")


def transfer_ledger(operation: Operation, source: Path, destination: Path, *, timeout_seconds: float = 60) -> None:
    """Publish a checked SQLite copy at a new path; never copy keys or overwrite.

    Intended for a trusted operating account on a local POSIX filesystem. The
    restore destination must be offline. No claim of backup authenticity is
    made by SQLite's structural checks.
    """
    if os.name != "posix":
        raise RecoveryError("This utility requires a local POSIX filesystem and account permissions.")
    if not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 3600:
        raise RecoveryError("The SQLite transfer timeout must be greater than zero and at most 3,600 seconds.")
    if operation not in ("backup", "restore"):
        raise RecoveryError("Choose backup or restore.")
    uid = os.getuid()
    temporary: Path | None = None
    published = False
    try:
        source = _private_path(source, uid)
        destination = _private_path(destination, uid)
        if (source if operation == "backup" else destination).name != _LEDGER_NAME:
            raise RecoveryError(f"The Workbench ledger path must end in {_LEDGER_NAME}.")
        _unoccupied(destination)
        if not _file(source, uid):
            raise RecoveryError("The source ledger or snapshot does not exist.")
        for sidecar in _sidecars(source):
            if _file(sidecar, uid) and operation == "restore":
                raise RecoveryError("A restore input must be a standalone snapshot without SQLite sidecars.")
        with tempfile.NamedTemporaryFile(prefix=".ledger-transfer-", dir=destination.parent, delete=False) as file:
            temporary = Path(file.name)
        os.chmod(temporary, 0o600)
        deadline = time.monotonic() + timeout_seconds

        def progress(_status: int, _remaining: int, _total: int) -> None:
            if time.monotonic() >= deadline:
                raise RecoveryError("SQLite transfer exceeded its deadline; retry with writes paused or review the timeout.")

        lock_wait = min(1.0, timeout_seconds)
        with closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True, timeout=lock_wait)) as origin, closing(
            sqlite3.connect(f"{temporary.as_uri()}?mode=rw", uri=True, timeout=lock_wait)
        ) as copy:
            origin.execute("PRAGMA trusted_schema = OFF")
            if operation == "restore" and origin.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                raise RecoveryError("Restore requires a standalone snapshot with DELETE journal mode.")
            origin.backup(copy, pages=128, progress=progress, sleep=0.02)
            if copy.execute("PRAGMA journal_mode = DELETE").fetchone() != ("delete",):
                raise RecoveryError("Could not make the snapshot independent of SQLite sidecars.")
            _check_snapshot(copy)
        if any(os.path.lexists(sidecar) for sidecar in _sidecars(temporary)):
            raise RecoveryError("The checked snapshot still has SQLite sidecars.")
        with temporary.open("rb") as snapshot:
            os.fsync(snapshot.fileno())
        directory = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
            _unoccupied(destination)
            # Atomic publication with an exclusive name, even if another
            # operator races the destination existence check.
            os.link(temporary, destination, follow_symlinks=False)
            published = True
            temporary.unlink()
            temporary = None
            os.fsync(directory)
        finally:
            os.close(directory)
    except FileExistsError as exc:
        raise RecoveryError("The destination appeared during publication; no existing file was replaced.") from exc
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        if published:
            raise RecoveryError("The destination was published but final durability could not be confirmed. Inspect it before retrying.") from exc
        raise RecoveryError("Could not open, copy, verify, or publish the SQLite ledger. No destination was published.") from exc
    finally:
        if temporary is not None:
            try:
                for candidate in (*_sidecars(temporary), temporary):
                    # Cleanup cannot overwrite a successful competing publication.
                    candidate.unlink(missing_ok=True)
            except OSError as exc:
                raise RecoveryError("Could not remove private staging files; inspect the destination directory before retrying.") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("backup", "restore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--timeout-seconds", type=float, default=60, help="SQLite transfer deadline, not a bound on integrity checking")
    args = parser.parse_args(argv)
    try:
        transfer_ledger(args.operation, args.source, args.destination, timeout_seconds=args.timeout_seconds)
    except RecoveryError as exc:
        print(f"Recovery check failed: {exc}", file=sys.stderr)
        return 1
    print(f"Ledger {args.operation} completed; SQLite integrity and foreign-key checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
