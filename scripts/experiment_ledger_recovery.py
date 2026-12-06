"""Back up, verify, or restore one OmniForge Workbench SQLite ledger on a private POSIX volume."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import sqlite3
import stat
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from io import BufferedReader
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
        raise RecoveryError("The ledger failed SQLite integrity verification.")
    if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise RecoveryError("The ledger has inconsistent foreign keys.")
    # A historical schema may not have declared foreign keys for its catalog.
    if db.execute("""
        SELECT 1 FROM experiment_catalog c LEFT JOIN experiment_specs s USING(experiment_id)
        WHERE s.experiment_id IS NULL LIMIT 1
    """).fetchone():
        raise RecoveryError("The ledger contains a catalog entry without a design.")


_TOKEN = re.compile(r"[0-9a-f]{64}")


def _identifier(value: object) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 256 and value == value.strip()


def _receipt_arms(experiment: object, raw: object, fingerprint: object) -> set[str]:
    """Independently check the unkeyed ordered allocation fingerprint."""
    invalid = "The ledger contains an inconsistent experiment allocation."
    if not isinstance(experiment, str) or not _identifier(experiment) or not isinstance(raw, str):
        raise RecoveryError(invalid)
    try:
        allocations = json.loads(raw)
        if not isinstance(allocations, list) or not 2 <= len(allocations) <= 100:
            raise RecoveryError(invalid)
        arms: set[str] = set()
        payload = ["omniforge-hmac-sha256-v1", experiment]
        for pair in allocations:
            if not isinstance(pair, list) or len(pair) != 2:
                raise RecoveryError(invalid)
            arm, weight = pair
            if not _identifier(arm) or arm in arms or type(weight) is not int or not 1 <= weight <= 10**9:
                raise RecoveryError(invalid)
            arms.add(arm)
            payload.extend((arm, str(weight)))
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(encoded).hexdigest() != fingerprint:
            raise RecoveryError(invalid)
        return arms
    except (ValueError, RecursionError) as exc:
        raise RecoveryError(invalid) from exc


def _canonical_receipt_time(raw: object) -> bool:
    if not isinstance(raw, str) or len(raw) != 32:
        return False
    try:
        parsed = datetime.fromisoformat(raw)
        return parsed.tzinfo is not None and parsed.astimezone(UTC).isoformat(timespec="microseconds") == raw
    except (ValueError, OverflowError):
        return False


def _check_receipts(db: sqlite3.Connection) -> None:
    """Check every primary receipt; never inspect keys or fit any report."""
    invalid = "The ledger contains inconsistent assignment or outcome receipts."
    if db.execute("""
        SELECT 1 FROM experiment_specs s LEFT JOIN experiment_catalog c ON c.experiment_id = s.experiment_id COLLATE BINARY
        WHERE c.experiment_id IS NULL LIMIT 1
    """).fetchone() or db.execute("""
        SELECT 1 FROM experiment_catalog c LEFT JOIN experiment_specs s ON s.experiment_id = c.experiment_id COLLATE BINARY
        WHERE s.experiment_id IS NULL LIMIT 1
    """).fetchone():
        raise RecoveryError("Receipt verification requires a catalog allocation for each experiment.")
    if db.execute("""
        SELECT 1 FROM experiment_events e LEFT JOIN experiment_catalog c ON c.experiment_id = e.experiment_id COLLATE BINARY
        WHERE c.experiment_id IS NULL LIMIT 1
    """).fetchone():
        raise RecoveryError(invalid)
    if db.execute("""
        SELECT 1 FROM experiment_specs GROUP BY experiment_id COLLATE BINARY HAVING COUNT(*) > 1
        UNION ALL
        SELECT 1 FROM experiment_catalog GROUP BY experiment_id COLLATE BINARY HAVING COUNT(*) > 1
        LIMIT 1
    """).fetchone():
        raise RecoveryError("The ledger contains an ambiguous experiment allocation.")
    if db.execute("""
        SELECT 1 FROM experiment_events
        GROUP BY experiment_id COLLATE BINARY, unit_token COLLATE BINARY, kind COLLATE BINARY HAVING COUNT(*) > 1 LIMIT 1
    """).fetchone() or db.execute("""
        SELECT 1 FROM experiment_events GROUP BY sequence HAVING COUNT(*) > 1 LIMIT 1
    """).fetchone():
        raise RecoveryError(invalid)
    for experiment, raw, spec_id, fingerprint in db.execute("""
        SELECT c.experiment_id, c.allocations, s.experiment_id, s.fingerprint
        FROM experiment_catalog c JOIN experiment_specs s ON s.experiment_id = c.experiment_id COLLATE BINARY
    """):
        if spec_id != experiment:
            raise RecoveryError("The ledger contains an inconsistent experiment allocation.")
        arms = _receipt_arms(experiment, raw, fingerprint)
        # Stream one design at a time. The standard schema's unique receipt
        # index serves the assignment lookup without loading all unit tokens.
        for scope, sequence, token, arm, kind, stamp, value, prior, prior_arm, prior_stamp in db.execute("""
            SELECT e.experiment_id, e.sequence, e.unit_token, e.arm, e.kind, e.event_time, e.value,
                   a.sequence, a.arm, a.event_time
            FROM experiment_events e LEFT JOIN experiment_events a
              ON e.kind = 'outcome' COLLATE BINARY AND a.experiment_id = e.experiment_id COLLATE BINARY
             AND a.unit_token = e.unit_token COLLATE BINARY AND a.kind = 'assignment' COLLATE BINARY
            WHERE e.experiment_id = ? COLLATE BINARY
        """, (experiment,)):
            if (scope != experiment or type(sequence) is not int or sequence <= 0
                    or not isinstance(token, str) or not _TOKEN.fullmatch(token)
                    or not isinstance(arm, str) or arm not in arms or not _canonical_receipt_time(stamp)):
                raise RecoveryError(invalid)
            if kind == "assignment" and value is None:
                continue
            # Both timestamps are independently checked in this stream. Once
            # canonical, lexical ordering preserves all six fractional digits.
            if (kind != "outcome" or type(value) is not int or value not in (0, 1)
                    or type(prior) is not int or prior >= sequence or prior_arm != arm
                    or not isinstance(prior_stamp, str) or prior_stamp > stamp):
                raise RecoveryError(invalid)


_CUPED_COLUMNS = {
    "experiment_cuped": {"experiment_id", "plan", "registered_at", "target"},
    "experiment_cuped_history": {"experiment_id", "unit_token"},
    "experiment_cuped_covariates": {"experiment_id", "unit_token", "value", "captured_at"},
}
_CUPED_PLAN_FIELDS = {
    "covariate_name", "closed_at", "target_assignments", "confidence", "coefficient", "center", "reference_rows", "history_digest",
}
_CUPED_INVALID = "The ledger contains inconsistent CUPED registration or covariate receipts."


def _finite_number(value: object) -> bool:
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _valid_token(value: object) -> bool:
    return isinstance(value, str) and _TOKEN.fullmatch(value) is not None


def _cuped_plan_limits(raw: object, registered: str, target: object) -> tuple[int, int]:
    """Validate stored plan shape, not the fit or the historical HMAC."""
    if not isinstance(raw, str) or not _canonical_receipt_time(registered) or type(target) is not int or not 4 <= target <= 10_000:
        raise RecoveryError(_CUPED_INVALID)
    try:
        plan = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise RecoveryError(_CUPED_INVALID) from exc
    if not isinstance(plan, dict) or plan.keys() != _CUPED_PLAN_FIELDS:
        raise RecoveryError(_CUPED_INVALID)
    name, cutoff = plan["covariate_name"], plan["closed_at"]
    confidence, reference_rows = plan["confidence"], plan["reference_rows"]
    if (not isinstance(name, str) or not 1 <= len(name) <= 96 or name != name.strip()
            or not _canonical_receipt_time(cutoff) or cutoff >= registered
            or type(plan["target_assignments"]) is not int or plan["target_assignments"] != target
            or not _finite_number(confidence) or not 0.5 < confidence < 1
            or not _finite_number(plan["coefficient"]) or not _finite_number(plan["center"])
            or type(reference_rows) is not int or not 3 <= reference_rows <= 2_000
            or not _valid_token(plan["history_digest"])):
        raise RecoveryError(_CUPED_INVALID)
    return target, reference_rows


def _check_cuped(db: sqlite3.Connection) -> None:
    """Check the pre-treatment evidence in an archive, including unused captures."""
    tables = dict(db.execute("""
        SELECT name, type FROM sqlite_schema
        WHERE name IN ('experiment_cuped', 'experiment_cuped_history', 'experiment_cuped_covariates')
    """))
    if not tables:  # A pre-CUPED archive has none of these tables.
        return
    for table, required in _CUPED_COLUMNS.items():
        if tables.get(table) != "table" or not required <= {row[1] for row in db.execute("SELECT * FROM pragma_table_info(?)", (table,))}:
            raise RecoveryError(_CUPED_INVALID)
    if db.execute("""
        SELECT 1 FROM experiment_cuped p
        LEFT JOIN experiment_catalog c ON c.experiment_id = p.experiment_id COLLATE BINARY
        WHERE c.experiment_id IS NULL OR typeof(p.experiment_id) != 'text'
        UNION ALL
        SELECT 1 FROM experiment_cuped GROUP BY experiment_id COLLATE BINARY HAVING COUNT(*) > 1
        UNION ALL
        SELECT 1 FROM experiment_cuped_history h
        LEFT JOIN experiment_cuped p ON p.experiment_id = h.experiment_id COLLATE BINARY
        WHERE p.experiment_id IS NULL OR typeof(h.experiment_id) != 'text'
        UNION ALL
        SELECT 1 FROM experiment_cuped_covariates v
        LEFT JOIN experiment_cuped p ON p.experiment_id = v.experiment_id COLLATE BINARY
        WHERE p.experiment_id IS NULL OR typeof(v.experiment_id) != 'text'
        LIMIT 1
    """).fetchone():
        raise RecoveryError(_CUPED_INVALID)
    for experiment, raw, registered, target, allocations, fingerprint in db.execute("""
        SELECT p.experiment_id, p.plan, p.registered_at, p.target, c.allocations, s.fingerprint
        FROM experiment_cuped p
        JOIN experiment_catalog c ON c.experiment_id = p.experiment_id COLLATE BINARY
        JOIN experiment_specs s ON s.experiment_id = c.experiment_id COLLATE BINARY
    """):
        if len(_receipt_arms(experiment, allocations, fingerprint)) != 2:
            raise RecoveryError(_CUPED_INVALID)
        horizon, reference_rows = _cuped_plan_limits(raw, registered, target)
        history: set[str] = set()
        for (token,) in db.execute("""
            SELECT unit_token FROM experiment_cuped_history WHERE experiment_id = ? COLLATE BINARY
        """, (experiment,)):
            if not _valid_token(token) or token in history or len(history) >= reference_rows:
                raise RecoveryError(_CUPED_INVALID)
            history.add(token)
        if len(history) != reference_rows:
            raise RecoveryError(_CUPED_INVALID)
        captures: dict[str, str] = {}
        capture_limit = max(100, 2 * horizon)
        for token, value, captured in db.execute("""
            SELECT unit_token, value, captured_at FROM experiment_cuped_covariates WHERE experiment_id = ? COLLATE BINARY
        """, (experiment,)):
            if (not _valid_token(token) or token in history or token in captures or len(captures) >= capture_limit
                    or not _finite_number(value) or not -1_000_000 <= value <= 1_000_000
                    or not _canonical_receipt_time(captured) or captured < registered):
                raise RecoveryError(_CUPED_INVALID)
            captures[token] = captured
        # Primary receipt checks already proved unique assignments and exact
        # UTC formatting. Lexical comparison preserves microsecond ordering.
        for index, (token, assigned) in enumerate(db.execute("""
            SELECT unit_token, event_time FROM experiment_events
            WHERE experiment_id = ? COLLATE BINARY AND kind = 'assignment' COLLATE BINARY
        """, (experiment,)), start=1):
            captured_at = captures.get(token)
            if index > horizon or captured_at is None or captured_at >= assigned:
                raise RecoveryError(_CUPED_INVALID)


_MONITORING_REQUIRED = {"arm", "method", "max_trials", "alpha"}
_SPRT_FIELDS = ("beta", "null_probability", "alternative_probability")
_MONITORING_INVALID = "The ledger contains an inconsistent sequential monitoring registration."


def _monitoring_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    plan = dict(pairs)
    if len(plan) != len(pairs):
        raise RecoveryError(_MONITORING_INVALID)
    return plan


def _monitoring_range(value: object, lower: float, upper: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and lower <= value <= upper


def _check_monitoring_plan(raw: object, arms: set[str]) -> None:
    """Mirror the persisted SDK plan contract without importing the runtime."""
    if not isinstance(raw, str):
        raise RecoveryError(_MONITORING_INVALID)
    try:
        plan = json.loads(raw, object_pairs_hook=_monitoring_object)
    except (ValueError, RecursionError) as exc:
        raise RecoveryError(_MONITORING_INVALID) from exc
    if (not isinstance(plan, dict) or not _MONITORING_REQUIRED <= plan.keys()
            or plan.keys() - _MONITORING_REQUIRED - set(_SPRT_FIELDS)):
        raise RecoveryError(_MONITORING_INVALID)
    arm, method, limit = plan["arm"], plan["method"], plan["max_trials"]
    if (not isinstance(arm, str) or arm not in arms or type(limit) is not int or not 1 <= limit <= 100_000
            or not _monitoring_range(plan["alpha"], 0.001, 0.5)):
        raise RecoveryError(_MONITORING_INVALID)
    beta, null, alternative = (plan.get(field) for field in _SPRT_FIELDS)
    if method == "confidence_sequence":
        if any(value is not None for value in (beta, null, alternative)):
            raise RecoveryError(_MONITORING_INVALID)
    elif method == "sprt":
        if (not _monitoring_range(beta, 0.001, 0.5) or not _monitoring_range(null, 0.000001, 0.999999)
                or not _monitoring_range(alternative, 0.000001, 0.999999) or null == alternative):
            raise RecoveryError(_MONITORING_INVALID)
    else:
        raise RecoveryError(_MONITORING_INVALID)


def _check_monitoring(db: sqlite3.Connection) -> None:
    """Validate registered designs, not statistical assumptions or live prefix states."""
    table = db.execute("""
        SELECT name, type FROM sqlite_schema WHERE name = 'experiment_monitoring' COLLATE NOCASE
    """).fetchone()
    if table is None:  # A legacy ledger need not support monitoring.
        return
    columns = {row[1] for row in db.execute("SELECT * FROM pragma_table_info('experiment_monitoring')")}
    if table != ("experiment_monitoring", "table") or not {"experiment_id", "plan"} <= columns:
        raise RecoveryError(_MONITORING_INVALID)
    if db.execute("""
        SELECT 1 FROM experiment_monitoring GROUP BY experiment_id COLLATE BINARY HAVING COUNT(*) > 1 LIMIT 1
    """).fetchone():
        raise RecoveryError(_MONITORING_INVALID)
    # CUPED table shape and scope have already been verified if present.
    if db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'experiment_cuped' AND type = 'table'").fetchone():
        if db.execute("""
            SELECT 1 FROM experiment_monitoring m JOIN experiment_cuped p
              ON p.experiment_id = m.experiment_id COLLATE BINARY LIMIT 1
        """).fetchone():
            raise RecoveryError(_MONITORING_INVALID)
    for experiment, catalog_id, plan, allocations, fingerprint in db.execute("""
        SELECT m.experiment_id, c.experiment_id, m.plan, c.allocations, s.fingerprint
        FROM experiment_monitoring m
        LEFT JOIN experiment_catalog c ON c.experiment_id = m.experiment_id COLLATE BINARY
        LEFT JOIN experiment_specs s ON s.experiment_id = c.experiment_id COLLATE BINARY
    """):
        if not isinstance(experiment, str) or experiment != catalog_id:
            raise RecoveryError(_MONITORING_INVALID)
        _check_monitoring_plan(plan, _receipt_arms(experiment, allocations, fingerprint))


def _expected_digest(expected_sha256: str | None) -> str | None:
    if expected_sha256 is None:
        return None
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise RecoveryError("An expected SHA-256 must contain exactly 64 hexadecimal digits.")
    return expected_sha256.lower()


def _require_no_sidecars(path: Path) -> None:
    if any(os.path.lexists(sidecar) for sidecar in _sidecars(path)):
        raise RecoveryError("Verification and restore require a standalone snapshot without SQLite sidecars.")


def _file_version(info: os.stat_result) -> tuple[int, int, int, int, int]:
    # Reading may update atime. Replacement, writes and inode metadata changes
    # must not be mistaken for reading the same offline artifact.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def _standalone_snapshot(path: Path, uid: int, lock_wait: float) -> Iterator[tuple[sqlite3.Connection, BufferedReader]]:
    _require_no_sidecars(path)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with open(os.open(path, flags), "rb") as snapshot:
        info = os.fstat(snapshot.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != uid:
            raise RecoveryError("The snapshot must be a regular file owned by the operating account.")
        os.set_blocking(snapshot.fileno(), True)
        version = _file_version(info)
        # A read-only SQLite connection can create -wal/-shm while opening a
        # WAL database in a writable directory. Reject WAL headers before that
        # happens. Read/write version bytes at offsets 18 and 19 are both 1
        # for rollback, 2 for WAL. pread does not move or buffer the digest input.
        header = os.pread(snapshot.fileno(), 100, 0)
        if len(header) != 100 or header[:16] != b"SQLite format 3\x00":
            raise RecoveryError("The source snapshot is not a SQLite database.")
        if header[18:20] != b"\x01\x01":
            raise RecoveryError("Verification and restore require a standalone snapshot with DELETE journal mode.")

        def check_unchanged() -> None:
            _require_no_sidecars(path)
            if (_file_version(path.lstat()) != version or _file_version(os.fstat(snapshot.fileno())) != version):
                raise RecoveryError("The offline snapshot changed during verification or restore.")

        # Keep the raw descriptor open until SQLite closes its connection:
        # POSIX record locks are released when any descriptor for its inode closes.
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=lock_wait)) as origin:
            origin.execute("PRAGMA trusted_schema = OFF")
            origin.execute("BEGIN")
            # A deferred BEGIN alone takes no read lock. Pin a read snapshot
            # before inspecting the raw bytes or reusing the connection for backup.
            origin.execute("SELECT rootpage FROM sqlite_schema LIMIT 1").fetchone()
            if origin.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                raise RecoveryError("Verification and restore require a standalone snapshot with DELETE journal mode.")
            check_unchanged()
            yield origin, snapshot
            check_unchanged()


@contextmanager
def _live_source(path: Path, lock_wait: float) -> Iterator[tuple[sqlite3.Connection, None]]:
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=lock_wait)) as origin:
        origin.execute("PRAGMA trusted_schema = OFF")
        yield origin, None


def _snapshot_digest(snapshot: BufferedReader, expected: str | None) -> str:
    observed = hashlib.file_digest(snapshot, "sha256").hexdigest()
    if expected is not None and not hmac.compare_digest(observed, expected):
        raise RecoveryError("The standalone snapshot does not match the expected SHA-256.")
    return observed


def verify_ledger_snapshot(
    source: Path, *, expected_sha256: str | None = None, check_receipts: bool = False,
) -> str:
    """Check a sealed offline snapshot without publishing a copy or inspecting keys."""
    if os.name != "posix":
        raise RecoveryError("This utility requires a local POSIX filesystem and account permissions.")
    expected = _expected_digest(expected_sha256)
    uid = os.getuid()
    try:
        source = _private_path(source, uid)
        if not _file(source, uid):
            raise RecoveryError("The source snapshot does not exist.")
        with _standalone_snapshot(source, uid, 1.0) as (origin, snapshot):
            digest = _snapshot_digest(snapshot, expected)
            _check_snapshot(origin)
            if check_receipts:
                _check_receipts(origin)
                _check_cuped(origin)
                _check_monitoring(origin)
        return digest
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        raise RecoveryError("Could not read or verify the offline SQLite snapshot.") from exc


def transfer_ledger(
    operation: Operation, source: Path, destination: Path, *, timeout_seconds: float = 60,
    expected_sha256: str | None = None, check_receipts: bool = False,
) -> None:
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
    expected = _expected_digest(expected_sha256)
    if expected is not None and operation != "restore":
        raise RecoveryError("An expected SHA-256 can only be used when restoring or verifying a standalone snapshot.")
    if check_receipts and operation != "restore":
        raise RecoveryError("Receipt checks are available when verifying or restoring a standalone snapshot.")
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
        if operation == "backup":
            for sidecar in _sidecars(source):
                _file(sidecar, uid)
        else:
            _require_no_sidecars(source)
        with tempfile.NamedTemporaryFile(prefix=".ledger-transfer-", dir=destination.parent, delete=False) as file:
            temporary = Path(file.name)
        os.chmod(temporary, 0o600)
        deadline = time.monotonic() + timeout_seconds

        def progress(_status: int, _remaining: int, _total: int) -> None:
            if time.monotonic() >= deadline:
                raise RecoveryError("SQLite transfer exceeded its deadline; retry with writes paused or review the timeout.")

        lock_wait = min(1.0, timeout_seconds)
        reader = _standalone_snapshot(source, uid, lock_wait) if operation == "restore" else _live_source(source, lock_wait)
        with reader as (origin, snapshot), closing(
            sqlite3.connect(f"{temporary.as_uri()}?mode=rw", uri=True, timeout=lock_wait)
        ) as copy:
            if expected is not None and snapshot is not None:
                _snapshot_digest(snapshot, expected)
            origin.backup(copy, pages=128, progress=progress, sleep=0.02)
            if copy.execute("PRAGMA journal_mode = DELETE").fetchone() != ("delete",):
                raise RecoveryError("Could not make the snapshot independent of SQLite sidecars.")
            if check_receipts:
                copy.execute("BEGIN")
            _check_snapshot(copy)
            if check_receipts:
                _check_receipts(copy)
                _check_cuped(copy)
                _check_monitoring(copy)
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
    parser.add_argument("operation", choices=("backup", "verify", "restore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--timeout-seconds", type=float, help="SQLite transfer deadline, not a bound on integrity checking")
    parser.add_argument("--expected-sha256", help="Snapshot digest recorded separately, for verify or restore")
    parser.add_argument("--check-receipts", action="store_true", help="Validate allocations, receipts, CUPED provenance and monitoring registrations for verify or restore")
    args = parser.parse_args(argv)
    receipt_note = "\nExperiment allocation and receipt checks passed." if args.check_receipts else ""
    try:
        if args.operation == "verify":
            if args.destination is not None or args.timeout_seconds is not None:
                parser.error("verify takes one source path and does not accept --timeout-seconds")
            digest = verify_ledger_snapshot(args.source, expected_sha256=args.expected_sha256, check_receipts=args.check_receipts)
            print(f"Ledger snapshot verified; SQLite integrity and foreign-key checks passed.{receipt_note}\nSHA-256: {digest}")
        else:
            if args.destination is None:
                parser.error("backup and restore require a destination path")
            transfer_ledger(args.operation, args.source, args.destination,
                            timeout_seconds=60 if args.timeout_seconds is None else args.timeout_seconds,
                            expected_sha256=args.expected_sha256, check_receipts=args.check_receipts)
            print(f"Ledger {args.operation} completed; SQLite integrity and foreign-key checks passed.{receipt_note}")
    except RecoveryError as exc:
        print(f"Recovery check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
