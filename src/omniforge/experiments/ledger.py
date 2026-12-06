"""Transactional assignment and primary Bernoulli outcome ledger for A/B/n."""

from __future__ import annotations

import hmac
import json
import sqlite3
from collections.abc import Iterator
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

from omniforge.core.exceptions import DataValidationError
from omniforge.experiments.cuped import (
    CupedObservation,
    CupedPlan,
    CupedRegistration,
    checked_covariate,
    cuped_unit_ref,
)
from omniforge.experiments.design import (
    ExperimentDesign,
    SampleRatioMismatch,
    _bytes,
    _key,
    _unit_digest,
    _utc,
    assign_arm,
    sample_ratio_mismatch,
)
from omniforge.experiments.monitoring import SequentialMonitoringPlan, SequentialMonitoringPrefix

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiment_specs (
  experiment_id TEXT PRIMARY KEY,
  fingerprint TEXT NOT NULL,
  key_check TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiment_catalog (
  experiment_id TEXT PRIMARY KEY REFERENCES experiment_specs(experiment_id),
  allocations TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiment_monitoring (
  experiment_id TEXT PRIMARY KEY REFERENCES experiment_specs(experiment_id),
  plan TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS experiment_monitoring_no_update BEFORE UPDATE ON experiment_monitoring
BEGIN SELECT RAISE(ABORT, 'experiment monitoring plan is immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_monitoring_no_delete BEFORE DELETE ON experiment_monitoring
BEGIN SELECT RAISE(ABORT, 'experiment monitoring plan is immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_catalog_no_update BEFORE UPDATE ON experiment_catalog
BEGIN SELECT RAISE(ABORT, 'experiment catalog is immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_catalog_no_delete BEFORE DELETE ON experiment_catalog
BEGIN SELECT RAISE(ABORT, 'experiment catalog is immutable'); END;
CREATE TABLE IF NOT EXISTS experiment_events (
  sequence INTEGER PRIMARY KEY,
  experiment_id TEXT NOT NULL REFERENCES experiment_specs(experiment_id),
  unit_token TEXT NOT NULL,
  arm TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('assignment', 'outcome')),
  event_time TEXT NOT NULL,
  value INTEGER,
  CHECK ((kind = 'assignment' AND value IS NULL) OR
         (kind = 'outcome' AND value IS NOT NULL AND value IN (0, 1))),
  UNIQUE(experiment_id, unit_token, kind)
);
CREATE INDEX IF NOT EXISTS experiment_event_order ON experiment_events(experiment_id, sequence);
CREATE INDEX IF NOT EXISTS experiment_arm_assignments ON experiment_events(experiment_id, arm, sequence)
  WHERE kind = 'assignment';
CREATE TRIGGER IF NOT EXISTS experiment_specs_no_update BEFORE UPDATE ON experiment_specs
BEGIN SELECT RAISE(ABORT, 'experiment specs are immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_specs_no_delete BEFORE DELETE ON experiment_specs
BEGIN SELECT RAISE(ABORT, 'experiment specs are immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_events_no_update BEFORE UPDATE ON experiment_events
BEGIN SELECT RAISE(ABORT, 'experiment events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS experiment_events_no_delete BEFORE DELETE ON experiment_events
BEGIN SELECT RAISE(ABORT, 'experiment events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS experiment_outcome_requires_assignment BEFORE INSERT ON experiment_events
WHEN NEW.kind = 'outcome' AND NOT EXISTS (
  SELECT 1 FROM experiment_events WHERE experiment_id = NEW.experiment_id AND unit_token = NEW.unit_token
  AND kind = 'assignment' AND arm = NEW.arm AND event_time <= NEW.event_time
)
BEGIN SELECT RAISE(ABORT, 'outcome has no matching prior assignment'); END;
"""

_CUPED_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiment_cuped (
  experiment_id TEXT PRIMARY KEY REFERENCES experiment_specs(experiment_id),
  plan TEXT NOT NULL,
  registered_at TEXT NOT NULL,
  target INTEGER NOT NULL CHECK(target BETWEEN 4 AND 10000)
);
CREATE TABLE IF NOT EXISTS experiment_cuped_history (
  experiment_id TEXT NOT NULL REFERENCES experiment_cuped(experiment_id),
  unit_token TEXT NOT NULL,
  PRIMARY KEY(experiment_id, unit_token)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS experiment_cuped_covariates (
  experiment_id TEXT NOT NULL REFERENCES experiment_cuped(experiment_id),
  unit_token TEXT NOT NULL,
  value REAL NOT NULL CHECK(value BETWEEN -1000000 AND 1000000),
  captured_at TEXT NOT NULL,
  PRIMARY KEY(experiment_id, unit_token)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS experiment_all_assignments ON experiment_events(experiment_id, sequence)
  WHERE kind = 'assignment';
CREATE TRIGGER IF NOT EXISTS experiment_cuped_no_update BEFORE UPDATE ON experiment_cuped
BEGIN SELECT RAISE(ABORT, 'CUPED plan is immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_cuped_no_delete BEFORE DELETE ON experiment_cuped
BEGIN SELECT RAISE(ABORT, 'CUPED plan is immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_cuped_history_no_update BEFORE UPDATE ON experiment_cuped_history
BEGIN SELECT RAISE(ABORT, 'CUPED historical references are immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_cuped_history_no_delete BEFORE DELETE ON experiment_cuped_history
BEGIN SELECT RAISE(ABORT, 'CUPED historical references are immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_cuped_covariate_no_update BEFORE UPDATE ON experiment_cuped_covariates
BEGIN SELECT RAISE(ABORT, 'CUPED covariates are immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_cuped_covariate_no_delete BEFORE DELETE ON experiment_cuped_covariates
BEGIN SELECT RAISE(ABORT, 'CUPED covariates are immutable'); END;
CREATE TRIGGER IF NOT EXISTS experiment_cuped_covariate_requires_unassigned_unit BEFORE INSERT ON experiment_cuped_covariates
WHEN EXISTS(SELECT 1 FROM experiment_events WHERE experiment_id=NEW.experiment_id AND unit_token=NEW.unit_token AND kind='assignment')
  OR EXISTS(SELECT 1 FROM experiment_cuped_history WHERE experiment_id=NEW.experiment_id AND unit_token=NEW.unit_token)
BEGIN SELECT RAISE(ABORT, 'CUPED covariate requires a disjoint unassigned unit'); END;
CREATE TRIGGER IF NOT EXISTS experiment_cuped_assignment_requires_covariate BEFORE INSERT ON experiment_events
WHEN NEW.kind='assignment' AND EXISTS(SELECT 1 FROM experiment_cuped WHERE experiment_id=NEW.experiment_id)
 AND (NOT EXISTS(SELECT 1 FROM experiment_cuped_covariates WHERE experiment_id=NEW.experiment_id
                 AND unit_token=NEW.unit_token AND captured_at<NEW.event_time)
      OR EXISTS(SELECT 1 FROM experiment_cuped_history WHERE experiment_id=NEW.experiment_id AND unit_token=NEW.unit_token)
      OR (SELECT COUNT(*) FROM experiment_events WHERE experiment_id=NEW.experiment_id AND kind='assignment')
          >= (SELECT target FROM experiment_cuped WHERE experiment_id=NEW.experiment_id))
BEGIN SELECT RAISE(ABORT, 'CUPED assignment requires a prior covariate and open enrollment'); END;
"""

_SELECT = "SELECT sequence, unit_token, arm, kind, event_time, value FROM experiment_events"


class ExperimentConflictError(DataValidationError):
    """A write or reopen conflicts with an immutable experiment record."""


class ExperimentStorageError(DataValidationError):
    """Persistent experiment data could not be read or written safely."""


@dataclass(frozen=True, slots=True)
class ExperimentEvent:
    sequence: int
    unit_token: str
    arm: str
    kind: Literal["assignment", "outcome"]
    event_time: datetime
    value: int | None


@dataclass(frozen=True, slots=True)
class ArmSummary:
    arm: str
    assigned: int
    observed: int
    successes: int


@dataclass(frozen=True, slots=True)
class ExperimentSummarySnapshot:
    """Validated arm counts and optional CUPED horizon from one committed view."""

    arms: tuple[ArmSummary, ...]
    cuped_target: int | None


def _event(row: sqlite3.Row) -> ExperimentEvent:
    return ExperimentEvent(row["sequence"], row["unit_token"], row["arm"],
                           cast(Literal["assignment", "outcome"], row["kind"]),
                           datetime.fromisoformat(row["event_time"]), row["value"])


@contextmanager
def _open(path: Path, mode: Literal["ro", "rw", "rwc"]) -> Iterator[sqlite3.Connection]:
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA recursive_triggers = ON")
            yield db
    except sqlite3.Error as exc:
        raise ExperimentStorageError("Could not complete the experiment ledger transaction.") from exc


def _has_catalog(db: sqlite3.Connection) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'experiment_catalog'").fetchone() is not None


def _catalog_design(experiment_id: str, raw: str, fingerprint: str) -> ExperimentDesign:
    try:
        decoded = json.loads(raw)
        if not isinstance(decoded, list) or any(not isinstance(pair, list) or len(pair) != 2 for pair in decoded):
            raise ValueError
        design = ExperimentDesign(experiment_id, tuple((row[0], row[1]) for row in decoded))
        if design.fingerprint != fingerprint:
            raise ValueError
        return design
    except (ValueError, TypeError, DataValidationError) as exc:
        raise ExperimentStorageError("The registered experiment design is unavailable or inconsistent.") from exc


def _cuped_capture_time(raw: str) -> datetime:
    try:
        return _utc(datetime.fromisoformat(raw))
    except (TypeError, ValueError, OverflowError, DataValidationError) as exc:
        raise ExperimentStorageError("CUPED capture time is unavailable or inconsistent.") from exc


def _receipt_time(raw: str) -> datetime:
    """Read the exact UTC representation emitted by the event and covariate writers."""
    parsed = _utc(datetime.fromisoformat(raw))
    if parsed.isoformat(timespec="microseconds") != raw:
        raise DataValidationError("Experiment receipt timestamp is not canonical UTC.")
    return parsed


def _monitoring_outcome(row: sqlite3.Row) -> int | None:
    """Distinguish an absent outcome from an invalid receipt on a consumed row."""
    try:
        assigned = _receipt_time(row["assigned_at"])
        if row["assignment_value"] is not None:
            raise DataValidationError("Experiment assignment cannot carry an outcome value.")
        if row["outcome_sequence"] is None:
            return None
        value = row["value"]
        if (type(value) is not int or value not in (0, 1) or row["outcome_arm"] != row["assignment_arm"]
                or row["outcome_sequence"] <= row["assignment_sequence"] or _receipt_time(row["observed_at"]) < assigned):
            raise DataValidationError("Experiment outcome does not match its assignment.")
        return value
    except (TypeError, ValueError, OverflowError, DataValidationError) as exc:
        raise ExperimentStorageError("Sequential event provenance is unavailable or inconsistent.") from exc


def _monitoring_plan(db: sqlite3.Connection, design: ExperimentDesign) -> SequentialMonitoringPlan | None:
    if db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'experiment_monitoring'").fetchone() is None:
        return None  # A ledger created before monitoring was supported.
    row = db.execute("SELECT plan FROM experiment_monitoring WHERE experiment_id = ?", (design.experiment_id,)).fetchone()
    if row is None:
        return None
    try:
        plan = SequentialMonitoringPlan(**json.loads(row["plan"]))
        if plan.arm not in dict(design.allocations):
            raise ValueError
        return plan
    except (TypeError, ValueError, OverflowError, DataValidationError) as exc:
        raise ExperimentStorageError("The registered sequential monitoring plan is unavailable or inconsistent.") from exc


@dataclass(frozen=True, slots=True)
class CupedSnapshot:
    plan: CupedPlan
    assigned: int
    observed: int
    reference_tokens: frozenset[str]
    rows: tuple[CupedObservation, ...]


def _cuped_plan(db: sqlite3.Connection, design: ExperimentDesign) -> tuple[CupedPlan, datetime] | None:
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiment_cuped'").fetchone() is None:
        return None
    row = db.execute("SELECT plan,registered_at,target FROM experiment_cuped WHERE experiment_id=?", (design.experiment_id,)).fetchone()
    if row is None:
        return None
    try:
        content = json.loads(row["plan"])
        content["closed_at"] = _utc(datetime.fromisoformat(content["closed_at"]))
        registered = _utc(datetime.fromisoformat(row["registered_at"]))
        plan = CupedPlan(**content)
        if len(design.allocations) != 2 or plan.closed_at >= registered or plan.target_assignments != row["target"]:
            raise ValueError
        return plan, registered
    except (ValueError, TypeError, KeyError, OverflowError, DataValidationError) as exc:
        raise ExperimentStorageError("The registered CUPED plan is unavailable or inconsistent.") from exc


class ExperimentLedger:
    """Local SDK ledger: sticky routing, immutable configuration, binary outcomes.

    A service must supply a protected path, secret key, authorization, and
    consent/data-retention policy. Triggers guard routine writes; this is not
    a tamper-proof audit store against an administrator with database access.
    One experiment version is fixed per ID. Using a new key or allocation
    requires a new ID; never rotate a live experiment's assignment key.
    """

    def __init__(
        self, path: str | Path, design: ExperimentDesign, *, key: bytes, create: bool = True,
        monitoring: SequentialMonitoringPlan | None = None, cuped: CupedRegistration | None = None,
    ) -> None:
        _key(key)
        if monitoring is not None and (not create or monitoring.arm not in dict(design.allocations)):
            raise DataValidationError("Monitoring can only be registered for an arm in a new design.")
        if cuped is not None and (not create or monitoring is not None):
            raise DataValidationError("Fixed-horizon CUPED must be registered on a new experiment without sequential monitoring.")
        frozen = cuped.freeze(design, key) if cuped is not None else None
        self._path = Path(path).resolve()
        self._design = design
        self._key = key
        fingerprint = design.fingerprint
        key_check = hmac.digest(key, _bytes(["ledger-key-check-v1", design.experiment_id]), "sha256").hex()
        with self._connect(mode="rwc" if create else "ro") as db:
            if create:
                db.executescript(_SCHEMA + _CUPED_SCHEMA)
                db.execute("BEGIN IMMEDIATE")
                created = db.execute("INSERT OR IGNORE INTO experiment_specs VALUES (?, ?, ?)",
                                     (design.experiment_id, fingerprint, key_check)).rowcount == 1
                if created and frozen is not None:
                    plan, tokens = frozen
                    registered = datetime.now(UTC)
                    if plan.closed_at >= registered:
                        raise DataValidationError("The historical reference must close strictly before CUPED registration.")
                    plan_data = {**asdict(plan), "closed_at": plan.closed_at.isoformat(timespec="microseconds")}
                    db.execute("INSERT INTO experiment_cuped VALUES (?, ?, ?, ?)",
                               (design.experiment_id, json.dumps(plan_data, separators=(",", ":")),
                                registered.isoformat(timespec="microseconds"), plan.target_assignments))
                    db.executemany("INSERT INTO experiment_cuped_history VALUES (?, ?)",
                                   ((design.experiment_id, token) for token in tokens))
                if created and monitoring is not None:
                    db.execute("INSERT INTO experiment_monitoring VALUES (?, ?)",
                               (design.experiment_id, json.dumps(asdict(monitoring), separators=(",", ":"))))
            stored = db.execute("SELECT fingerprint, key_check FROM experiment_specs WHERE experiment_id = ?",
                                (design.experiment_id,)).fetchone()
            if stored is None or stored["fingerprint"] != fingerprint or not hmac.compare_digest(stored["key_check"], key_check):
                raise ExperimentConflictError("The experiment ID already has a different allocation or assignment key.")
            if create:
                stored_cuped = _cuped_plan(db, design)
                if (stored_cuped[0] if stored_cuped else None) != (frozen[0] if frozen else None):
                    raise ExperimentConflictError("The experiment ID already has a different CUPED plan or reference cohort.")
                if _monitoring_plan(db, design) != monitoring:
                    raise ExperimentConflictError("The experiment ID already has a different monitoring plan.")
                db.execute("INSERT OR IGNORE INTO experiment_catalog VALUES (?, ?)",
                           (design.experiment_id, json.dumps(design.allocations, separators=(",", ":"))))
            row = db.execute("SELECT allocations FROM experiment_catalog WHERE experiment_id = ?",
                             (design.experiment_id,)).fetchone()
            if row is None or _catalog_design(design.experiment_id, row["allocations"], fingerprint) != design:
                raise ExperimentStorageError("The registered experiment design is unavailable or inconsistent.")

    @staticmethod
    def get_design(path: str | Path, experiment_id: str) -> ExperimentDesign | None:
        """Look up a previously registered design without creating any storage."""
        resolved = Path(path).resolve()
        if not resolved.is_file():
            return None
        with _open(resolved, "ro") as db:
            if not _has_catalog(db):
                return None
            row = db.execute("""
                SELECT experiment_id, allocations, fingerprint
                FROM experiment_catalog JOIN experiment_specs USING(experiment_id) WHERE experiment_id = ?
            """, (experiment_id,)).fetchone()
            return None if row is None else _catalog_design(row["experiment_id"], row["allocations"], row["fingerprint"])

    @staticmethod
    def list_designs(path: str | Path, *, after: str = "", limit: int = 25) -> tuple[ExperimentDesign, ...]:
        """List registered designs in ID order with an exclusive cursor."""
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 101:
            raise DataValidationError("Experiment design page size must be between 1 and 101.")
        resolved = Path(path).resolve()
        if not resolved.is_file():
            return ()
        with _open(resolved, "ro") as db:
            if not _has_catalog(db):
                return ()
            rows = db.execute("""
                SELECT experiment_id, allocations, fingerprint
                FROM experiment_catalog JOIN experiment_specs USING(experiment_id)
                WHERE experiment_id > ? ORDER BY experiment_id LIMIT ?
            """, (after, limit)).fetchall()
            return tuple(_catalog_design(row["experiment_id"], row["allocations"], row["fingerprint"]) for row in rows)

    def _connect(self, mode: Literal["ro", "rw", "rwc"] = "rw") -> AbstractContextManager[sqlite3.Connection]:
        return _open(self._path, mode)

    def _one(self, db: sqlite3.Connection, token: str, kind: str) -> ExperimentEvent | None:
        row = db.execute(f"{_SELECT} WHERE experiment_id = ? AND unit_token = ? AND kind = ?",
                         (self._design.experiment_id, token, kind)).fetchone()
        return None if row is None else _event(row)

    def _assignment_count(self, db: sqlite3.Connection) -> int:
        return cast(int, db.execute("SELECT COUNT(*) FROM experiment_events WHERE experiment_id=? AND kind='assignment'",
                                    (self._design.experiment_id,)).fetchone()[0])

    def capture_covariate(self, unit_id: str, value: float) -> datetime:
        """Record one value by the server clock before revealing this unit's arm."""
        token = _unit_digest(self._design, self._key, cuped_unit_ref(unit_id))
        value = checked_covariate(value)
        experiment = self._design.experiment_id
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            configured = _cuped_plan(db, self._design)
            if configured is None:
                raise ExperimentConflictError("This experiment has no registered CUPED plan.")
            plan, registered = configured
            row = db.execute("SELECT value,captured_at FROM experiment_cuped_covariates WHERE experiment_id=? AND unit_token=?",
                             (experiment, token)).fetchone()
            if row is not None:
                if row["value"] != value:
                    raise ExperimentConflictError("The pre-assignment CUPED covariate is immutable.")
                return _cuped_capture_time(row["captured_at"])
            if self._one(db, token, "assignment") is not None:
                raise ExperimentConflictError("CUPED covariates cannot be added after assignment.")
            if db.execute("SELECT 1 FROM experiment_cuped_history WHERE experiment_id=? AND unit_token=?", (experiment, token)).fetchone():
                raise ExperimentConflictError("Historical reference units cannot enter this CUPED experiment.")
            if self._assignment_count(db) >= plan.target_assignments:
                raise ExperimentConflictError("The registered CUPED enrollment is closed.")
            count = db.execute("SELECT COUNT(*) FROM experiment_cuped_covariates WHERE experiment_id=?", (experiment,)).fetchone()[0]
            if count >= max(100, 2 * plan.target_assignments):
                raise ExperimentConflictError("The limit for pre-logged CUPED covariates has been reached; use an eligible pre-logged unit.")
            time = datetime.now(UTC)
            if time < registered:
                raise ExperimentConflictError("The server clock precedes registration; retry later.")
            db.execute("INSERT INTO experiment_cuped_covariates VALUES (?, ?, ?, ?)",
                       (experiment, token, value, time.isoformat(timespec="microseconds")))
            return time

    def cuped_target(self) -> int | None:
        with self._connect("ro") as db:
            plan = _cuped_plan(db, self._design)
            return plan[0].target_assignments if plan else None

    def cuped_snapshot(self) -> CupedSnapshot | None:
        """Read one bounded transaction; observations are withheld until the fixed horizon is complete."""
        experiment = self._design.experiment_id
        with self._connect("ro") as db:
            db.execute("BEGIN")
            configured = _cuped_plan(db, self._design)
            if configured is None:
                return None
            plan, registered = configured
            assigned = self._assignment_count(db)
            if assigned > plan.target_assignments:
                raise ExperimentStorageError("CUPED enrollment exceeds the registered horizon.")
            # Validate counts even before the report can release any covariates
            # or fitted result, within this same committed read transaction.
            observed = sum(arm.observed for arm in self._summary_arms(db))
            if observed < plan.target_assignments:
                return CupedSnapshot(plan, assigned, observed, frozenset(), ())
            tokens = frozenset(row[0] for row in db.execute("SELECT unit_token FROM experiment_cuped_history WHERE experiment_id=? LIMIT ?",
                                                           (experiment, plan.reference_rows + 1)))
            if len(tokens) != plan.reference_rows:
                raise ExperimentStorageError("The CUPED reference cohort is unavailable or inconsistent.")
            rows: list[CupedObservation] = []
            for row in db.execute("""
                SELECT a.unit_token,a.arm,a.event_time,o.value AS outcome,o.arm AS outcome_arm,c.value,c.captured_at
                FROM experiment_events a
                LEFT JOIN experiment_events o ON (a.experiment_id,a.unit_token)=(o.experiment_id,o.unit_token) AND o.kind='outcome'
                LEFT JOIN experiment_cuped_covariates c ON (a.experiment_id,a.unit_token)=(c.experiment_id,c.unit_token)
                WHERE a.experiment_id=? AND a.kind='assignment' ORDER BY a.sequence LIMIT ?
            """, (experiment, plan.target_assignments + 1)):
                try:
                    captured = _receipt_time(row["captured_at"])
                    assigned_at = _receipt_time(row["event_time"])
                    if (row["outcome"] not in (0, 1) or row["arm"] != row["outcome_arm"] or row["arm"] not in dict(self._design.allocations)
                            or not registered <= captured < assigned_at or row["unit_token"] in tokens):
                        raise ValueError
                    rows.append(CupedObservation(row["unit_token"], row["arm"], row["outcome"], checked_covariate(row["value"]), captured, assigned_at))
                except (TypeError, ValueError, OverflowError, DataValidationError) as exc:
                    raise ExperimentStorageError("CUPED event provenance is unavailable or inconsistent.") from exc
            if len(rows) != plan.target_assignments:
                raise ExperimentStorageError("The CUPED analysis population is unavailable or inconsistent.")
            return CupedSnapshot(plan, assigned, observed, tokens, tuple(rows))

    def assign(self, unit_id: str, *, assigned_at: datetime | None = None) -> ExperimentEvent:
        """Atomically create an assignment or return the unit's original event."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            configured = _cuped_plan(db, self._design)
            if configured is not None:
                if assigned_at is not None:
                    raise ExperimentConflictError("CUPED assignment time is set by the server.")
                unit_id = cuped_unit_ref(unit_id)
            token = _unit_digest(self._design, self._key, unit_id)
            existing = self._one(db, token, "assignment")
            if existing is not None:
                return existing
            arm = assign_arm(self._design, self._key, unit_id)
            time = _utc(assigned_at) if assigned_at is not None else datetime.now(UTC)
            if configured is not None:
                plan, registered = configured
                if self._assignment_count(db) >= plan.target_assignments:
                    raise ExperimentConflictError("The registered CUPED enrollment is closed.")
                row = db.execute("SELECT captured_at FROM experiment_cuped_covariates WHERE experiment_id=? AND unit_token=?",
                                 (self._design.experiment_id, token)).fetchone()
                if row is None or not registered <= _cuped_capture_time(row["captured_at"]) < time:
                    raise ExperimentConflictError("A server-recorded CUPED covariate must precede assignment.")
            row = db.execute("""
                INSERT INTO experiment_events (experiment_id, unit_token, arm, kind, event_time)
                VALUES (?, ?, ?, 'assignment', ?) RETURNING sequence, unit_token, arm, kind, event_time, value
            """, (self._design.experiment_id, token, arm, time.isoformat(timespec="microseconds"))).fetchone()
            return _event(row)

    def record_outcome(self, unit_id: str, value: bool | int, *, observed_at: datetime | None = None) -> ExperimentEvent:
        """Record one binary outcome, optionally with an explicitly observed time.

        Server-clock calls can repeat an identical binary value without
        replacing its original time; explicit timestamps must also match.
        """
        if not isinstance(value, (bool, int)) or value not in (0, 1):
            raise DataValidationError("The primary experiment outcome must be binary.")
        explicit_time = _utc(observed_at) if observed_at is not None else None
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if _cuped_plan(db, self._design) is not None:
                if explicit_time is not None:
                    raise ExperimentConflictError("CUPED outcome time is set by the server.")
                unit_id = cuped_unit_ref(unit_id)
            token = _unit_digest(self._design, self._key, unit_id)
            assignment = self._one(db, token, "assignment")
            if assignment is None:
                raise ExperimentConflictError("An outcome requires an existing assignment.")
            previous = self._one(db, token, "outcome")
            if previous is not None:
                if previous.value != int(value) or (explicit_time is not None and previous.event_time != explicit_time):
                    raise ExperimentConflictError("An outcome was already recorded and cannot be changed.")
                return previous
            time = explicit_time if explicit_time is not None else datetime.now(UTC)
            if time < assignment.event_time:
                raise ExperimentConflictError("An outcome cannot precede its assignment.")
            row = db.execute("""
                INSERT INTO experiment_events (experiment_id, unit_token, arm, kind, event_time, value)
                VALUES (?, ?, ?, 'outcome', ?, ?) RETURNING sequence, unit_token, arm, kind, event_time, value
            """, (self._design.experiment_id, token, assignment.arm, time.isoformat(timespec="microseconds"),
                  int(value))).fetchone()
            return _event(row)

    def events(self, *, after: int = 0, limit: int = 1000) -> tuple[ExperimentEvent, ...]:
        """Return a sequence-ordered event page for this experiment only."""
        if not isinstance(after, int) or not isinstance(limit, int) or not 0 <= after < 2**63 or not 1 <= limit <= 10000:
            raise DataValidationError("Invalid experiment event page bounds.")
        with self._connect("ro") as db:
            rows = db.execute(f"{_SELECT} WHERE experiment_id = ? AND sequence > ? ORDER BY sequence LIMIT ?",
                              (self._design.experiment_id, after, limit)).fetchall()
            return tuple(_event(row) for row in rows)

    def _summary_arms(self, db: sqlite3.Connection) -> tuple[ArmSummary, ...]:
        # Marginals alone cannot establish a complete outcome cohort: two
        # receipts can swap arms without changing either arm's denominator.
        # Validate the same fixed-width UTC format written by the SDK before
        # comparing timestamps lexically, preserving all six fractional digits.
        rows = db.execute("""
            SELECT e.arm, SUM(e.kind = 'assignment') AS assigned, SUM(e.kind = 'outcome') AS observed,
                   SUM(e.kind = 'outcome' AND e.value = 1) AS successes,
                   SUM(CASE
                       WHEN typeof(e.event_time) <> 'text' OR instr(e.event_time, char(0)) > 0
                            OR e.event_time NOT GLOB
                               '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-2][0-9]:[0-5][0-9]:[0-5][0-9].[0-9][0-9][0-9][0-9][0-9][0-9]+00:00'
                            OR substr(e.event_time, 1, 4) = '0000' OR substr(e.event_time, 12, 2) > '23'
                            OR date(substr(e.event_time, 1, 10), '+0 days') IS NOT substr(e.event_time, 1, 10) THEN 1
                       WHEN e.kind = 'assignment' AND e.value IS NULL THEN 0
                       WHEN e.kind = 'outcome' AND typeof(e.value) = 'integer' AND e.value IN (0, 1)
                            AND a.arm = e.arm AND a.sequence < e.sequence AND a.event_time <= e.event_time THEN 0
                       ELSE 1 END) AS invalid
            FROM experiment_events AS e
            LEFT JOIN experiment_events AS a
              ON e.kind = 'outcome' AND a.experiment_id = e.experiment_id AND a.unit_token = e.unit_token AND a.kind = 'assignment'
            WHERE e.experiment_id = ? GROUP BY e.arm
        """, (self._design.experiment_id,)).fetchall()
        data = {row["arm"]: row for row in rows}
        if data.keys() - dict(self._design.allocations).keys() or any(row["invalid"] for row in rows):
            raise ExperimentStorageError("Experiment assignment and outcome receipts are inconsistent.")
        return tuple(ArmSummary(arm, data[arm]["assigned"], data[arm]["observed"], data[arm]["successes"])
                     if arm in data else ArmSummary(arm, 0, 0, 0) for arm, _ in self._design.allocations)

    def summary_snapshot(self) -> ExperimentSummarySnapshot:
        """Check receipt provenance and the registered horizon in one read transaction."""
        with self._connect("ro") as db:
            db.execute("BEGIN")
            configured = _cuped_plan(db, self._design)
            arms = self._summary_arms(db)
            target = configured[0].target_assignments if configured else None
            if target is not None and sum(arm.assigned for arm in arms) > target:
                raise ExperimentStorageError("Experiment enrollment exceeds the registered CUPED horizon.")
            return ExperimentSummarySnapshot(arms, target)

    def summary(self) -> tuple[ArmSummary, ...]:
        """Report assigned and observed counts separately; missing is never a failure."""
        return self.summary_snapshot().arms

    def monitoring_prefix(self) -> SequentialMonitoringPrefix | None:
        """Read the registered arm's contiguous outcome prefix, never skipping gaps.

        Assignment sequence, not outcome arrival or wall time, defines order.
        The query streams rows from a single SQLite read snapshot and stops at
        the first missing outcome or the immutable trial limit.
        """
        with self._connect("ro") as db:
            db.execute("BEGIN")
            plan = _monitoring_plan(db, self._design)
            if plan is None:
                return None
            rows = db.execute("""
                SELECT a.sequence AS assignment_sequence, a.arm AS assignment_arm, a.event_time AS assigned_at,
                       a.value AS assignment_value, o.sequence AS outcome_sequence, o.arm AS outcome_arm,
                       o.event_time AS observed_at, o.value
                FROM experiment_events AS a
                LEFT JOIN experiment_events AS o
                  ON o.experiment_id = a.experiment_id AND o.unit_token = a.unit_token AND o.kind = 'outcome'
                WHERE a.experiment_id = ? AND a.kind = 'assignment' AND a.arm = ?
                ORDER BY a.sequence LIMIT ?
            """, (self._design.experiment_id, plan.arm, plan.max_trials))
            values: list[int] = []
            for row in rows:
                value = _monitoring_outcome(row)
                if value is None:
                    return SequentialMonitoringPrefix(plan, tuple(values), "blocked_by_missing_outcome")
                values.append(value)
            state: Literal["accepting", "trial_limit_reached"] = "trial_limit_reached" if len(values) == plan.max_trials else "accepting"
            return SequentialMonitoringPrefix(plan, tuple(values), state)

    def srm(self) -> SampleRatioMismatch:
        return sample_ratio_mismatch(self._design, {arm.arm: arm.assigned for arm in self.summary()})
