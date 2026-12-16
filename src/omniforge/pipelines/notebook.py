"""Confined notebook cells and CRDT-collaborative sessions (Phase 4, B24).

The audit recorded "no notebook kernel / CRDT collaboration". Both are features where the naive
implementation is actively dangerous, so the design starts from the failure modes:

**Notebook cells.** A "SQL cell" that executes arbitrary text in the user's process is a remote code
execution primitive with a friendly name. This module executes cells against a *fixed, in-memory*
DuckDB connection configured with external access and automatic extension loading disabled, built from caller-supplied frames, under layered restrictions:

1. A statement allow-list checked on a **tokenised** statement, not on a substring search of the raw
   text, so a ``DELETE`` inside a string literal or a comment is not mistaken for a statement and a
   statement hidden after a ``;`` is not missed.
2. A single-statement rule, so ``select 1; drop table t`` cannot smuggle a second statement.
3. DuckDB's ``enable_external_access`` is explicitly disabled and verified on connection start;
   automatic extension loading/installation is disabled as well. This is an engine-level backstop,
   not a substitute for a process/container boundary.
4. A row cap enforced while fetching bounds returned rows, but the query runs without an injected
   SQL ``LIMIT`` and may consume CPU or intermediate memory before fetching. The connection also uses
   one execution thread and a 256 MiB DuckDB memory limit; this is not an operating-system sandbox or
   a hard CPU deadline.

Reference tables are registered as **copies**, and :class:`CellSession.close` releases them. An
in-memory connection is *not* by itself a sandbox -- ``select * from read_csv_auto('/etc/passwd')``
works against an in-memory database -- so the filesystem- and network-reading table functions are
blocked by name. That is an allow-list of one blocked set, and it is stated as such: it stops the
functions this module knows about, and a DuckDB release that renames one would need this list
updated. The defence in depth is that cells cannot create objects, so a blocked function cannot be
reached through a user-defined alias.

**Collaborative sessions.** Text convergence is a sequence CRDT rather than last-write-wins. LWW is
easier to write and wrong: two users typing in different paragraphs is the normal case, and LWW
silently discards one of them. The CRDT here is a **RGA-style sequence** with:

* Totally ordered positions (``(counter, site)``), so concurrent inserts at the same index cannot
  tie -- the tie-break is by site identifier, which is arbitrary but *consistent* on every replica.
* Tombstones rather than splicing, so a delete and a concurrent insert into the deleted region both
  survive and converge.
* Idempotent, commutative, associative merges, which is what makes the state converge regardless of
  message order or duplication. Tested by applying the same operations in every permutation and
  asserting one final string.
* Revocation: a revoked site's *future* operations are refused, but operations it already produced
  remain in history. Removing them would let one user rewrite history by revoking another.
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from omniforge.core.exceptions import OmniForgeError
from omniforge.core.utils import to_json_safe


class NotebookError(OmniForgeError):
    """Base class for notebook-cell failures."""

    default_error_code = "OmniForge-NOTEBOOK-001"


class UnsafeCellError(NotebookError):
    """Raised when a cell contains something other than one read-only statement."""

    default_error_code = "OmniForge-NOTEBOOK-002"


class CellLimitError(NotebookError):
    """Raised when a cell would exceed its row or cell budget."""

    default_error_code = "OmniForge-NOTEBOOK-003"


class SessionError(OmniForgeError):
    """Base class for collaborative-session failures."""

    default_error_code = "OmniForge-CRDT-001"


class RevokedSiteError(SessionError):
    """Raised when a revoked site tries to contribute a new operation."""

    default_error_code = "OmniForge-CRDT-002"


class StaleRevisionError(SessionError):
    """Raised when an operation cites a parent the session has never seen."""

    default_error_code = "OmniForge-CRDT-003"


# ------------------------------------------------------------------------------------------------
# Notebook cells
# ------------------------------------------------------------------------------------------------

#: Statements a cell may contain. ``WITH`` and ``TABLE`` are included because analytical queries
#: routinely start with a CTE; ``TABLE t`` is shorthand for ``SELECT * FROM t`` in DuckDB.
_ALLOWED_STATEMENTS = frozenset(
    {"select", "with", "table", "describe", "summarize", "explain", "pivot", "unpivot", "from"}
)

#: Words that indicate a mutating or otherwise unsafe construct anywhere in the statement.
#: Checked as whole tokens, so ``delete_count`` as a column name does not trip the ``delete`` rule
#: while ``delete from t`` does.
_FORBIDDEN_TOKENS = frozenset(
    {
        "insert", "update", "delete", "drop", "create", "alter", "attach", "detach",
        "copy", "export", "import", "install", "load", "pragma", "set", "call", "vacuum",
        "checkpoint", "merge", "truncate", "grant", "revoke", "use",
    }
)

#: Table functions that touch the filesystem, the network, or the environment. An in-memory DuckDB
#: connection is *not* a sandbox: ``select * from read_csv_auto('/etc/passwd')`` succeeds. Blocking
#: these by name is therefore load-bearing, not belt-and-braces.
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        "query", "query_table", "current_setting", "getvariable",
        "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto", "read_text",
        "read_blob", "read_ndjson", "read_ndjson_auto", "parquet_scan", "csv_scan",
        "glob", "sniff_csv", "read_xlsx", "read_arrow", "read_ipc", "delta_scan", "iceberg_scan",
        "sqlite_scan", "postgres_scan", "mysql_scan", "httpfs", "url_encode",
    }
)

_DOLLAR = re.compile(r"\$(?:[a-zA-Z_][a-zA-Z_0-9]*)?\$")


def _scan_sql(sql: str) -> tuple[str, str]:
    """Produce executable SQL and its validation skeleton in the same lexical pass."""
    code: list[str] = []
    skeleton: list[str] = []
    i = 0
    while i < len(sql):
        start = i
        if sql.startswith("--", i):
            i = sql.find("\n", i + 2)
            if i < 0:
                break
            code.append(" ")
            skeleton.append(" ")
            continue
        if sql.startswith("/*", i):
            depth = 1
            i += 2
            while depth and i < len(sql):
                if sql.startswith("/*", i):
                    depth += 1
                    i += 2
                elif sql.startswith("*/", i):
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth:
                raise UnsafeCellError("Unterminated SQL comment.")
            code.append(" ")
            skeleton.append(" ")
            continue
        char = sql[i]
        if char in ("'", '"'):
            i += 1
            while i < len(sql):
                if sql[i] != char:
                    i += 1
                elif sql.startswith(char * 2, i):
                    i += 2
                else:
                    i += 1
                    break
            else:
                raise UnsafeCellError("Unterminated quoted SQL token.")
            body = sql[start + 1:i - 1].lower()
            if char == '"' and (body in _FORBIDDEN_FUNCTIONS or body.startswith(("duckdb_", "pragma_"))):
                raise UnsafeCellError("Restricted quoted SQL identifier.")
            token = "«str»" if char == "'" else "«ident»"
        elif char == "$" and (tag := _DOLLAR.match(sql, i)):
            if i and (sql[i-1].isalnum() or sql[i-1] in "_$"):
                raise UnsafeCellError("Dollar quoting requires a token boundary.")
            end = sql.find(tag[0], tag.end())
            if end < 0:
                raise UnsafeCellError("Unterminated SQL dollar string.")
            i = end + len(tag[0])
            token = "«str»"
        else:
            token = char
            i += 1
        code.append(sql[start:i])
        skeleton.append(token)
    return "".join(code).strip(), "".join(skeleton).strip()


def skeletonize(sql: str) -> str:
    """Mask quoted tokens and comments for statement classification."""
    return _scan_sql(sql)[1]


def validate_cell_sql(sql: str) -> str:
    """Validate a cell's SQL and return the statement to execute.

    Raises:
        UnsafeCellError: on an empty cell, a multi-statement cell, a statement whose leading keyword
            is not read-only, or a forbidden keyword anywhere in the code portion.
    """
    if not sql or not sql.strip():
        raise UnsafeCellError("A cell needs a statement.")

    code, skeleton = _scan_sql(sql)
    if not code:
        raise UnsafeCellError("A cell needs a statement.")

    # Semicolons inside string literals became placeholders, so any remaining ';' is a real
    # statement separator. A trailing semicolon is harmless; a second statement is not.
    statements = [part.strip() for part in _split_statements(skeleton) if part.strip()]
    if len(statements) != 1:
        raise UnsafeCellError(
            "A cell must contain exactly one statement.",
            suggestions=["Split the cell, or use a CTE."],
            context={"statement_count": len(statements)},
        )

    statement = statements[0]
    leading = statement.split(None, 1)[0].lower() if statement.split() else ""
    if leading not in _ALLOWED_STATEMENTS:
        raise UnsafeCellError(
            f"Cells may only contain read-only statements; {leading!r} is not one.",
            suggestions=[f"Allowed leading keywords: {sorted(_ALLOWED_STATEMENTS)}"],
            context={"leading_keyword": leading},
        )

    tokens = set(re.findall(r"[a-z_]+", statement.lower()))
    forbidden = sorted(tokens & _FORBIDDEN_TOKENS)
    if forbidden:
        raise UnsafeCellError(
            f"The cell contains forbidden keyword(s): {forbidden}.",
            suggestions=["Notebook cells are read-only; mutate data through a governed job."],
            context={"forbidden": forbidden},
        )
    unsafe_functions = sorted((tokens & _FORBIDDEN_FUNCTIONS) | {t for t in tokens if t.startswith(("duckdb_", "pragma_"))})
    if unsafe_functions:
        raise UnsafeCellError(
            f"The cell calls filesystem or network function(s): {unsafe_functions}.",
            suggestions=["Register a DataFrame with session.register and query it by name."],
            context={"forbidden_functions": unsafe_functions},
        )
    return code


def _split_statements(skeleton: str) -> list[str]:
    """Split on top-level semicolons (string bodies are already placeholders)."""
    return skeleton.split(";")


@dataclass(frozen=True, slots=True)
class CellResult:
    """Outcome of one executed cell."""

    sql: str
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    truncated: bool
    elapsed_seconds: float

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.rows), columns=list(self.columns))

    def to_dict(self) -> dict[str, Any]:
        return {
            "sql": self.sql,
            "columns": list(self.columns),
            "rows": [to_json_safe(list(row)) for row in self.rows],
            "row_count": self.row_count,
            "truncated": self.truncated,
            "elapsed_seconds": self.elapsed_seconds,
        }


class CellSession:
    """An in-memory, read-only SQL session over registered frames.

    Args:
        max_rows: Hard cap on rows returned by a single cell. The query still executes inside
            DuckDB before rows are fetched; this cap does not bound query CPU or all intermediate
            memory. The connection separately uses one thread and a 256 MiB DuckDB memory limit.
        max_cell_chars: Cap on the cell's source text, limiting input size and parser work but not
            providing a query execution deadline.
    """

    def __init__(self, *, max_rows: int = 1000, max_cell_chars: int = 20_000) -> None:
        if max_rows < 1:
            raise NotebookError("max_rows must be at least 1.")
        if max_cell_chars < 1:
            raise NotebookError("max_cell_chars must be at least 1.")
        self.max_rows = max_rows
        self.max_cell_chars = max_cell_chars
        self._tables: dict[str, pd.DataFrame] = {}
        self._conn: Any = None
        self._closed = False

    # -- lifecycle -------------------------------------------------------------------------

    def _connection(self) -> Any:
        if self._closed:
            raise NotebookError("This session is closed; open a new one.")
        if self._conn is None:
            try:
                import duckdb  # noqa: PLC0415 - optional dependency, imported lazily
            except ImportError as exc:  # pragma: no cover - duckdb is in the CI lane
                raise NotebookError(
                    "Notebook cells need the optional 'duckdb' engine.",
                    suggestions=["pip install 'omniforge[data]'"],
                ) from exc
            # An in-memory database is not an I/O sandbox. Disable the engine-level escape routes
            # as an independent backstop to validate_cell_sql's statement and function checks.
            # Fail closed if a supported DuckDB version does not recognize one of these settings.
            self._conn = duckdb.connect(
                database=":memory:",
                config={
                    "enable_external_access": False,
                    "autoload_known_extensions": False,
                    "autoinstall_known_extensions": False,
                    "allow_unsigned_extensions": False,
                    "threads": 1,
                    "memory_limit": "256MiB",
                },
            )
            security_settings = self._conn.execute(
                "SELECT current_setting('enable_external_access'), "
                "current_setting('autoload_known_extensions'), "
                "current_setting('autoinstall_known_extensions'), "
                "current_setting('allow_unsigned_extensions'), "
                "current_setting('threads')"
            ).fetchall()[0]
            expected_settings = (False, False, False, False, 1)
            if security_settings != expected_settings:
                self._conn.close()
                self._conn = None
                raise NotebookError(
                    "DuckDB did not apply the required notebook execution restrictions.",
                    context={"expected": expected_settings, "actual": security_settings},
                )
        return self._conn

    def register(self, name: str, frame: pd.DataFrame) -> None:
        """Publish a frame as a table visible to cells.

        The frame is copied. A cell must not be able to mutate the caller's dataframe by any route,
        and a registered view over a live object would be one.
        """
        if self._closed:
            raise NotebookError("This session is closed.")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise NotebookError(
                f"Table name {name!r} is not a plain identifier.",
                suggestions=["Use letters, digits and underscores, starting with a letter or underscore."],
            )
        if not isinstance(frame, pd.DataFrame):
            raise NotebookError("Only DataFrame tables can be registered.")
        copy = frame.copy(deep=True)
        self._tables[name] = copy
        conn = self._connection()
        if name in self._tables:
            # Re-registering must rebind, not leave the previous frame shadowing the new one.
            conn.unregister(name)
        conn.register(name, copy)

    def tables(self) -> tuple[str, ...]:
        return tuple(sorted(self._tables))

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
        self._tables.clear()
        self._closed = True

    def __enter__(self) -> CellSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- execution -------------------------------------------------------------------------

    def execute(self, sql: str) -> CellResult:
        """Validate and run one read-only cell."""
        if len(sql) > self.max_cell_chars:
            raise CellLimitError(
                f"The cell is {len(sql)} characters, over the limit of {self.max_cell_chars}.",
                context={"length": len(sql), "limit": self.max_cell_chars},
            )
        statement = validate_cell_sql(sql)
        conn = self._connection()
        import time  # noqa: PLC0415 - local to keep module import surface small

        started = time.monotonic()
        import duckdb

        try:
            cursor = conn.execute(statement)
            description = cursor.description or ()
            columns = tuple(str(column[0]) for column in description)
            raw = cursor.fetchmany(self.max_rows + 1)
        except duckdb.Error:
            raise NotebookError("The read-only cell could not be executed.") from None
        truncated = len(raw) > self.max_rows
        rows = tuple(tuple(row) for row in raw[: self.max_rows])
        return CellResult(
            sql=statement,
            columns=columns,
            rows=rows,
            truncated=truncated,
            elapsed_seconds=time.monotonic() - started,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"tables": list(self.tables()), "closed": self._closed, "max_rows": self.max_rows}


# ------------------------------------------------------------------------------------------------
# CRDT collaborative text
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, order=True)
class Position:
    """A totally ordered position: Lamport counter, then site identifier.

    The counter orders causally-unrelated inserts; the site identifier breaks the tie so every
    replica reaches the same order. The tie-break is arbitrary but *deterministic*, which is the only
    property that matters for convergence.
    """

    counter: int
    site: str


@dataclass(frozen=True, slots=True)
class TextOperation:
    """One insert or delete, identified by the position it creates or removes."""

    op_id: str
    position: Position
    kind: str  # "insert" | "delete"
    char: str = ""
    deleted_position: Position | None = None
    parent: Position | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"insert", "delete"}:
            raise SessionError(f"Unknown operation kind {self.kind!r}.")
        if self.kind == "insert" and len(self.char) != 1:
            raise SessionError("An insert operation carries exactly one character.")
        if self.kind == "delete" and self.deleted_position is None:
            raise SessionError("A delete operation must name the position it removes.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "counter": self.position.counter,
            "site": self.position.site,
            "kind": self.kind,
            "char": self.char,
            "deleted_counter": None if self.deleted_position is None else self.deleted_position.counter,
            "deleted_site": None if self.deleted_position is None else self.deleted_position.site,
            "parent_counter": None if self.parent is None else self.parent.counter,
            "parent_site": None if self.parent is None else self.parent.site,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TextOperation:
        deleted = payload.get("deleted_counter")
        parent = payload.get("parent_counter")
        return cls(
            op_id=str(payload["op_id"]),
            position=Position(int(payload["counter"]), str(payload["site"])),
            kind=str(payload["kind"]),
            char=str(payload.get("char") or ""),
            deleted_position=None
            if deleted is None
            else Position(int(deleted), str(payload["deleted_site"])),
            parent=None if parent is None else Position(int(parent), str(payload["parent_site"])),
        )


@dataclass(frozen=True, slots=True)
class SessionEvent:
    """A recorded operation with its author, kept even after the author is revoked."""

    operation: TextOperation
    author: str

    def to_dict(self) -> dict[str, Any]:
        return {"author": self.author, **self.operation.to_dict()}


@dataclass(slots=True)
class _Node:
    """One character in the insertion tree.

    RGA is a tree, not a sorted list. Each character records the character it was inserted *after*
    (its parent), and the document order is a depth-first walk of that tree with siblings visited in
    **descending** position order. Sorting a flat sequence by absolute position instead would put a
    character inserted after ``h`` at the end of the document, because its counter is newer than the
    characters it should precede textually.
    """

    position: Position
    char: str
    parent: Position | None
    deleted: bool = False
    children: list[Position] = field(default_factory=list)


class CollaborativeDocument:
    """A convergent replicated text document over an RGA-style sequence CRDT.

    Args:
        document_id: Stable identity, included in the convergence digest.
        site: The site this replica writes as. Two replicas sharing a site identifier would mint
            colliding positions, so uniqueness per replica is required; the module states this rather
            than enforcing it, because it cannot see the other replicas.
    """

    def __init__(self, *, document_id: str = "doc", site: str = "site-0") -> None:
        if not document_id.strip():
            raise SessionError("A document needs an id.")
        if not site.strip():
            raise SessionError("A document needs a site identifier.")
        self.document_id = document_id
        self.site = site
        self._counter = 0
        self._nodes: dict[Position, _Node] = {}
        #: Children of the virtual root, i.e. characters inserted at the start of the document.
        self._roots: list[Position] = []
        self._applied: set[str] = set()
        #: Per-site Lamport high-water marks. Operations at or below the cutoff are historical;
        #: operations above it are rejected after revocation.
        self._revoked_cutoffs: dict[str, int] = {}
        self._history: list[SessionEvent] = []

    # -- ordering --------------------------------------------------------------------------

    def _siblings(self, parent: Position | None) -> list[Position]:
        return self._roots if parent is None else self._nodes[parent].children

    def _visible_positions(self) -> list[Position]:
        """Depth-first walk, siblings descending, skipping tombstones but not their children."""
        ordered: list[Position] = []

        def walk(positions: Sequence[Position]) -> None:
            for position in sorted(positions, reverse=True):
                node = self._nodes[position]
                if not node.deleted:
                    ordered.append(position)
                walk(node.children)

        walk(self._roots)
        return ordered

    @property
    def text(self) -> str:
        return "".join(self._nodes[position].char for position in self._visible_positions())

    # -- local editing ---------------------------------------------------------------------

    def _next_position(self) -> Position:
        self._counter += 1
        return Position(self._counter, self.site)

    def _observe_counter(self, position: Position) -> None:
        # Lamport clock: a replica that has seen counter N must mint positions above N, or a later
        # local insert could sort before an insert it has already observed.
        self._counter = max(self._counter, position.counter)

    def _ensure_local_write_allowed(self) -> None:
        """Refuse local writes after this replica's site has been revoked."""
        cutoff = self._revoked_cutoffs.get(self.site)
        if cutoff is not None and self._counter >= cutoff:
            raise RevokedSiteError(
                f"Site {self.site!r} was revoked at counter {cutoff} and may not create new operations.",
                context={"site": self.site, "cutoff": cutoff, "counter": self._counter},
            )

    def insert(self, index: int, text: str) -> tuple[TextOperation, ...]:
        """Insert ``text`` at ``index``, returning one operation per character."""
        self._ensure_local_write_allowed()
        visible = self._visible_positions()
        if not 0 <= index <= len(visible):
            raise SessionError(
                f"Insert index {index} is out of range for a document of length {len(visible)}."
            )
        anchor: Position | None = visible[index - 1] if index > 0 else None
        operations: list[TextOperation] = []
        for char in text:
            position = self._next_position()
            operation = TextOperation(
                op_id=f"{position.counter}@{position.site}",
                position=position,
                kind="insert",
                char=char,
                parent=anchor,
            )
            self._apply_local(operation)
            operations.append(operation)
            anchor = position
        return tuple(operations)

    def delete(self, index: int) -> TextOperation:
        """Delete the character at ``index`` by tombstoning its node."""
        self._ensure_local_write_allowed()
        visible = self._visible_positions()
        if not 0 <= index < len(visible):
            raise SessionError(
                f"Delete index {index} is out of range for a document of length {len(visible)}."
            )
        target = visible[index]
        self._nodes[target].deleted = True
        position = self._next_position()
        operation = TextOperation(
            op_id=f"del-{position.counter}@{self.site}",
            position=position,
            kind="delete",
            deleted_position=target,
        )
        self._applied.add(operation.op_id)
        self._history.append(SessionEvent(operation=operation, author=self.site))
        return operation

    def _apply_local(self, operation: TextOperation) -> None:
        self._apply(operation)
        self._applied.add(operation.op_id)
        self._history.append(SessionEvent(operation=operation, author=self.site))

    # -- replication -----------------------------------------------------------------------

    def apply_remote(self, event: SessionEvent | TextOperation, *, author: str | None = None) -> bool:
        """Apply a remote operation. Returns whether it changed anything.

        Application is idempotent: replaying an operation that was already applied is a no-op, which
        is what lets a replica accept a duplicated message without corrupting its state.
        """
        if isinstance(event, TextOperation):
            event = SessionEvent(operation=event, author=author or event.position.site)
        if event.operation.position.site != event.author:
            raise SessionError(
                "An operation's author must match its position site.",
                context={"author": event.author, "position_site": event.operation.position.site},
            )
        cutoff = self._revoked_cutoffs.get(event.author)
        if cutoff is not None and event.operation.position.counter > cutoff:
            raise RevokedSiteError(
                f"Site {event.author!r} was revoked at counter {cutoff}; this operation is newer.",
                context={
                    "author": event.author,
                    "cutoff": cutoff,
                    "operation": event.operation.op_id,
                    "counter": event.operation.position.counter,
                },
            )
        if event.operation.op_id in self._applied:
            return False
        self._apply(event.operation)
        self._applied.add(event.operation.op_id)
        self._history.append(event)
        return True

    def _apply(self, operation: TextOperation) -> None:
        """Apply one operation only after its causal dependency is present."""
        if operation.kind == "insert":
            if operation.parent is not None and operation.parent not in self._nodes:
                raise StaleRevisionError(
                    "The insert cites a parent position this replica has not observed.",
                    context={
                        "operation": operation.op_id,
                        "parent_counter": operation.parent.counter,
                        "parent_site": operation.parent.site,
                    },
                )
            existing = self._nodes.get(operation.position)
            if existing is not None:
                if (existing.char, existing.parent) != (operation.char, operation.parent):
                    raise SessionError(
                        "Two operations claim the same CRDT position with different contents.",
                        context={"position": (operation.position.counter, operation.position.site)},
                    )
                return
            node = _Node(position=operation.position, char=operation.char, parent=operation.parent)
            self._nodes[operation.position] = node
            siblings = self._siblings(operation.parent)
            if operation.position not in siblings:
                siblings.append(operation.position)
            self._observe_counter(operation.position)
            return

        target = operation.deleted_position
        assert target is not None
        if target not in self._nodes:
            raise StaleRevisionError(
                "The delete cites a character position this replica has not observed.",
                context={
                    "operation": operation.op_id,
                    "target_counter": target.counter,
                    "target_site": target.site,
                },
            )
        self._nodes[target].deleted = True
        self._observe_counter(operation.position)
        self._observe_counter(target)

    def _merge_events(self, events: Sequence[SessionEvent]) -> None:
        """Replay dependencies in causal order, retaining history and rejecting unresolved gaps."""
        pending = [
            event for event in events
            if event.operation.op_id not in self._applied
            and self._is_before_or_at_revocation(event)
        ]
        while pending:
            remaining: list[SessionEvent] = []
            progressed = False
            last_stale: StaleRevisionError | None = None
            for event in pending:
                if event.operation.op_id in self._applied:
                    continue
                if event.operation.position.site != event.author:
                    raise SessionError(
                        "An operation's author must match its position site.",
                        context={"author": event.author, "position_site": event.operation.position.site},
                    )
                try:
                    self._apply(event.operation)
                except StaleRevisionError as exc:
                    remaining.append(event)
                    last_stale = exc
                    continue
                self._applied.add(event.operation.op_id)
                self._history.append(event)
                progressed = True
            if not progressed:
                assert last_stale is not None
                raise StaleRevisionError(
                    "The merge contains operations whose causal prerequisites are absent.",
                    context={
                        "pending_operations": [event.operation.op_id for event in remaining],
                        "blocked_operation": last_stale.context.get("operation"),
                        "missing_dependency": last_stale.context,
                    },
                ) from last_stale
            pending = remaining

    def _is_before_or_at_revocation(self, event: SessionEvent) -> bool:
        """Whether this event falls within the site's accepted historical cutoff."""
        cutoff = self._revoked_cutoffs.get(event.author)
        return cutoff is None or event.operation.position.counter <= cutoff

    def _merge_revocations(self, other: CollaborativeDocument) -> None:
        """Adopt the most restrictive known per-site cutoff from another replica."""
        for site, cutoff in other._revoked_cutoffs.items():
            current = self._revoked_cutoffs.get(site)
            self._revoked_cutoffs[site] = cutoff if current is None else min(current, cutoff)

    def merge(self, other: CollaborativeDocument) -> None:
        """Merge another replica's operation history and revocation cutoffs.

        Previously observed operations from a revoked site remain in history when their Lamport
        counter is at or below the revocation cutoff. Newer operations are ignored during history
        replay and refused by :meth:`apply_remote`.
        """
        if self.document_id != other.document_id:
            raise SessionError(
                "Cannot merge documents with different identities.",
                context={"this_document": self.document_id, "other_document": other.document_id},
            )
        self._merge_revocations(other)
        self._merge_events(other.history)

    # -- accessors -------------------------------------------------------------------------

    @property
    def history(self) -> tuple[SessionEvent, ...]:
        return tuple(self._history)

    @property
    def tombstones(self) -> frozenset[Position]:
        return frozenset(position for position, node in self._nodes.items() if node.deleted)

    @property
    def digest(self) -> str:
        """Convergence digest: the text plus the tombstone set.

        Two replicas agree when they have applied the same operations, and the tombstone set is part
        of the agreement because otherwise a delete and a no-op look identical.
        """
        import hashlib  # noqa: PLC0415 - only needed here

        tombstones = sorted(self.tombstones, key=lambda p: (p.counter, p.site))
        revocations = sorted(self._revoked_cutoffs.items())
        material = f"{self.document_id}|{self.text}|{tombstones}|{revocations}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    # -- revocation ------------------------------------------------------------------------

    def revoke(
        self,
        site: str,
        *,
        reason: str = "access revoked",
        through_counter: int | None = None,
    ) -> int:
        """Fence a site's operations at an explicit Lamport high-water mark.

        Operations at or below the cutoff are historical and remain eligible for merge; operations
        above it are refused or omitted. By default, the cutoff is the greatest operation counter
        from that site already present in this replica. If an authoritative coordinator has a later
        acknowledged high-water mark, it may supply ``through_counter`` so delayed pre-revocation
        messages can still converge. A naive set of revoked site names cannot distinguish delayed
        historical messages from post-revocation writes, hence the cutoff is part of document state.
        """
        if not site.strip():
            raise SessionError("A site identifier is required for revocation.")
        known_counter = max(
            (
                event.operation.position.counter
                for event in self._history
                if event.author == site
            ),
            default=0,
        )
        cutoff = known_counter if through_counter is None else through_counter
        if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < known_counter:
            raise SessionError(
                "A revocation cutoff must be an integer no smaller than the highest observed site counter.",
                context={"site": site, "known_counter": known_counter, "requested_cutoff": cutoff},
            )
        existing = self._revoked_cutoffs.get(site)
        self._revoked_cutoffs[site] = cutoff if existing is None else min(existing, cutoff)
        self.revocation_reason = reason
        return len(self._revoked_cutoffs)

    @property
    def revoked(self) -> frozenset[str]:
        return frozenset(self._revoked_cutoffs)

    @property
    def revocation_cutoffs(self) -> Mapping[str, int]:
        """A defensive snapshot of revoked-site counter cutoffs."""
        return dict(self._revoked_cutoffs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "site": self.site,
            "text": self.text,
            "digest": self.digest,
            "tombstones": len(self.tombstones),
            "revoked": sorted(self._revoked_cutoffs),
            "revocation_cutoffs": dict(sorted(self._revoked_cutoffs.items())),
            "history": [event.to_dict() for event in self._history],
        }


def converge(documents: Sequence[CollaborativeDocument]) -> CollaborativeDocument:
    """Replay compatible replicas in causal order and return their converged state.

    Histories are deduplicated by operation id, parent/delete dependencies are topologically applied,
    and the most restrictive observed revocation cutoff is retained. Previously accepted operations
    at or below a cutoff remain; future operations above it do not.
    """
    if not documents:
        raise SessionError("Convergence needs at least one document.")
    document_id = documents[0].document_id
    if any(document.document_id != document_id for document in documents):
        raise SessionError("Cannot converge documents with different identities.")
    target = CollaborativeDocument(document_id=document_id, site="converged")
    for document in documents:
        for site, cutoff in document._revoked_cutoffs.items():
            current = target._revoked_cutoffs.get(site)
            target._revoked_cutoffs[site] = cutoff if current is None else min(current, cutoff)
    events = list(itertools.chain.from_iterable(document.history for document in documents))
    target._merge_events(events)
    return target


def normalize_incoming_text(text: str) -> str:
    """NFKC-normalise remote text so two spellings of one character do not diverge.

    A combining accent typed on one platform and a precomposed character typed on another are the
    same text to a reader and different strings to a CRDT. Normalising at the boundary keeps the
    document's *semantics* convergent rather than only its bytes.
    """
    return unicodedata.normalize("NFKC", text)
