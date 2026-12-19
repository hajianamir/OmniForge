"""Tests for confined notebook cells and CRDT collaboration (Phase 4, B24).

The notebook half is tested adversarially: every test in :class:`TestCellConfinement` is an attempt
to get a non-read-only statement past the validator, including smuggling one after a semicolon,
hiding one in a comment, and disguising a keyword as a string literal.

The CRDT half is tested for the three algebraic properties that *are* convergence -- idempotence,
commutativity, and associativity -- by applying operations in every permutation and asserting a
single final digest. A last-write-wins implementation would fail those permutations, which is the
point: this suite distinguishes a CRDT from a plausible-looking shared string.
"""

from __future__ import annotations

import itertools
import json

import pandas as pd
import pytest

from omniforge.core.exceptions import OmniForgeError
from omniforge.pipelines.notebook import (
    CellLimitError,
    CellResult,
    CellSession,
    CollaborativeDocument,
    NotebookError,
    Position,
    RevokedSiteError,
    SessionError,
    SessionEvent,
    StaleRevisionError,
    TextOperation,
    UnsafeCellError,
    converge,
    normalize_incoming_text,
    skeletonize,
    validate_cell_sql,
)


def frame() -> pd.DataFrame:
    return pd.DataFrame({"region": ["north", "south", "north"], "revenue": [10.0, 20.0, 30.0]})


# ------------------------------------------------------------------------------------------------
# SQL validation
# ------------------------------------------------------------------------------------------------


class TestStatementValidation:
    @pytest.mark.parametrize(
        "sql",
        [
            "select 1",
            "SELECT * FROM t",
            "with x as (select 1) select * from x",
            "table t",
            "describe t",
            "summarize t",
            "explain select 1",
            "select 1;",  # a trailing semicolon is harmless
        ],
    )
    def test_read_only_statements_are_allowed(self, sql: str) -> None:
        assert validate_cell_sql(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "drop table t",
            "delete from t",
            "insert into t values (1)",
            "update t set a = 1",
            "create table x (a int)",
            "alter table t add column b int",
            "attach 'other.db' as o",
            "copy t to 'out.csv'",
            "pragma database_list",
            "set threads = 1",
            "install httpfs",
            "load httpfs",
            "vacuum",
            "truncate t",
        ],
    )
    def test_mutating_statements_are_refused(self, sql: str) -> None:
        with pytest.raises(UnsafeCellError):
            validate_cell_sql(sql)

    def test_second_statement_after_a_semicolon_is_refused(self) -> None:
        # The classic smuggling attempt: the first statement validates, the second runs.
        with pytest.raises(UnsafeCellError, match="exactly one statement"):
            validate_cell_sql("select 1; drop table t")

    def test_forbidden_keyword_after_a_comment_is_refused(self) -> None:
        with pytest.raises(UnsafeCellError):
            validate_cell_sql("select 1 -- harmless\n; delete from t")

    def test_empty_cell_is_refused(self) -> None:
        for sql in ("", "   ", "-- only a comment"):
            with pytest.raises(UnsafeCellError, match="needs a statement"):
                validate_cell_sql(sql)

    def test_string_literal_containing_a_keyword_is_allowed(self) -> None:
        # A select whose literal happens to spell a forbidden word is still a select. Rejecting it
        # would be a false positive that trains users to disable the check.
        assert validate_cell_sql("select 'drop table t' as note")

    def test_column_named_like_a_keyword_is_allowed(self) -> None:
        # ``delete_count`` is a token boundary away from ``delete``; token matching gets this right
        # where a substring search would not.
        assert validate_cell_sql("select delete_count from metrics")

    def test_skeletonize_redacts_literals(self) -> None:
        assert "«str»" in skeletonize("select 'literal'")
        assert "«ident»" in skeletonize('select "Quoted Column"')

    def test_quoted_identifier_does_not_smuggle_a_statement(self) -> None:
        # A quoted identifier cannot break out into a second statement, because it is a placeholder
        # before the split.
        with pytest.raises(UnsafeCellError):
            validate_cell_sql('select "a;b" from t; drop table t')


class TestCellSessionExecution:
    def test_connection_disables_duckdb_external_access(self) -> None:
        with CellSession() as session:
            sql = "select current_setting('enable_external_access') as external_access"
            assert session._connection().execute(sql).fetchone() == (False,)
            with pytest.raises(UnsafeCellError):
                session.execute(sql)

    def test_duckdb_engine_rejects_external_file_reads_even_bypassing_validator(self) -> None:
        duckdb = pytest.importorskip("duckdb")
        with CellSession() as session:
            connection = session._connection()
            with pytest.raises(duckdb.Error):
                connection.execute("select * from read_csv_auto('/etc/passwd')").fetchall()

    def test_selects_from_a_registered_frame(self) -> None:
        with CellSession() as session:
            session.register("sales", frame())
            result = session.execute("select region, sum(revenue) as total from sales group by region order by region")
            assert result.columns == ("region", "total")
            assert result.rows == (("north", 40.0), ("south", 20.0))

    def test_result_converts_to_a_frame(self) -> None:
        with CellSession() as session:
            session.register("sales", frame())
            out = session.execute("select region from sales").to_frame()
            assert list(out.columns) == ["region"]
            assert len(out) == 3

    def test_row_cap_truncates_and_says_so(self) -> None:
        with CellSession(max_rows=2) as session:
            session.register("sales", frame())
            result = session.execute("select * from sales")
            assert result.row_count == 2
            assert result.truncated

    def test_exact_cap_is_not_marked_truncated(self) -> None:
        with CellSession(max_rows=3) as session:
            session.register("sales", frame())
            result = session.execute("select * from sales")
            assert result.row_count == 3
            assert not result.truncated

    def test_registering_copies_the_caller_frame(self) -> None:
        original = frame()
        with CellSession() as session:
            session.register("sales", original)
            original.loc[0, "revenue"] = 999.0
            assert session.execute("select max(revenue) as m from sales").rows[0][0] == 30.0

    def test_reregistering_a_table_rebinds_it(self) -> None:
        with CellSession() as session:
            session.register("t", pd.DataFrame({"v": [1]}))
            session.register("t", pd.DataFrame({"v": [2]}))
            assert session.execute("select v from t").rows == ((2,),)

    def test_invalid_table_name_is_refused(self) -> None:
        with CellSession() as session:
            with pytest.raises(NotebookError, match="plain identifier"):
                session.register("bad name", frame())

    def test_non_dataframe_is_refused(self) -> None:
        with CellSession() as session:
            with pytest.raises(NotebookError, match="DataFrame"):
                session.register("t", [1, 2, 3])  # type: ignore[arg-type]

    def test_oversized_cell_is_refused_before_parsing(self) -> None:
        with CellSession(max_cell_chars=20) as session:
            with pytest.raises(CellLimitError, match="over the limit"):
                session.execute("select " + "1" * 100)

    def test_closed_session_refuses_work(self) -> None:
        session = CellSession()
        session.register("sales", frame())
        session.close()
        with pytest.raises(NotebookError, match="closed"):
            session.execute("select * from sales")

    def test_unknown_table_returns_sanitized_error(self) -> None:
        with CellSession() as session:
            with pytest.raises(NotebookError) as caught:
                session.execute("select * from nonexistent")
            assert "nonexistent" not in str(caught.value)

    def test_cell_result_is_json_safe(self) -> None:
        with CellSession() as session:
            session.register("sales", frame())
            payload = json.loads(json.dumps(session.execute("select region from sales").to_dict()))
            assert payload["row_count"] == 3
            assert isinstance(result_columns(payload), list)

    def test_session_reports_its_tables(self) -> None:
        with CellSession() as session:
            session.register("b", frame())
            session.register("a", frame())
            assert session.tables() == ("a", "b")

    def test_constructor_validates_limits(self) -> None:
        with pytest.raises(NotebookError, match="max_rows"):
            CellSession(max_rows=0)
        with pytest.raises(NotebookError, match="max_cell_chars"):
            CellSession(max_cell_chars=0)

    def test_empty_columns_survive(self) -> None:
        with CellSession() as session:
            session.register("t", pd.DataFrame({"a": [1]}))
            result = session.execute("select a from t where a > 100")
            assert result.rows == ()
            assert result.columns == ("a",)


def result_columns(payload: dict) -> list:
    return payload["columns"]


class TestCellIsolation:
    def test_a_cell_cannot_read_a_local_file(self) -> None:
        # An in-memory DuckDB connection is *not* a sandbox: this statement would return the file's
        # contents. The guard is the blocked-function list, and this asserts it fires by name.
        with CellSession() as session:
            with pytest.raises(UnsafeCellError, match="filesystem or network"):
                session.execute("select * from read_csv_auto('/etc/passwd')")

    def test_a_cell_cannot_write_a_file(self) -> None:
        with CellSession() as session:
            session.register("t", frame())
            with pytest.raises(UnsafeCellError):
                session.execute("copy (select * from t) to '/tmp/out.csv'")

    def test_a_cell_cannot_attach_another_database(self) -> None:
        with CellSession() as session:
            with pytest.raises(UnsafeCellError):
                session.execute("attach '/tmp/other.db' as other")

    def test_session_close_is_idempotent(self) -> None:
        session = CellSession()
        session.close()
        session.close()


# ------------------------------------------------------------------------------------------------
# CRDT
# ------------------------------------------------------------------------------------------------


class TestPosition:
    def test_positions_order_by_counter_then_site(self) -> None:
        assert Position(1, "a") < Position(2, "a")
        assert Position(1, "a") < Position(1, "b")

    def test_positions_are_hashable_and_comparable_for_equality(self) -> None:
        assert Position(1, "a") == Position(1, "a")
        assert len({Position(1, "a"), Position(1, "a"), Position(1, "b")}) == 2


class TestLocalEditing:
    def test_insert_and_text(self) -> None:
        doc = CollaborativeDocument(site="a")
        doc.insert(0, "hello")
        assert doc.text == "hello"

    def test_insert_in_the_middle(self) -> None:
        doc = CollaborativeDocument(site="a")
        doc.insert(0, "hlo")
        doc.insert(1, "el")
        assert doc.text == "hello"

    def test_insert_at_end(self) -> None:
        doc = CollaborativeDocument(site="a")
        doc.insert(0, "he")
        doc.insert(2, "llo")
        assert doc.text == "hello"

    def test_insert_out_of_range_is_refused(self) -> None:
        doc = CollaborativeDocument(site="a")
        with pytest.raises(SessionError, match="out of range"):
            doc.insert(5, "x")

    def test_delete_removes_a_character_and_leaves_a_tombstone(self) -> None:
        doc = CollaborativeDocument(site="a")
        doc.insert(0, "abc")
        doc.delete(1)
        assert doc.text == "ac"
        assert len(doc.tombstones) == 1

    def test_delete_out_of_range_is_refused(self) -> None:
        doc = CollaborativeDocument(site="a")
        with pytest.raises(SessionError, match="out of range"):
            doc.delete(0)

    def test_lamport_clock_advances_past_observed_positions(self) -> None:
        # A replica that has seen counter 5 must mint above 5, or a later local insert could sort
        # before an insert it already observed.
        doc = CollaborativeDocument(site="b")
        remote = CollaborativeDocument(site="a")
        operations = remote.insert(0, "hello")
        for operation in operations:
            doc.apply_remote(operation)
        doc.insert(0, "x")
        assert max(doc._nodes) > Position(5, "a")

    def test_document_requires_identity(self) -> None:
        with pytest.raises(SessionError, match="document needs an id"):
            CollaborativeDocument(document_id=" ")
        with pytest.raises(SessionError, match="site identifier"):
            CollaborativeDocument(site=" ")


class TestOperationSerialisation:
    def test_operation_round_trips(self) -> None:
        doc = CollaborativeDocument(site="a")
        operation = doc.insert(0, "x")[0]
        payload = json.loads(json.dumps(operation.to_dict()))
        restored = TextOperation.from_dict(payload)
        assert restored == operation

    def test_delete_operation_round_trips(self) -> None:
        doc = CollaborativeDocument(site="a")
        doc.insert(0, "x")
        operation = doc.delete(0)
        payload = json.loads(json.dumps(operation.to_dict()))
        assert TextOperation.from_dict(payload) == operation

    def test_unknown_kind_is_refused(self) -> None:
        with pytest.raises(SessionError, match="Unknown operation kind"):
            TextOperation(op_id="x", position=Position(1, "a"), kind="replace")

    def test_insert_must_carry_one_character(self) -> None:
        with pytest.raises(SessionError, match="exactly one character"):
            TextOperation(op_id="x", position=Position(1, "a"), kind="insert", char="ab")

    def test_delete_must_name_its_target(self) -> None:
        with pytest.raises(SessionError, match="must name the position"):
            TextOperation(op_id="x", position=Position(1, "a"), kind="delete")


class TestConvergence:
    def make_replicas(self, sites: list[str]) -> list[CollaborativeDocument]:
        return [CollaborativeDocument(document_id="d", site=site) for site in sites]

    def test_concurrent_inserts_at_the_same_index_converge(self) -> None:
        a, b = self.make_replicas(["a", "b"])
        a.insert(0, "alice")
        b.insert(0, "bob")
        a.merge(b)
        b.merge(a)
        assert a.text == b.text
        assert a.digest == b.digest
        assert len(a.text) == 8

    def test_interleaved_edits_converge(self) -> None:
        a, b = self.make_replicas(["a", "b"])
        a.insert(0, "hello world")
        b.merge(a)
        a.delete(5)
        a.insert(5, ",")
        b.insert(11, "!")
        a.merge(b)
        b.merge(a)
        assert a.text == b.text
        assert a.digest == b.digest
        assert a.text.startswith("hello,")

    def test_concurrent_delete_and_insert_into_the_deleted_region(self) -> None:
        # LWW would lose one of these; a tombstone CRDT keeps the insert and the delete.
        a, b = self.make_replicas(["a", "b"])
        a.insert(0, "xyz")
        b.merge(a)
        a.delete(1)
        b.insert(1, "Q")
        a.merge(b)
        b.merge(a)
        assert a.text == b.text
        assert "Q" in a.text
        assert "y" not in a.text

    def test_apply_remote_is_idempotent(self) -> None:
        a, b = self.make_replicas(["a", "b"])
        operations = a.insert(0, "hello")
        for operation in operations:
            assert b.apply_remote(operation)
        for operation in operations:
            assert b.apply_remote(operation) is False  # replay changes nothing
        assert b.text == "hello"

    def test_merge_is_idempotent(self) -> None:
        a, b = self.make_replicas(["a", "b"])
        a.insert(0, "hello")
        b.merge(a)
        before = b.digest
        b.merge(a)
        assert b.digest == before

    def test_every_merge_permutation_converges_to_one_string(self) -> None:
        # Commutativity and associativity, checked exhaustively: three replicas, every merge order.
        def build() -> list[CollaborativeDocument]:
            a, b, c = self.make_replicas(["a", "b", "c"])
            a.insert(0, "aaa")
            b.insert(0, "bbb")
            c.insert(0, "ccc")
            return [a, b, c]

        texts: set[str] = set()
        digests: set[str] = set()
        for order in itertools.permutations([0, 1, 2]):
            replicas = build()
            # Merge in the given order, then in reverse, so both directions are covered.
            for target_index in order:
                for source_index in order:
                    replicas[target_index].merge(replicas[source_index])
            for target_index in reversed(order):
                for source_index in reversed(order):
                    replicas[target_index].merge(replicas[source_index])
            texts.add(replicas[order[0]].text)
            digests.add(replicas[order[0]].digest)
        assert len(texts) == 1, f"merge order changed the result: {texts}"
        assert len(digests) == 1

    def test_converge_helper_matches_pairwise_merging(self) -> None:
        a, b, c = self.make_replicas(["a", "b", "c"])
        a.insert(0, "one")
        b.insert(0, "two")
        c.insert(0, "three")
        unified = converge([a, b, c])
        a.merge(b)
        a.merge(c)
        assert unified.text == a.text
        assert unified.digest == a.digest

    def test_remote_child_before_parent_raises_stale_revision_then_can_retry(self) -> None:
        source = CollaborativeDocument(document_id="d", site="a")
        parent = source.insert(0, "a")[0]
        child = TextOperation(
            op_id="1@b", position=Position(1, "b"), kind="insert", char="b", parent=parent.position
        )
        receiver = CollaborativeDocument(document_id="d", site="receiver")
        with pytest.raises(StaleRevisionError, match="parent position"):
            receiver.apply_remote(child)
        assert receiver.text == ""
        assert receiver.apply_remote(parent)
        assert receiver.apply_remote(child)
        assert receiver.text == "ab"

    def test_merge_replays_causal_dependencies_not_arrival_order(self) -> None:
        source = CollaborativeDocument(document_id="d", site="a")
        parent = source.insert(0, "a")[0]
        child = TextOperation(
            op_id="1@b", position=Position(2, "b"), kind="insert", char="b", parent=parent.position
        )
        receiver = CollaborativeDocument(document_id="d", site="receiver")
        receiver._merge_events(
            [SessionEvent(operation=child, author="b"), SessionEvent(operation=parent, author="a")]
        )
        assert receiver.text == "ab"
        assert len(receiver.history) == 2

    def test_unresolvable_merge_raises_stale_revision_without_partial_apply(self) -> None:
        child = TextOperation(
            op_id="1@b", position=Position(2, "b"), kind="insert", char="b",
            parent=Position(1, "missing"),
        )
        receiver = CollaborativeDocument(document_id="d", site="receiver")
        with pytest.raises(StaleRevisionError, match="causal prerequisites"):
            receiver._merge_events([SessionEvent(operation=child, author="b")])
        assert receiver.text == ""
        assert not receiver.history

    def test_converge_rejects_mixed_document_ids(self) -> None:
        a = CollaborativeDocument(document_id="a", site="a")
        b = CollaborativeDocument(document_id="b", site="b")
        with pytest.raises(SessionError, match="different identities"):
            converge([a, b])

    def test_converge_requires_a_document(self) -> None:
        with pytest.raises(SessionError, match="at least one"):
            converge([])

    def test_digest_distinguishes_documents(self) -> None:
        a = CollaborativeDocument(document_id="d1", site="a")
        b = CollaborativeDocument(document_id="d2", site="a")
        a.insert(0, "x")
        b.insert(0, "x")
        assert a.digest != b.digest


class TestRevocation:
    def test_revoked_site_cannot_contribute(self) -> None:
        a = CollaborativeDocument(document_id="d", site="a")
        b = CollaborativeDocument(document_id="d", site="b")
        b.revoke("a")
        operation = a.insert(0, "x")[0]
        with pytest.raises(RevokedSiteError):
            b.apply_remote(operation)

    def test_revocation_does_not_erase_history(self) -> None:
        # Erasing would let one participant rewrite the document by revoking another.
        a = CollaborativeDocument(document_id="d", site="a")
        a.insert(0, "abc")
        a.revoke("a")
        assert a.text == "abc"
        assert len(a.history) == 3

    def test_revocation_is_recorded(self) -> None:
        a = CollaborativeDocument(document_id="d", site="a")
        assert a.revoke("b", reason="offboarded") == 1
        assert a.revoked == frozenset({"b"})

    def test_revocation_preserves_observed_history_and_blocks_later_writes(self) -> None:
        a = CollaborativeDocument(document_id="d", site="a")
        b = CollaborativeDocument(document_id="d", site="b")
        a.insert(0, "mine")
        b.insert(0, "theirs")
        b.merge(a)
        cutoff = max(event.operation.position.counter for event in b.history if event.author == "a")
        b.revoke("a")
        with pytest.raises(RevokedSiteError):
            b.apply_remote(a.insert(len(a.text), "!")[0])
        b.merge(a)
        assert "mine" in b.text
        assert "theirs" in b.text
        assert len(b.history) == 10  # four historical inserts from site a and six from site b
        assert b.revocation_cutoffs["a"] == cutoff

    def test_local_site_cannot_write_after_its_own_revocation(self) -> None:
        document = CollaborativeDocument(document_id="d", site="a")
        document.insert(0, "before")
        document.revoke("a")
        with pytest.raises(RevokedSiteError):
            document.insert(len(document.text), "after")
        assert document.text == "before"

    def test_blank_site_cannot_be_revoked(self) -> None:
        with pytest.raises(SessionError, match="site identifier"):
            CollaborativeDocument(document_id="d", site="a").revoke(" ")


class TestTextNormalisation:
    def test_nfkc_folds_compatibility_forms(self) -> None:
        # A full-width character and its ASCII form are the same text to a reader.
        assert normalize_incoming_text("Ａ") == "A"

    def test_ordinary_text_is_unchanged(self) -> None:
        assert normalize_incoming_text("hello") == "hello"


class TestSessionSerialisation:
    def test_document_serialises_to_json(self) -> None:
        doc = CollaborativeDocument(document_id="d", site="a")
        doc.insert(0, "hi")
        payload = json.loads(json.dumps(doc.to_dict()))
        assert payload["text"] == "hi"
        assert len(payload["digest"]) == 64
        assert len(payload["history"]) == 2

    def test_event_carries_its_author(self) -> None:
        doc = CollaborativeDocument(document_id="d", site="a")
        doc.insert(0, "x")
        event = doc.history[0]
        assert isinstance(event, SessionEvent)
        assert event.author == "a"
        assert event.to_dict()["author"] == "a"

    def test_cell_result_serialises_to_json(self) -> None:
        result = CellResult(sql="select 1", columns=("a",), rows=((1,),), truncated=False, elapsed_seconds=0.0)
        payload = json.loads(json.dumps(result.to_dict()))
        assert payload["row_count"] == 1


class TestErrorHierarchy:
    def test_notebook_errors_inherit_from_omni_forge_error(self) -> None:
        for cls in (NotebookError, UnsafeCellError, CellLimitError):
            assert issubclass(cls, OmniForgeError)
        for cls in (SessionError, RevokedSiteError):
            assert issubclass(cls, OmniForgeError)

    def test_error_codes_are_distinct(self) -> None:
        codes = {
            cls.default_error_code
            for cls in (NotebookError, UnsafeCellError, CellLimitError, SessionError, RevokedSiteError)
        }
        assert len(codes) == 5
