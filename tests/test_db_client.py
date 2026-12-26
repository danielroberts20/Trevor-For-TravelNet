"""
test_db_client.py — Unit tests for retrieval.db_client.get_schema().

Covers:
  - Returns a non-empty string when the DB is reachable
  - Returns an empty string when the DB is unreachable — does not raise
  - Returned string contains table names from the DB
  - Does not include tables whose sql column is NULL (e.g. sqlite_sequence)
  - Format: each table entry is preceded by a "-- tablename" comment
"""

import sqlite3
import pytest
from unittest.mock import patch, MagicMock

from retrieval import db_client
from retrieval.db_client import get_schema


@pytest.fixture(autouse=True)
def _generic_test_tables_are_readable():
    """These tests use made-up tables; the real guard is an allow-list (see test_table_policy.py)."""
    with patch.object(db_client, "READABLE_TABLES", db_client.READABLE_TABLES | {"journeys", "waypoints"}):
        yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_schema_db():
    """In-memory DB for schema-load tests: two real tables + sqlite_sequence."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # AUTOINCREMENT forces sqlite_sequence to appear in sqlite_master with sql=NULL
    conn.executescript("""
        CREATE TABLE journeys (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            country     TEXT NOT NULL,
            arrived_at  TEXT
        );
        CREATE TABLE waypoints (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            journey_id INTEGER NOT NULL,
            latitude   REAL,
            longitude  REAL
        );
        INSERT INTO journeys(country, arrived_at) VALUES ('Australia', '2026-09-12');
    """)
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Reachability
# ---------------------------------------------------------------------------

class TestGetSchemaReachability:

    def test_get_schema_returns_nonempty_string_when_db_reachable(self):
        with patch("retrieval.db_client._get_conn", return_value=_make_schema_db()):
            result = get_schema()
        assert isinstance(result, str)
        assert len(result) > 0

    def test_get_schema_returns_empty_string_when_db_unreachable(self):
        # _get_conn raising simulates a missing or inaccessible DB file
        with patch("retrieval.db_client._get_conn", side_effect=Exception("no such file")):
            result = get_schema()
        assert result == ""

    def test_get_schema_does_not_raise_when_db_unreachable(self):
        with patch("retrieval.db_client._get_conn", side_effect=Exception("no such file")):
            result = get_schema()  # must not raise
        assert result == ""


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

class TestGetSchemaContent:

    def test_get_schema_contains_table_names(self):
        with patch("retrieval.db_client._get_conn", return_value=_make_schema_db()):
            result = get_schema()
        assert "journeys" in result
        assert "waypoints" in result

    def test_get_schema_excludes_null_sql_tables(self):
        # sqlite_sequence has sql=NULL in sqlite_master — must be filtered out
        with patch("retrieval.db_client._get_conn", return_value=_make_schema_db()):
            result = get_schema()
        assert "sqlite_sequence" not in result

    def test_get_schema_format_has_comment_before_each_table(self):
        with patch("retrieval.db_client._get_conn", return_value=_make_schema_db()):
            result = get_schema()
        # Each table should be preceded by "-- <tablename>"
        assert "-- journeys" in result
        assert "-- waypoints" in result

    def test_get_schema_comment_precedes_create_statement(self):
        with patch("retrieval.db_client._get_conn", return_value=_make_schema_db()):
            result = get_schema()
        # The comment line must appear before the CREATE TABLE for each table
        journeys_comment_pos = result.index("-- journeys")
        journeys_create_pos  = result.index("CREATE TABLE journeys")
        assert journeys_comment_pos < journeys_create_pos


def test_short_night_answers_are_readable_but_other_labels_are_not(tmp_path):
    path = tmp_path / "labels.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE ml_labels (kind TEXT, ref_key TEXT, value TEXT);"
        "CREATE VIEW sleep_night_labels AS SELECT ref_key AS night, value AS issue FROM ml_labels WHERE kind = 'low_sleep';"
        "INSERT INTO ml_labels VALUES ('low_sleep', '2031-03-10', 'watch_died'), ('other', '2031-03-11', 'private');")
    conn.commit()
    conn.close()
    conn = sqlite3.connect(path)
    nonce = db_client._shadow_views(conn)
    conn.set_authorizer(lambda *a: db_client._authorizer(*a, nonce=nonce))
    assert conn.execute("SELECT * FROM sleep_night_labels").fetchall() == [("2031-03-10", "watch_died")]
    for sql in ("SELECT value FROM ml_labels", "SELECT * FROM main.sleep_night_labels",
                "WITH sleep_night_labels AS (SELECT value FROM ml_labels) SELECT * FROM sleep_night_labels"):
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute(sql).fetchall()
    conn.close()
