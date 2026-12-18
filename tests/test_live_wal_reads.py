"""TR-003: Trevor must see rows that are still only in TravelNet's -wal file."""
import sqlite3
from unittest.mock import patch

import pytest

from retrieval import db_client


@pytest.fixture(autouse=True)
def _scratch_table_is_readable():
    with patch.object(db_client, "READABLE_TABLES", db_client.READABLE_TABLES | {"t"}):
        yield


@pytest.fixture
def live_db(tmp_path):
    path = tmp_path / "live.db"
    w = sqlite3.connect(path)
    w.execute("PRAGMA journal_mode=WAL")
    w.execute("PRAGMA wal_autocheckpoint=0")          # keep new rows in the -wal, as a busy TravelNet does
    w.execute("CREATE TABLE t(a INTEGER)")
    w.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(100)])
    w.commit()
    w.execute("PRAGMA wal_checkpoint(FULL)")          # first 100 rows are in the main file
    w.executemany("INSERT INTO t VALUES (?)", [(1000 + i,) for i in range(8)])
    w.commit()                                        # 8 newest rows exist only in the -wal
    with patch.object(db_client.settings, "db_path", str(path)), patch.object(db_client.settings, "db_immutable", False):
        yield path, w
    w.close()


def count(sql_conn):
    return sql_conn.execute("SELECT COUNT(*) FROM t").fetchone()[0]


def test_default_connection_sees_rows_that_are_only_in_the_wal(live_db):
    conn = db_client.open_readonly()
    try:
        assert count(conn) == 108
    finally:
        conn.close()


def test_the_old_immutable_open_really_was_stale(live_db):
    path, _ = live_db
    stale = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    try:
        assert count(stale) == 100               # proves the bug these tests guard against
    finally:
        stale.close()


def test_query_tool_returns_the_newest_rows(live_db):
    out = db_client.query("SELECT COUNT(*) AS n FROM t")
    assert out["rows"] == [[108]]


def test_db_immutable_setting_opts_in_to_the_frozen_mode(live_db):
    with patch.object(db_client.settings, "db_immutable", True):
        conn = db_client.open_readonly()
        try:
            assert count(conn) == 100
        finally:
            conn.close()


def test_falls_back_to_immutable_when_a_normal_open_fails(live_db):
    path, _ = live_db
    real = sqlite3.connect
    calls = []

    class Broken:
        def execute(self, *a, **k):
            raise sqlite3.OperationalError("unable to open database file")
        def close(self): pass

    def fake_connect(target, **kw):
        calls.append(target)
        return Broken() if len(calls) == 1 else real(target, **kw)

    with patch.object(db_client.sqlite3, "connect", fake_connect):
        conn = db_client.open_readonly()
    assert calls[0].endswith("mode=ro") and calls[1].endswith("immutable=1")
    conn.close()
