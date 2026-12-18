"""Background jobs read the replica; chat keeps reading the live database. Same guard on both."""
import sqlite3
from unittest.mock import patch

import pytest

from retrieval import db_client


def make(path, v):
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE daily_summary (date TEXT, v TEXT)")
    c.execute("INSERT INTO daily_summary VALUES ('2026-12-18', ?)", (v,))
    c.commit()
    c.close()


def test_replica_query_reads_the_replica_and_default_reads_live(tmp_path):
    make(tmp_path / "live.db", "live")
    make(tmp_path / "replica.db", "replica")
    with patch.object(db_client.settings, "db_path", str(tmp_path / "live.db")), \
         patch.object(db_client.settings, "db_replica_path", str(tmp_path / "replica.db")), \
         patch.object(db_client.settings, "db_immutable", False):
        assert db_client.query("SELECT v FROM daily_summary")["rows"] == [["live"]]
        assert db_client.query("SELECT v FROM daily_summary", replica=True)["rows"] == [["replica"]]


def test_the_table_guard_applies_to_the_replica_too(tmp_path):
    make(tmp_path / "replica.db", "x")
    c = sqlite3.connect(tmp_path / "replica.db")
    c.execute("CREATE TABLE log_digest (m TEXT)")
    c.commit()
    c.close()
    with patch.object(db_client.settings, "db_replica_path", str(tmp_path / "replica.db")):
        out = db_client.query("SELECT * FROM log_digest", replica=True)
        assert out["rows"] == [] and "not available" in out["error"]
        with pytest.raises(ValueError):
            db_client.query("DELETE FROM daily_summary", replica=True)


def test_replica_info_reports_age_or_absence(tmp_path):
    make(tmp_path / "replica.db", "x")
    with patch.object(db_client.settings, "db_replica_path", str(tmp_path / "replica.db")):
        info = db_client.replica_info()
        assert info["exists"] and info["age_seconds"] < 60 and info["as_of"].endswith("Z")
    with patch.object(db_client.settings, "db_replica_path", str(tmp_path / "none.db")):
        assert db_client.replica_info() == {"exists": False, "as_of": None, "age_seconds": None}
