"""TR-007: hidden photos and bookkeeping tables are unreachable, however the SQL is written."""
import sqlite3
from unittest.mock import patch

import pytest

from retrieval import db_client

# Same shape as TravelNet's photos_visible view (database/photos/files.py).
VIEW = """
CREATE VIEW photos_visible AS
SELECT pm.id AS photo_id, pm.taken_at, pm.latitude, pm.longitude, pm.album
FROM photo_metadata pm LEFT JOIN photo_files pf ON pf.photo_id = pm.id
WHERE COALESCE(pf.hidden, 0) = 0 AND pf.deleted_at IS NULL
"""


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    c = sqlite3.connect(path)
    c.executescript("""
        CREATE TABLE photo_metadata (id INTEGER PRIMARY KEY, file_path TEXT, raw_exif TEXT, taken_at TEXT,
                                     latitude REAL, longitude REAL, album TEXT);
        CREATE TABLE photo_files (photo_id INTEGER PRIMARY KEY, path TEXT, hidden INTEGER, deleted_at TEXT, note TEXT);
        CREATE TABLE transactions (id INTEGER, amount REAL);
        CREATE TABLE log_digest (id INTEGER, message TEXT);
        CREATE TABLE journal_draft_edits (id INTEGER, body TEXT);
        INSERT INTO photo_metadata VALUES (1,'/p/1.heic','{"a":1}','2026-09-01',1.0,2.0,'Trip');
        INSERT INTO photo_metadata VALUES (2,'/p/SECRET.heic','{"gps":"x"}','2026-09-02',-37.8,145.0,'Hidden album');
        INSERT INTO photo_files VALUES (1,'a.jpg',0,NULL,NULL);
        INSERT INTO photo_files VALUES (2,'b.jpg',1,NULL,'private note');
        INSERT INTO transactions VALUES (1, -5.5);
        INSERT INTO log_digest VALUES (1, 'some log with coordinates');
        INSERT INTO journal_draft_edits VALUES (1, 'draft');
    """)
    c.execute(VIEW)
    c.commit()
    c.close()
    with patch.object(db_client.settings, "db_path", str(path)):
        yield path


def ids(out):
    return sorted(r[0] for r in out["rows"])


def test_view_returns_only_visible_photos(db):
    out = db_client.query("SELECT photo_id FROM photos_visible")
    assert "error" not in out and ids(out) == [1]


def test_normal_tables_still_work(db):
    out = db_client.query("SELECT SUM(amount) FROM transactions")
    assert out["rows"] == [[-5.5]]


@pytest.mark.parametrize("sql", [
    "SELECT * FROM photo_metadata",
    "SELECT * FROM photo_files",
    "SELECT id FROM photo_metadata WHERE id = 2",
    "SELECT m.id FROM photo_metadata AS m",
    "SELECT v.photo_id FROM photos_visible v JOIN photo_files f ON f.photo_id = v.photo_id",
    "SELECT photo_id FROM photos_visible WHERE photo_id IN (SELECT photo_id FROM photo_files WHERE hidden = 1)",
    "SELECT photo_id FROM photos_visible UNION SELECT id FROM photo_metadata",
    "WITH x AS (SELECT * FROM photo_metadata) SELECT * FROM x",
    "SELECT (SELECT file_path FROM photo_metadata WHERE id = 2)",
    "SELECT * FROM main.photo_metadata",
    "SELECT * FROM PHOTO_METADATA",
    "SELECT rowid FROM photo_files",
    "SELECT rowid FROM photo_metadata WHERE id = 2",
    "SELECT count(*) FROM photo_files WHERE hidden = 1",
])
def test_base_photo_tables_are_unreachable_in_any_shape(db, sql):
    out = db_client.query(sql)
    assert out["rows"] == [] and "not available" in out["error"]


@pytest.mark.parametrize("table", ["log_digest", "journal_draft_edits"])
def test_bookkeeping_tables_are_refused(db, table):
    out = db_client.query(f"SELECT * FROM {table}")
    assert out["rows"] == [] and "not available" in out["error"]


def test_view_does_not_expose_file_pointers(db):
    out = db_client.query("SELECT * FROM photos_visible")
    assert not set(out["columns"]) & {"file_path", "raw_exif", "path", "note", "hidden"}


def test_only_reads_are_allowed(db):
    for sql in ("DELETE FROM transactions", "ATTACH DATABASE ':memory:' AS x", "PRAGMA table_info(transactions)"):
        with pytest.raises(ValueError):
            db_client.query(sql)


def test_schema_shown_to_the_model_matches_what_it_may_read(db):
    schema = db_client.get_schema()
    assert "-- photos_visible" in schema and "-- transactions" in schema
    for hidden in ("photo_metadata", "photo_files", "log_digest", "journal_draft_edits"):
        assert f"-- {hidden}\n" not in schema
    assert "file_path" not in schema.split("-- photos_visible")[1].split("\n\n")[0]


def test_known_limit_a_bare_row_count_of_a_photo_table_is_not_blocked(db):
    """SQLite reports a column-less read for count(*); no column value is read, so only a total can be learned."""
    out = db_client.query("SELECT count(*) FROM photo_files")
    assert out["rows"] == [[2]]
