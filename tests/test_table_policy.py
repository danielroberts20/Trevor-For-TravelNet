"""TR-007: hidden photos and bookkeeping tables are unreachable, however the SQL is written."""
import sqlite3
from unittest.mock import patch

import pytest

from retrieval import db_client

# Same shape as TravelNet's photos_visible view (database/photos/files.py).
VIEW = """
CREATE VIEW photos_visible AS
SELECT pm.id AS photo_id, pm.taken_at, pm.latitude, pm.longitude, pm.album,
       CASE WHEN pc.trevor_visible = 1 THEN pc.comment END AS comment
FROM photo_metadata pm LEFT JOIN photo_files pf ON pf.photo_id = pm.id
LEFT JOIN photo_comments pc ON pc.photo_id = pm.id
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
        CREATE TABLE photo_comments (photo_id INTEGER PRIMARY KEY, comment TEXT NOT NULL, trevor_visible INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE transactions (id INTEGER, amount REAL);
        CREATE TABLE log_digest (id INTEGER, message TEXT);
        CREATE TABLE journal_draft_edits (id INTEGER, body TEXT);
        CREATE TABLE compute_power (id INTEGER, last_heartbeat_json TEXT);
        CREATE TABLE category_feedback (id TEXT, category TEXT);
        CREATE TABLE bank_accounts (id INTEGER, institution TEXT, last_error TEXT);
        CREATE TABLE transactions_staging (id TEXT, amount REAL);
        CREATE TABLE schema_version (version INTEGER, note TEXT);
        CREATE TABLE periods (id INTEGER, name TEXT, kind TEXT, start_date TEXT);
        INSERT INTO periods VALUES (1, 'Travel', 'travel', '2026-06-11');
        INSERT INTO photo_metadata VALUES (1,'/p/1.heic','{"a":1}','2026-09-01',1.0,2.0,'Trip');
        INSERT INTO photo_metadata VALUES (2,'/p/SECRET.heic','{"gps":"x"}','2026-09-02',-37.8,145.0,'Hidden album');
        INSERT INTO photo_files VALUES (1,'a.jpg',0,NULL,NULL);
        INSERT INTO photo_files VALUES (2,'b.jpg',1,NULL,'private note');
        INSERT INTO photo_comments VALUES (1, 'shared: best coffee', 1);
        INSERT INTO photo_comments VALUES (2, 'HIDDEN-PHOTO-COMMENT shared flag on', 1);
        INSERT INTO photo_comments VALUES (3, 'PRIVATE-COMMENT not shared', 0);
        INSERT INTO photo_metadata VALUES (3,'/p/3.heic','{"a":3}','2026-09-03',3.0,4.0,'Trip');
        INSERT INTO photo_files VALUES (3,'c.jpg',0,NULL,NULL);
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
    assert "error" not in out and ids(out) == [1, 3]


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
    "SELECT * FROM photo_comments",
    "SELECT comment FROM photo_comments WHERE trevor_visible = 0",
    "SELECT comment FROM PHOTO_COMMENTS",
    "SELECT * FROM main.photo_comments",
    "SELECT rowid FROM photo_comments",
    "SELECT v.photo_id FROM photos_visible v JOIN photo_comments c ON c.photo_id = v.photo_id",
    "SELECT photo_id FROM photos_visible WHERE photo_id IN (SELECT photo_id FROM photo_comments WHERE trevor_visible = 0)",
    "SELECT (SELECT comment FROM photo_comments WHERE photo_id = 3)",
    "WITH x AS (SELECT * FROM photo_comments) SELECT * FROM x",
    "SELECT count(*) FROM photo_comments WHERE trevor_visible = 0",
])
def test_base_photo_tables_are_unreachable_in_any_shape(db, sql):
    out = db_client.query(sql)
    assert out["rows"] == [] and "not available" in out["error"]


def test_journeys_stay_unreadable_while_their_modes_are_guesses():
    assert "ml_location_segments" not in db_client.READABLE_TABLES


def test_place_clusters_stay_unreadable_while_the_model_is_in_shadow():
    assert not {"ml_location_clusters", "ml_location_cluster_members"} & db_client.READABLE_TABLES


@pytest.mark.parametrize("table", ["log_digest", "journal_draft_edits", "compute_power", "category_feedback",
                                   "bank_accounts", "transactions_staging", "schema_version"])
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
    assert out["rows"] == [[3]]


def test_known_limit_a_bare_row_count_of_the_comments_table_can_reveal_how_many_exist_never_what_they_say(db):
    """Same SQLite behaviour: a column-less count reads no column. The total (shared and private) is learnable; no
    comment text is, and any query that touches a column of photo_comments outside the view is denied."""
    assert db_client.query("SELECT count(*) FROM photo_comments")["rows"] == [[3]]
    for sql in ("SELECT comment FROM photo_comments", "SELECT max(comment) FROM photo_comments",
                "SELECT count(*) FROM photo_comments WHERE comment LIKE '%PRIVATE%'"):
        out = db_client.query(sql)
        assert out["rows"] == [] and "not available" in out["error"], sql


def test_comments_come_through_the_view_only_when_shared_and_never_for_hidden_photos(db):
    out = db_client.query("SELECT photo_id, comment FROM photos_visible ORDER BY photo_id")
    assert "error" not in out
    assert out["rows"] == [[1, "shared: best coffee"], [3, None]]       # 2 is hidden (absent); 3 is private (NULL)
    flat = str(db_client.query("SELECT * FROM photos_visible"))
    assert "HIDDEN-PHOTO-COMMENT" not in flat and "PRIVATE-COMMENT" not in flat
    assert "HIDDEN-PHOTO-COMMENT" not in str(db_client.query("SELECT comment FROM photos_visible WHERE comment IS NOT NULL"))


# Feature correlations (TravelNet ml_runs / ml_daily_features / ml_feature_correlations): readable by decision.
ML_TABLES = ("ml_runs", "ml_daily_features", "ml_feature_correlations", "ml_baselines")


def test_feature_correlation_tables_are_a_deliberate_readable_set():
    assert set(ML_TABLES) == db_client.READABLE_ML_TABLES
    assert db_client.READABLE_ML_TABLES.isdisjoint(db_client.DENIED_TABLES)
    assert db_client.READABLE_ML_TABLES.isdisjoint(db_client.PHOTO_BASE_TABLES)


@pytest.fixture
def ml_db(db):
    c = sqlite3.connect(db)
    c.executescript("""
        CREATE TABLE ml_runs (id INTEGER PRIMARY KEY, model TEXT, status TEXT);
        CREATE TABLE ml_daily_features (run_id INTEGER, date TEXT, feature TEXT, value REAL, baseline REAL);
        CREATE TABLE ml_feature_correlations (run_id INTEGER, view TEXT, lag INTEGER, feature_x TEXT,
                                              feature_y TEXT, n INTEGER, spearman_rho REAL);
        CREATE TABLE ml_baselines (scope TEXT, scope_key TEXT, feature TEXT, median REAL, spread REAL, n INTEGER);
        INSERT INTO ml_baselines VALUES ('country', 'nz', 'steps', 9000, 1500, 12);
        INSERT INTO ml_runs VALUES (1, 'feature_correlations', 'success');
        INSERT INTO ml_daily_features VALUES (1, '2026-09-01', 'steps', 8000, 7500);
        INSERT INTO ml_feature_correlations VALUES (1, 'day_to_day', 0, 'avg_hrv_ms', 'sleep_hours', 120, 0.33);
    """)
    c.commit()
    c.close()
    return db


@pytest.mark.parametrize("table", ML_TABLES)
def test_feature_correlation_tables_can_be_read_and_are_shown_to_the_model(ml_db, table):
    out = db_client.query(f"SELECT COUNT(*) FROM {table}")
    assert "error" not in out and out["rows"] == [[1]]
    assert f"-- {table}\n" in db_client.get_schema()


def test_correlations_join_to_their_run(ml_db):
    out = db_client.query("""SELECT c.spearman_rho FROM ml_feature_correlations c
                             JOIN ml_runs r ON r.id = c.run_id WHERE r.status = 'success'""")
    assert out["rows"] == [[0.33]]


def test_category_feedback_is_denied():
    assert "category_feedback" in db_client.DENIED_TABLES


def test_schema_ledger_is_denied_but_periods_are_readable(db):
    assert "schema_version" in db_client.DENIED_TABLES
    assert "periods" not in db_client.DENIED_TABLES
    out = db_client.query("SELECT * FROM schema_version")
    assert out["rows"] == [] and "not available" in out["error"]
    out = db_client.query("SELECT name FROM periods")
    assert "error" not in out and out["rows"] == [["Travel"]]


def test_bank_api_tables_are_denied():
    # bank_accounts is bookkeeping; transactions_staging holds shadow rows that would double-count spend
    assert {"bank_accounts", "transactions_staging"} <= db_client.DENIED_TABLES


def test_compute_power_is_denied():
    assert "compute_power" in db_client.DENIED_TABLES


def test_place_tables_are_readable_including_visit_sub_places(tmp_path):
    # Places revamp (2026-12): visit_sub_places holds the same kind of data as place_visits,
    # which Trevor already reads. It is readable by deliberate choice, not by omission.
    path = tmp_path / "p.db"
    c = sqlite3.connect(path)
    c.executescript("""
        CREATE TABLE place_visits (id INTEGER, known_place_id INTEGER, arrived_at TEXT);
        CREATE TABLE sub_places (id INTEGER, known_place_id INTEGER, name TEXT);
        CREATE TABLE visit_sub_places (id INTEGER, visit_id INTEGER, sub_place_id INTEGER, source TEXT);
        INSERT INTO visit_sub_places VALUES (1, 1, 1, 'auto');
    """)
    c.commit()
    c.close()
    for t in ("place_visits", "sub_places", "visit_sub_places"):
        assert t not in db_client.DENIED_TABLES | db_client.PHOTO_BASE_TABLES
    with patch.object(db_client.settings, "db_path", str(path)):
        assert "-- visit_sub_places" in db_client.get_schema()


def test_create_figure_reads_through_the_same_authorizer(db):
    """2026-12-06: charts became real; their SQL must meet the same table rules as query_db."""
    from tools import create_figure
    ok = create_figure.run("bar", "SELECT id, amount FROM transactions", "id", "amount", "t")
    assert ok["figure"]["points"] == [{"x": 1, "y": -5.5}]
    for sql in ("SELECT id, LENGTH(raw_exif) AS n FROM photo_metadata",
                "SELECT id, LENGTH(message) AS n FROM log_digest",
                "SELECT photo_id AS id, trevor_visible AS n FROM photo_comments"):
        out = create_figure.run("bar", sql, "id", "n", "t")
        assert "figure" not in out and "not available" in out["error"], sql
    assert "figure" in create_figure.run("bar", "SELECT photo_id, 1 AS n FROM photos_visible", "photo_id", "n", "t")


# --- allow-list and column denies (2026-12-18, privacy audit) -------------------------------------------------------

def test_allow_list_is_disjoint_from_the_deny_sets():
    assert db_client.READABLE_TABLES.isdisjoint(db_client.DENIED_TABLES)
    assert db_client.READABLE_TABLES.isdisjoint(db_client.PHOTO_BASE_TABLES)
    assert "photos_visible" in db_client.READABLE_TABLES and "transactions" in db_client.READABLE_TABLES


@pytest.fixture
def new_table_db(db):
    c = sqlite3.connect(db)
    c.executescript("""
        CREATE TABLE brand_new_private (id INTEGER, secret TEXT);
        INSERT INTO brand_new_private VALUES (1, 'NEW-TABLE-SECRET');
        CREATE VIEW leaky AS SELECT secret FROM brand_new_private;
    """)
    c.commit()
    c.close()
    return db


@pytest.mark.parametrize("sql", [
    "SELECT * FROM brand_new_private",
    "SELECT count(*) FROM brand_new_private",
    "SELECT secret FROM leaky",
    "SELECT (SELECT secret FROM brand_new_private)",
    "WITH x AS (SELECT * FROM brand_new_private) SELECT * FROM x",
    "SELECT t.id FROM transactions t JOIN brand_new_private b ON b.id = t.id",
])
def test_a_table_that_is_not_on_the_allow_list_is_refused_by_default(new_table_db, sql):
    out = db_client.query(sql)
    assert out["rows"] == [] and "not available" in out["error"], sql


def test_a_new_table_is_not_shown_in_the_schema(new_table_db):
    schema = db_client.get_schema()
    assert "brand_new_private" not in schema and "leaky" not in schema and "-- transactions" in schema


def test_schema_tables_stay_readable_for_the_schema_listing(db):
    out = db_client.query("SELECT name FROM sqlite_master WHERE type = 'table' LIMIT 3")
    assert "error" not in out and out["rows"]


@pytest.fixture
def raw_db(db):
    c = sqlite3.connect(db)
    c.executescript("""
        DROP TABLE transactions;
        CREATE TABLE transactions (
            id INTEGER PRIMARY KEY,
            amount REAL,
            description TEXT,
            raw TEXT
        );
        INSERT INTO transactions VALUES (1, -5.5, 'coffee', '{"Card Holder Full Name": "RAW-NAME", "Payee Account Number": "RAW-ACCT"}');
        CREATE TABLE places (id INTEGER PRIMARY KEY, city TEXT, raw_json TEXT);
        INSERT INTO places VALUES (1, 'Melbourne', '{"RAW-GEOCODE": 1}');
    """)
    c.commit()
    c.close()
    return db


@pytest.mark.parametrize("sql", [
    "SELECT raw FROM transactions",
    "SELECT * FROM transactions",
    "SELECT t.raw FROM transactions AS t",
    "SELECT RAW FROM TRANSACTIONS",
    "SELECT raw_json FROM places",
    "SELECT * FROM places",
    "WITH x AS (SELECT * FROM transactions) SELECT * FROM x",
])
def test_raw_columns_read_as_null_and_never_leak(raw_db, sql):
    out = db_client.query(sql)
    assert "error" not in out, out
    flat = str(out)
    assert "RAW-NAME" not in flat and "RAW-ACCT" not in flat and "RAW-GEOCODE" not in flat


def test_raw_cannot_be_used_to_probe_values(raw_db):
    out = db_client.query("SELECT count(*) FROM transactions WHERE raw LIKE '%RAW-NAME%'")
    assert out["rows"] == [[0]]


def test_the_other_columns_still_work_with_select_star(raw_db):
    out = db_client.query("SELECT id, amount, description FROM transactions")
    assert out["rows"] == [[1, -5.5, "coffee"]]
    out = db_client.query("SELECT * FROM transactions")
    assert out["rows"][0][:3] == [1, -5.5, "coffee"]


def test_denied_columns_are_not_shown_to_the_model(raw_db):
    schema = db_client.get_schema()
    block = schema.split("-- transactions")[1].split("\n\n")[0]
    assert "description" in block and "raw" not in block.replace("description", "")
    assert "raw_json" not in schema


def test_overland_and_weather_raw_payloads_are_not_readable(db):
    c = sqlite3.connect(db)
    c.executescript("""
        CREATE TABLE location_overland (id INTEGER PRIMARY KEY, latitude REAL, raw_json TEXT);
        INSERT INTO location_overland VALUES (1, -37.8, '{"wifi": "HOME-SSID"}');
    """)
    c.commit()
    c.close()
    out = db_client.query("SELECT * FROM location_overland")
    assert "error" not in out and out["rows"][0][:2] == [1, -37.8]
    assert "HOME-SSID" not in str(out)
    assert "HOME-SSID" not in str(db_client.query("SELECT raw_json FROM location_overland"))
    assert "raw_json" not in db_client.get_schema().split("-- location_overland")[1].split("\n\n")[0]


# --- journal entries: readable only through journal_visible (the owner's "hide from Trevor" switch) -----------------

@pytest.fixture
def journal_db(db):
    c = sqlite3.connect(db)
    c.executescript("""
        CREATE TABLE journal_entries (id TEXT PRIMARY KEY, text TEXT, import_key TEXT, trevor_visible INTEGER NOT NULL DEFAULT 1);
        INSERT INTO journal_entries VALUES ('a', 'SHOWN-ENTRY', 'KEY-A', 1);
        INSERT INTO journal_entries VALUES ('b', 'HIDDEN-ENTRY', 'KEY-B', 0);
        CREATE VIEW journal_visible AS SELECT id, text FROM journal_entries WHERE trevor_visible = 1;
    """)
    c.commit()
    c.close()
    return db


def test_the_journal_view_shows_only_entries_the_owner_left_visible(journal_db):
    out = db_client.query("SELECT id, text FROM journal_visible")
    assert out["rows"] == [["a", "SHOWN-ENTRY"]]


@pytest.mark.parametrize("sql", [
    "SELECT * FROM journal_entries",
    "SELECT text FROM journal_entries WHERE trevor_visible = 0",
    "SELECT import_key FROM journal_entries",
    "SELECT id FROM journal_entries",
    "SELECT v.id FROM journal_visible v JOIN journal_entries e ON e.id = v.id",
    "SELECT id FROM journal_visible WHERE id IN (SELECT id FROM journal_entries WHERE trevor_visible = 0)",
    "SELECT (SELECT text FROM journal_entries WHERE id = 'b')",
    "WITH x AS (SELECT * FROM journal_entries) SELECT * FROM x",
    "SELECT * FROM main.journal_entries",
    "SELECT * FROM JOURNAL_ENTRIES",
    "SELECT rowid FROM journal_entries",
])
def test_the_journal_base_table_is_unreachable_in_any_shape(journal_db, sql):
    out = db_client.query(sql)
    assert out["rows"] == [] and "not available" in out["error"], sql


def test_hidden_entry_text_never_appears_through_the_view(journal_db):
    assert "HIDDEN-ENTRY" not in str(db_client.query("SELECT * FROM journal_visible"))


def test_schema_shows_the_journal_view_and_not_the_base_table(journal_db):
    schema = db_client.get_schema()
    assert "-- journal_visible" in schema and "-- journal_entries\n" not in schema
    assert "import_key" not in schema.split("-- journal_visible")[1].split("\n\n")[0]


# A view's name proves nothing: SQLite reports a CTE of the same name to the authorizer just like the view.

@pytest.mark.parametrize("sql", [
    "WITH photos_visible AS (SELECT comment FROM photo_comments) SELECT * FROM photos_visible",
    "WITH photos_visible AS (SELECT comment FROM main.photo_comments) SELECT * FROM photos_visible",
    "WITH photos_visible AS MATERIALIZED (SELECT file_path FROM photo_metadata) SELECT * FROM photos_visible",
    "SELECT comment FROM main.photo_comments",
    "SELECT name, sql FROM sqlite_temp_master",
])
def test_a_query_cannot_pose_as_a_guarded_view(db, sql):
    out = db_client.query(sql)
    assert out["rows"] == [] and "error" in out


def test_the_guarded_view_still_reads_normally_and_hides_private_comments(db):
    out = db_client.query("SELECT comment FROM photos_visible ORDER BY photo_id")
    assert "error" not in out and out["rows"] == [["shared: best coffee"], [None]]


def test_the_wise_balance_id_is_never_returned(db):
    c = sqlite3.connect(db)
    c.executescript("""
        DROP TABLE transactions;
        CREATE TABLE transactions (id TEXT, amount REAL, source TEXT, bank TEXT, raw TEXT);
        INSERT INTO transactions VALUES ('a', -1, '12345678_GBP', 'Wise', 'x'), ('b', -2, 'revolut', 'Revolut', 'y');
    """)
    c.close()
    out = db_client.query("SELECT source, raw FROM transactions ORDER BY id")
    assert out["rows"] == [["wise_GBP", None], ["revolut", None]]
    for sql in ("SELECT * FROM transactions", "SELECT source FROM main.transactions", "SELECT substr(source, 1, 8) FROM transactions",
                "WITH transactions AS (SELECT source FROM main.transactions) SELECT * FROM transactions",
                "SELECT id FROM transactions WHERE source LIKE '1234%'"):
        assert "12345678" not in str(db_client.query(sql)), sql
    assert db_client.query("SELECT id FROM transactions WHERE source LIKE '1234%'")["rows"] == []
    assert db_client.query("SELECT COUNT(*) FROM transactions WHERE source LIKE '%_GBP'")["rows"] == [[1]]
