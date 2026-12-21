"""
Direct read-only interface to travel.db (TravelNet's SQLite database).

Security model:
  - Only SELECT statements are permitted, enforced at two layers:
      1. This module rejects any non-SELECT statement before execution.
      2. The system prompt instructs the LLM to only generate SELECT queries.
  - WAL mode is set on every connection to allow concurrent reads while
    TravelNet's ingest service may be writing.

Decision log: Trevor queries the DB directly rather than going through
TravelNet's FastAPI ingest service, which is write-facing and not designed
as a query API. This also means Trevor can run independently of TravelNet.
"""

import re
import sqlite3
import sqlparse
import logging
import time
import contextvars

import audit
from config import settings


logger = logging.getLogger(__name__)

QUERY_TIMEOUT_S = 10      # a model-written query that runs longer is stopped (TR-001)
MAX_ROWS = 500            # server-side ceiling on row_limit, whatever the model asks for
_PROGRESS_EVERY = 10_000  # SQLite virtual-machine steps between deadline checks


# ---------------------------------------------------------------------------------------------------------------
# What the model may read (TR-007). Enforced by SQLite itself through an authorizer, so it holds for joins,
# subqueries, CTEs and aliases, not just for the text of the query.
#   * Photos: only through the view photos_visible (TravelNet builds it without hidden/deleted photos and without
#     file paths, filenames, raw EXIF or notes). The base tables can only be read from inside that view.
#     photo_comments holds the owner's private comments; the view exposes a comment only when the owner switched
#     "Trevor can read this" on for that photo, so the raw table must be reachable ONLY through the view.
#   * Operational tables (logs, upload bookkeeping, vectors) have no travel meaning and are refused outright.
#   * The feature-correlation tables are readable on purpose (decision of 2026-12-04): they hold only figures
#     derived from daily_summary, which the model can already read. tests/test_table_policy.py pins this, so moving
#     one of them onto the deny-list has to be a deliberate change.
# ---------------------------------------------------------------------------------------------------------------
PHOTOS_VIEW = "photos_visible"
PHOTO_BASE_TABLES = frozenset({"photo_metadata", "photo_files", "photo_comments", "photo_descriptions"})
JOURNAL_VIEW = "journal_visible"
JOURNAL_BASE_TABLES = frozenset({"journal_entries"})     # the owner's "hide from Trevor" switch lives on the base table
# Base tables the model may read only from inside their view (the view drops hidden rows and private columns).
VIEW_ONLY_TABLES = {**{t: PHOTOS_VIEW for t in PHOTO_BASE_TABLES}, **{t: JOURNAL_VIEW for t in JOURNAL_BASE_TABLES}}
READABLE_ML_TABLES = frozenset({"ml_runs", "ml_daily_features", "ml_feature_correlations", "ml_baselines"})
DENIED_TABLES = frozenset({
    "log_digest", "upload_log", "trigger_log", "cron_results", "api_usage", "weather_fetch_log",
    "watchdog_heartbeat", "health_gap_events", "journal_draft_edits", "ml_day_embeddings",
    "compute_power",   # the GPU PC's wakes, leases and power-guard heartbeats (incl. admin SSH login addresses)
    "category_feedback",   # the owner's review answers on auto-categorised transactions: bookkeeping for the categoriser, not travel data
    "bank_accounts",       # bank API account settings and sync state (institutions, consent dates, errors): bookkeeping
    "transactions_staging",   # shadow copies of bank API transactions, not yet trusted: reading them would double-count spend
    "schema_version",      # the schema ledger (versions applied): bookkeeping. The `periods` table stays readable on purpose.
})


# The model may read ONLY these tables and views (allow-list, 2026-12-18). Anything not listed, including a table
# TravelNet creates tomorrow, is refused until it is added here on purpose. This replaces the old deny-list default
# ("readable unless refused"), which depended on deploying Trevor before TravelNet created a private table.
# Views are listed too; their base tables must also be listed (SQLite checks both).
READABLE_TABLES = frozenset({
    # location and places
    "location_overland", "location_overland_cleaned", "location_shortcuts", "location_unified", "location_unified_clean",
    "location_track", "location_track_smoothed", "location_noise", "known_places", "places", "place_visits", "place_visits_cleaned",
    "sub_places", "sub_place_types", "visit_sub_places", "country_transitions", "transition_timezone", "periods",
    "flights", "cellular_state",
    # health, mood, daily
    "health_heart_rate", "health_quantity", "health_sleep", "workouts", "workout_route", "state_of_mind",
    "mood_labels", "mood_associations", "daily_summary", "daily_summary_complete", "power_daily", "gap_annotations",
    # journal, photos (base tables are reachable only through photos_visible: see PHOTO_BASE_TABLES)
    JOURNAL_VIEW, PHOTOS_VIEW,
    # money and context
    "transactions", "fx_rates", "cost_of_living", "weather_daily", "weather_hourly", "place_weather",
    # derived ML outputs
    "ml_anomalies", "ml_causal_graph", "ml_destination_profiles", "ml_location_clusters",
    "ml_location_cluster_members", "ml_location_segments", "ml_segments",
}) | READABLE_ML_TABLES

# Columns the model never needs and that hold other people's details: the raw bank row (card holder name, card last
# four, payee account number, attachment) and the geocoder's raw JSON. A read of one returns NULL (SQLITE_IGNORE)
# instead of failing, so `SELECT *` keeps working. The normalised columns carry everything Trevor needs.
DENIED_COLUMNS = frozenset({
    ("transactions", "raw"), ("places", "raw_json"),
    ("location_overland", "raw_json"),   # the raw Overland point: Wi-Fi name and device id (the useful fields are columns)
    ("weather_daily", "raw_json"), ("weather_hourly", "raw_json"),
})


# The tables the current query read, for the audit counts (app/audit.py): names only, set by query().
_touched: contextvars.ContextVar = contextvars.ContextVar("db_touched", default=None)


def _authorizer(action, arg1, arg2, dbname, source):
    verdict = _decide(action, arg1, arg2, dbname, source)
    if action == sqlite3.SQLITE_READ and verdict != sqlite3.SQLITE_DENY and arg1 and not arg1.lower().startswith("sqlite_"):
        seen = _touched.get()
        if seen is not None:
            seen.add(arg1.lower())
    return verdict


def _decide(action, arg1, arg2, dbname, source):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        table = (arg1 or "").lower()
        if table in DENIED_TABLES:
            return sqlite3.SQLITE_DENY
        # SQLite also reports a column-less read when it merely scans a table (count(*), SELECT 1, and the scan behind a
        # view). No column value is read, so the only thing it can reveal is a row count; every real column
        # (including rowid) is reported separately and checked below.
        if table in VIEW_ONLY_TABLES:
            if arg2 and (source or "").lower() != VIEW_ONLY_TABLES[table]:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if table.startswith("sqlite_"):          # the schema tables (sqlite_master): the model is shown the schema
            return sqlite3.SQLITE_OK
        if table not in READABLE_TABLES:
            return sqlite3.SQLITE_DENY           # allow-list: unknown or new tables are refused by default
        if arg2 and (table, arg2.lower()) in DENIED_COLUMNS:
            return sqlite3.SQLITE_IGNORE         # reads as NULL
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY       # nothing but reads: no writes, PRAGMA, ATTACH, ...


def open_replica() -> sqlite3.Connection:
    """The daily read replica, for background jobs. TravelNet writes it as a finished rollback-mode file and swaps it
    in atomically, so it is opened immutable: no -wal or -shm files are needed on the read-only mount."""
    return sqlite3.connect(f"file:{settings.db_replica_path}?mode=ro&immutable=1", uri=True)


def replica_info() -> dict:
    """Whether the replica exists and how old it is: background insights quote this as their "as of"."""
    import os
    from datetime import datetime, timezone
    try:
        mtime = os.stat(settings.db_replica_path).st_mtime
    except OSError:
        return {"exists": False, "as_of": None, "age_seconds": None}
    return {"exists": True, "as_of": datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "age_seconds": int(max(0, time.time() - mtime))}


def open_readonly() -> sqlite3.Connection:
    """Read-only connection that sees everything TravelNet has committed, including the not-yet-checkpointed -wal.

    `immutable=1` would tell SQLite the file never changes, so it would skip the -wal and serve stale data (TR-003);
    it is used only when DB_IMMUTABLE is set (a frozen snapshot) or as a last resort when the live database cannot be
    opened normally (for example a read-only mount with no -shm file yet).
    """
    base = f"file:{settings.db_path}?mode=ro"
    if not settings.db_immutable:
        conn = sqlite3.connect(base, uri=True)
        try:
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()      # fail now, not on the first real query
            return conn
        except sqlite3.OperationalError as e:
            conn.close()
            logger.warning("Could not open the database normally (%s); falling back to a possibly stale immutable read", e)
    return sqlite3.connect(f"{base}&immutable=1", uri=True)


def _get_conn(replica: bool = False) -> sqlite3.Connection:
    conn = open_replica() if replica else open_readonly()
    conn.row_factory = sqlite3.Row
    conn.set_authorizer(_authorizer)
    return conn


def _is_select(sql: str) -> bool:
    # Filter out empty tokens (trailing semicolons produce a None-type statement)
    parsed = [s for s in sqlparse.parse(sql.strip()) if s.get_type() is not None]
    if len(parsed) != 1:
        return False
    return parsed[0].get_type() == "SELECT"


def query(sql: str, params: tuple = (), row_limit: int = 100, timeout_s: float | None = None, replica: bool = False) -> dict:
    if not _is_select(sql):
        raise ValueError(f"Only SELECT queries are permitted. Got: {sql[:80]!r}")
    try:
        row_limit = int(row_limit)
    except (TypeError, ValueError):
        row_limit = 100
    row_limit = max(1, min(row_limit, MAX_ROWS))
    deadline = time.monotonic() + (QUERY_TIMEOUT_S if timeout_s is None else timeout_s)
    touched: set = set()
    conn = _get_conn(replica)
    touch_token = _touched.set(touched)
    # Abort the statement once the deadline passes: SQLite raises "interrupted" from inside the query.
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, _PROGRESS_EVERY)
    try:
        cursor = conn.execute(sql, params)
        columns = [desc[0] for desc in cursor.description]
        rows = cursor.fetchmany(row_limit + 1)
        truncated = len(rows) > row_limit
        rows = rows[:row_limit]
        audit.note_query(touched, len(rows))
        return {
            "columns": columns,
            "rows": [list(row) for row in rows],
            "row_count": len(rows),
            "truncated": truncated,
        }
    except Exception as e:
        if time.monotonic() > deadline and "interrupt" in str(e).lower():
            logger.warning("Query stopped after the %ss deadline: %s", QUERY_TIMEOUT_S, sql[:200])
            error = (f"The query was stopped after {QUERY_TIMEOUT_S} seconds. "
                     "Make it cheaper: filter by date, select fewer columns, avoid joining large tables, add LIMIT.")
        elif "prohibited" in str(e).lower() or "not authorized" in str(e).lower():
            error = (f"That table is not available. Photos can only be queried through the view {PHOTOS_VIEW}; "
                     "log and bookkeeping tables are off limits.")
        else:
            error = str(e)
        return {
            "columns": [],
            "rows": [],
            "row_count": 0,
            "truncated": False,
            "error": error,
        }
    finally:
        _touched.reset(touch_token)
        conn.close()

def _hide_denied_columns(table: str, sql: str) -> str:
    """Drop the definition lines of columns the model may not read, so it is not shown (or tempted by) them."""
    cols = {c for t, c in DENIED_COLUMNS if t == (table or "").lower()}
    if not cols:
        return sql
    keep = [ln for ln in sql.split("\n")
            if not (ln.strip().strip('"`[').split(" ")[0].rstrip('"`],').lower() in cols)]
    sql = "\n".join(keep)
    for col in cols:      # a one-line CREATE TABLE: drop ", col TYPE ..." up to the next comma or the closing bracket
        sql = re.sub(rf'\s*,\s*["`\[]?{re.escape(col)}["`\]]?\s+\w+[^,)]*', "", sql, flags=re.IGNORECASE)
    return sql


def get_schema() -> str:
    try:
        result = query(
            "SELECT name, sql FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name;"
        )
        columns = result["columns"]  # ["name", "sql"]
        name_idx = columns.index("name")
        sql_idx = columns.index("sql")

        schema = "\n\n".join(
            f"-- {row[name_idx]}\n{_hide_denied_columns(row[name_idx], row[sql_idx])}"
            for row in result["rows"]
            if row[sql_idx] and not row[name_idx].startswith("sqlite_")
            and row[name_idx].lower() in READABLE_TABLES   # the model must not be shown what it cannot read
        )
        logger.info(f"Schema loaded: {len(result['rows'])} tables")
        return schema
    except Exception as e:
        logger.warning(f"Schema load failed: {e}")
        return ""