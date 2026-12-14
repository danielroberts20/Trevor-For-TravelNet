"""
retrieval/periods.py
~~~~~~~~~~~~~~~~~~~~
Trevor's read of TravelNet's `periods` table (step 4 of the long-term refactor; plans/LONG_TERM_AUDIT.md).

Replaces the TRAVEL_START_DATE env var and the hard-coded retro-lag constant. The table is readable by design
(it holds no private data); `schema_version` is not. Reads go through a read-only connection and never raise:
if the table or a column is missing, callers get "unknown" and fall back (no ingest filter, the default lag).
"""
import logging
import sqlite3
from typing import Optional

from retrieval.db_client import open_readonly

logger = logging.getLogger(__name__)

DEFAULT_RETRO_DAYS = 3   # TravelNet's JOURNAL_RETRO_COUNT_DAYS default, used when a period sets none


def load_periods() -> list[dict]:
    """Periods oldest first: start_date, end_date (None while current), journal_retro_days (None: default)."""
    try:
        conn = open_readonly()
        try:
            rows = conn.execute(
                "SELECT start_date, end_date, journal_retro_days FROM periods ORDER BY start_date"
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error as e:
        logger.warning("Could not read the periods table (%s); using defaults", e)
        return []
    return [{"start_date": r[0], "end_date": r[1], "journal_retro_days": r[2]} for r in rows]


def first_period_start(periods: Optional[list[dict]] = None) -> Optional[str]:
    """ISO date the record begins, or None when no period can be read."""
    periods = load_periods() if periods is None else periods
    return periods[0]["start_date"] if periods else None


def retro_days_for(day: Optional[str], periods: Optional[list[dict]] = None) -> int:
    """How many days after a day a retro entry still counts as fresh, from the period that day falls in."""
    if not day:
        return DEFAULT_RETRO_DAYS
    periods = load_periods() if periods is None else periods
    hit = None
    for p in periods:
        if p["start_date"] <= day and (p["end_date"] is None or day <= p["end_date"]):
            hit = p
    if hit is None or hit["journal_retro_days"] is None:
        return DEFAULT_RETRO_DAYS
    return int(hit["journal_retro_days"])
