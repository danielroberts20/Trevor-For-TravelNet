"""retrieval/periods.py and its users (step 4): the journal ingest filter and the retro limit in search_journal."""
import asyncio
import sqlite3
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from config import settings
from ingestion.journal import ingest as ingest_mod
from retrieval import periods
from tools import search_journal as sj


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    c = sqlite3.connect(path)
    c.executescript("""
        CREATE TABLE periods (id INTEGER PRIMARY KEY, name TEXT, kind TEXT, start_date TEXT, end_date TEXT, journal_retro_days INTEGER);
        INSERT INTO periods VALUES (1, 'Travel', 'travel', '2026-06-11', '2029-05-31', NULL);
        INSERT INTO periods VALUES (2, 'Home', 'home', '2029-06-01', NULL, 10);
    """)
    c.commit(); c.close()
    with patch.object(settings, "db_path", str(path)):
        yield path


def test_first_start_and_order(db):
    assert periods.first_period_start() == "2026-06-11"


def test_retro_days_follow_the_period(db):
    assert periods.retro_days_for("2026-07-01") == 3          # the trip sets none: the default
    assert periods.retro_days_for("2029-06-02") == 10         # home sets its own
    assert periods.retro_days_for("2026-01-01") == 3          # before every period
    assert periods.retro_days_for(None) == 3


def test_missing_table_or_column_gives_defaults(tmp_path):
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()
    with patch.object(settings, "db_path", str(path)):
        assert periods.load_periods() == [] and periods.first_period_start() is None
        assert periods.retro_days_for("2026-07-01") == 3
    old = tmp_path / "old.db"
    c = sqlite3.connect(old)
    c.execute("CREATE TABLE periods (id INTEGER, start_date TEXT, end_date TEXT)")   # no journal_retro_days or kind yet
    c.commit(); c.close()
    with patch.object(settings, "db_path", str(old)):
        assert periods.load_periods() == []


def test_unreadable_database_gives_defaults(tmp_path):
    with patch.object(settings, "db_path", str(tmp_path / "nope.db")):
        assert periods.first_period_start() is None


def test_periods_are_readable_but_the_ledger_is_not_for_the_model():
    from retrieval import db_client
    assert "periods" not in db_client.DENIED_TABLES and "schema_version" in db_client.DENIED_TABLES


def test_reliability_uses_the_given_limit():
    assert "fairly fresh" in sj.describe_reliability("retro", 8, None, 10)
    assert "reconstructed from memory" in sj.describe_reliability("retro", 8)


def test_format_result_reads_the_period_limit(db):
    hit = {"id": "e1", "text": "t", "metadata": {"provenance": "retro", "lag_days": 8, "date": "2029-06-02"}}
    assert "fairly fresh" in sj.format_result(hit)["reliability"]
    hit["metadata"]["date"] = "2026-07-01"
    assert "reconstructed from memory" in sj.format_result(hit)["reliability"]


# ---- ingest filter ----------------------------------------------------------

def _entry(day):
    return SimpleNamespace(timestamp_local=datetime.fromisoformat(f"{day}T10:00:00"), journal_prose="text")


def _run(tmp_path, days):
    entries = tmp_path / "Entries"
    entries.mkdir(exist_ok=True)
    for i, d in enumerate(days):
        (entries / f"{i}.html").write_text("x")
    by_name = {f"{i}.html": _entry(d) for i, d in enumerate(days)}
    sent = []

    async def fake_send(payloads):
        sent.extend(payloads)
        return {"received": len(payloads), "inserted": len(payloads), "skipped": 0}

    with patch.object(ingest_mod, "parse_entry", lambda p, r: by_name[p.name]), \
         patch.object(ingest_mod, "to_import_payload", lambda e: e.timestamp_local.date().isoformat()), \
         patch.object(ingest_mod, "send_to_travelnet", fake_send):
        out = asyncio.run(ingest_mod.ingest(tmp_path))
    return out, sent


def test_ingest_drops_entries_before_the_first_period(db, tmp_path):
    out, sent = _run(tmp_path, ["2026-06-10", "2026-06-11", "2026-09-01"])
    assert sent == ["2026-06-11", "2026-09-01"] and out["excluded"] == 1


def test_ingest_keeps_everything_when_periods_are_unreadable(tmp_path):
    with patch.object(settings, "db_path", str(tmp_path / "nope.db")):
        out, sent = _run(tmp_path, ["2020-01-01", "2026-09-01"])
    assert sent == ["2020-01-01", "2026-09-01"] and out["excluded"] == 0


# ---- the departure date in the system prompt (step 6a) ----------------------------------------------------------

def test_travel_start_picks_the_travel_period(db):
    assert periods.travel_start("2026-09-01") == "2026-06-11"
    assert periods.travel_start("2029-07-01") == "2026-06-11"          # after it ended, the home period does not count
    assert periods.travel_start("2026-01-01") == "2026-06-11"          # before it starts, the upcoming one


def test_travel_start_unknown_without_periods(tmp_path):
    with patch.object(settings, "db_path", str(tmp_path / "nope.db")):
        assert periods.travel_start("2026-09-01") is None


def test_prompt_uses_the_period_start_and_falls_back_to_trip_start(db, tmp_path):
    from datetime import date
    from api import prompt_handling as ph
    data = {"meta": {"trip_start": "2026-06-12", "base_city": "L", "base_country": "UK"}, "legs": []}
    assert "Trip started: 2026-06-11." in ph._render(data, date(2026, 9, 1))          # the period wins over the file
    with patch.object(settings, "db_path", str(tmp_path / "nope.db")):
        assert "Trip started: 2026-06-12." in ph._render(data, date(2026, 9, 1))      # unreadable: the file
        assert "Trip started" not in ph._render({"meta": {}, "legs": []}, date(2026, 9, 1))
