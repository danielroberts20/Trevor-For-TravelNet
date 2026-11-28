"""Journal parsing timestamps and the HealthKit mood join."""
import sqlite3
from datetime import datetime, timezone

import pytest

from ingestion.journal.mood import find_mood
from ingestion.journal.parse import JournalEntry, MoodData, _parse_filename
from ingestion.journal.ingest import _build_metadata


def _utc(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


# (filename, expected local, expected UTC) — the UTC values are the HealthKit
# state-of-mind timestamps logged seconds after each real entry.
@pytest.mark.parametrize("name,local,utc", [
    # evening, Americas: filename date is the UTC date, clock is local
    ("2026-09-05_2026-09-04-Fri_20_04_02_-0700.html", "2026-09-04T20:04:02", "2026-09-05T03:04:02Z"),
    ("2026-06-15_2026-06-14-Sun_20_05_45_-0400.html", "2026-06-14T20:05:45", "2026-06-15T00:05:45Z"),
    # morning: UTC date == local date
    ("2026-06-12_2026-06-11-Thu_09_25_33_-0400.html", "2026-06-12T09:25:33", "2026-06-12T13:25:33Z"),
    ("2026-08-24_2026-08-24-Mon_11_30_48_-0700.html", "2026-08-24T11:30:48", "2026-08-24T18:30:48Z"),
    # positive offset, same day
    ("2026-04-07_2026-04-07-Tue_19_27_37_+0100.html", "2026-04-07T19:27:37", "2026-04-07T18:27:37Z"),
    # positive offset across midnight: local date is AFTER the UTC date
    ("2026-04-07_2026-04-08-Wed_00_30_00_+0100.html", "2026-04-08T00:30:00", "2026-04-07T23:30:00Z"),
])
def test_filename_timestamps(name, local, utc):
    local_dt, utc_dt, _ = _parse_filename(name)
    assert local_dt.isoformat() == local
    assert utc_dt == _utc(utc)


def _db():
    c = sqlite3.connect(":memory:")
    c.executescript("""
    CREATE TABLE state_of_mind (id TEXT PRIMARY KEY, kind TEXT, start_ts TEXT, end_ts TEXT,
        valence REAL, classification TEXT);
    CREATE TABLE mood_labels (som_id TEXT, label TEXT);
    CREATE TABLE mood_associations (som_id TEXT, association TEXT);
    """)
    return c


def _entry(utc, labels=()):
    return JournalEntry(
        filename="x.html", timestamp_local=utc.replace(tzinfo=None), timestamp_utc=utc,
        utc_offset_str="+0000", mood=MoodData(list(labels), []) if labels else None,
        energy=None, day_rating_raw=None, location=None, weather=None, tags=None,
        best_moment=None, low_moment=None, who_with=None, transport=None,
        rough_spend=None, journal_prose="p",
    )


def _add(c, id, ts, valence=0.5, cls="pleasant", labels=("content",), assoc=("travel",)):
    c.execute("INSERT INTO state_of_mind VALUES (?,?,?,?,?,?)", (id, "k", ts, ts, valence, cls))
    c.executemany("INSERT INTO mood_labels VALUES (?,?)", [(id, l) for l in labels])
    c.executemany("INSERT INTO mood_associations VALUES (?,?)", [(id, a) for a in assoc])


def test_mood_joins_forward_window():
    c = _db(); _add(c, "a", "2026-09-05T03:04:11Z", 0.54)
    m = find_mood(c, _entry(_utc("2026-09-05T03:04:02Z")))
    assert (m.som_id, m.valence, m.labels, m.associations) == ("a", 0.54, ["content"], ["travel"])


def test_mood_before_entry_or_beyond_window_is_ignored():
    c = _db()
    _add(c, "before", "2026-09-05T03:03:00Z")
    _add(c, "late", "2026-09-05T04:00:00Z")
    assert find_mood(c, _entry(_utc("2026-09-05T03:04:02Z"))) is None


def test_mood_prefers_closest_then_label_overlap():
    c = _db()
    _add(c, "far", "2026-09-05T03:08:00Z", labels=("happy",))
    _add(c, "near", "2026-09-05T03:04:30Z", labels=("sad",))
    assert find_mood(c, _entry(_utc("2026-09-05T03:04:02Z"), ["happy"])).som_id == "near"
    c2 = _db()
    _add(c2, "x", "2026-09-05T03:04:30Z", labels=("sad",))
    _add(c2, "y", "2026-09-05T03:04:30Z", labels=("happy",))
    assert find_mood(c2, _entry(_utc("2026-09-05T03:04:02Z"), ["happy"])).som_id == "y"


def test_metadata_uses_local_date_and_healthkit_mood():
    c = _db(); _add(c, "a", "2026-09-05T03:04:11Z", 0.54, "pleasant", ("content", "passionate"))
    e = _entry(_utc("2026-09-05T03:04:02Z"))
    e.timestamp_local = datetime(2026, 9, 4, 20, 4, 2)
    meta = _build_metadata(e, find_mood(c, e))
    assert meta["date"] == "2026-09-04"
    assert meta["timestamp_utc"] == "2026-09-05T03:04:02Z"
    assert meta["valence"] == 0.54 and meta["valence_class"] == "pleasant"
    assert meta["mood_labels"] == "content, passionate"
