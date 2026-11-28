"""
Mood join: attach HealthKit valence to a journal entry.

Apple Journal's export has no valence; it lives only in TravelNet's
`state_of_mind` table (from Health Auto Export). Per the README the join is a
forward-only window [T, T+45min] from the entry's creation time, because the
Shortcut creates the entry first and the mood is logged afterwards.

If several records fall in the window the closest to T wins; label overlap with
the entry's own sidecar labels only breaks ties.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Optional

from ingestion.journal.parse import JournalEntry

WINDOW = timedelta(minutes=45)
_TS_FMT = "%Y-%m-%dT%H:%M:%SZ"


@dataclass
class MoodMatch:
    som_id: str
    valence: float
    classification: str
    labels: list[str] = field(default_factory=list)
    associations: list[str] = field(default_factory=list)


def find_mood(conn: sqlite3.Connection, entry: JournalEntry) -> Optional[MoodMatch]:
    """Return the state_of_mind record matching `entry`, or None."""
    start = entry.timestamp_utc
    rows = conn.execute(
        "SELECT id, start_ts, valence, classification FROM state_of_mind "
        "WHERE start_ts >= ? AND start_ts <= ? ORDER BY start_ts",
        (start.strftime(_TS_FMT), (start + WINDOW).strftime(_TS_FMT)),
    ).fetchall()
    if not rows:
        return None

    entry_labels = {l.lower() for l in (entry.mood.labels if entry.mood else [])}

    def _labels(som_id: str) -> list[str]:
        return [r[0] for r in conn.execute(
            "SELECT label FROM mood_labels WHERE som_id = ? ORDER BY label", (som_id,))]

    def _distance(row) -> float:
        # Parse via the same format; rows are ISO UTC strings.
        from datetime import datetime, timezone
        ts = datetime.strptime(row[1], _TS_FMT).replace(tzinfo=timezone.utc)
        return abs((ts - start).total_seconds())

    def _rank(row):
        overlap = len(entry_labels & {l.lower() for l in _labels(row[0])})
        return (_distance(row), -overlap)

    best = min(rows, key=_rank)
    som_id = best[0]
    associations = [r[0] for r in conn.execute(
        "SELECT association FROM mood_associations WHERE som_id = ? ORDER BY association",
        (som_id,))]
    return MoodMatch(
        som_id=som_id,
        valence=best[2],
        classification=best[3],
        labels=_labels(som_id),
        associations=associations,
    )
