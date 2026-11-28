"""Journal filename timestamps."""
from datetime import datetime, timezone

import pytest

from ingestion.journal.parse import _parse_filename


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
