"""Apple import payloads and indexing of entries pushed by TravelNet."""
import asyncio
from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from ingestion.journal import entries as entries_mod
from ingestion.journal.entries import build_metadata, embedding_text, upsert_entries
from ingestion.journal.ingest import entry_text, to_import_payload
from ingestion.journal.parse import JournalEntry, LocationData, MoodData, WeatherData


def _apple(**kw):
    base = dict(
        filename="2026-09-05_2026-09-04-Fri_20_04_02_-0700.html",
        timestamp_local=datetime(2026, 9, 4, 20, 4, 2),
        timestamp_utc=datetime(2026, 9, 5, 3, 4, 2, tzinfo=timezone.utc),
        utc_offset_str="-0700",
        mood=MoodData(["Content"], ["Hobbies"]), energy=4, day_rating_raw=8,
        location=LocationData(town="Seattle", country="United States", latitude=47.6, longitude=-122.3),
        weather=WeatherData(temp_c=17, condition="Cloudy"), tags=["hike", "kate"],
        best_moment="snoqualmie falls hike", low_moment="None", who_with="kate",
        transport="none", rough_spend=None, journal_prose="A good day.", asset_uuids=[],
    )
    base.update(kw)
    return JournalEntry(**base)


def test_template_fields_fold_into_text_skipping_empties():
    assert entry_text(_apple()) == "A good day.\n\nBest moment: snoqualmie falls hike\nWho with: kate"


def test_import_payload_uses_local_date_and_carries_enrichment():
    p = to_import_payload(_apple())
    assert p["import_key"] == "2026-09-05_2026-09-04-Fri_20_04_02_-0700"
    assert p["ts_utc"] == "2026-09-05T03:04:02Z" and p["local_date"] == "2026-09-04"
    assert p["tags"] == "hike, kate" and p["rating"] == 8 and p["energy"] == 4
    assert p["enrichment"]["location"]["town"] == "Seattle"
    assert p["enrichment"]["mood"] == {"labels": ["Content"], "associations": ["Hobbies"]}


def _e(**kw):
    base = dict(id="x", text="Hiked to the falls.", ts_utc="2026-09-05T03:04:02Z", local_date="2026-09-04",
                covers_start="2026-09-04", covers_end="2026-09-04", source="quick",
                provenance="contemporaneous", town="Seattle", country="United States",
                valence=0.5, valence_source="healthkit", mood_labels=["content"], mood_associations=[])
    base.update(kw)
    return base


def test_embedding_text_header():
    assert embedding_text(_e()).startswith("Friday 2026-09-04 · Seattle, United States\n\nHiked")
    retro = embedding_text(_e(provenance="retro", lag_days=66, covers_end="2026-09-06"))
    assert "2026-09-04 to 2026-09-06" in retro.splitlines()[0] and "written 66 days later" in retro.splitlines()[0]
    assert "unconfirmed" in embedding_text(_e(provenance="drafted_from_telemetry"))


def test_metadata_is_chroma_safe_and_dates_are_the_day_covered():
    m = build_metadata(_e(lag_days=None, rating=None), "h")
    assert m["date"] == "2026-09-04" and m["valence"] == 0.5 and m["mood_labels"] == "content"
    assert m["date_ord"] == m["date_end_ord"] == date(2026, 9, 4).toordinal()   # numeric, for range filters
    assert all(isinstance(v, (str, int, float, bool)) for v in m.values())   # no None / lists
    assert "day_rating" not in m and "lag_days" not in m


class FakeCollection:
    def __init__(self, existing=None):
        self.docs = dict(existing or {})
        self.upserts, self.updates, self.deleted = [], [], []
    def get(self, include=None):
        return {"ids": list(self.docs), "metadatas": list(self.docs.values())}
    def upsert(self, ids, documents, embeddings, metadatas):
        self.upserts.append(ids[0]); self.docs[ids[0]] = metadatas[0]
    def update(self, ids, metadatas):   # no `documents`: Chroma would re-embed with its default model
        self.updates.append(ids[0]); self.docs[ids[0]] = metadatas[0]
    def delete(self, ids):
        self.deleted += ids
        for i in ids: self.docs.pop(i)


def _run(entries, collection, reconcile=False, delete_ids=None):
    provider = MagicMock(); calls = []
    async def embed(t): calls.append(t); return [0.0]
    provider.embed = embed
    with patch("retrieval.chroma_client.get_collection", return_value=collection), \
         patch("llm.provider.get_provider", return_value=provider):
        return asyncio.run(upsert_entries(entries, reconcile, delete_ids)), calls


def test_unchanged_entries_skip_embedding_and_reconcile_deletes_stale():
    col = FakeCollection()
    r, calls = _run([_e(id="a"), _e(id="b")], col)
    assert r == {"embedded": 2, "refreshed": 0, "deleted": 0} and len(calls) == 2

    col.docs["old-filename-id"] = {"content_hash": "zzz"}
    r, calls = _run([_e(id="a"), _e(id="b", valence=0.9)], col, reconcile=True)
    assert r == {"embedded": 0, "refreshed": 2, "deleted": 1} and calls == []   # metadata-only change
    assert col.deleted == ["old-filename-id"] and col.docs["b"]["valence"] == 0.9


def test_text_change_re_embeds_and_empty_reconcile_is_refused():
    col = FakeCollection()
    _run([_e(id="a")], col)
    r, calls = _run([_e(id="a", text="Edited text")], col)
    assert r["embedded"] == 1 and len(calls) == 1
    with pytest.raises(ValueError):
        _run([], col, reconcile=True)


def test_delete_ids_drop_hidden_entries_from_the_index_without_embedding_anything():
    col = FakeCollection()
    _run([_e(id="a"), _e(id="b")], col)
    r, calls = _run([], col, delete_ids=["b", "never-indexed"])
    assert r == {"embedded": 0, "refreshed": 0, "deleted": 1} and calls == []
    assert list(col.docs) == ["a"]


def test_a_full_reconcile_does_not_double_count_an_entry_dropped_in_the_same_push():
    col = FakeCollection()
    _run([_e(id="a"), _e(id="b")], col)
    r, _ = _run([_e(id="a")], col, reconcile=True, delete_ids=["b"])
    assert r["deleted"] == 1 and list(col.docs) == ["a"]
