"""Photo descriptions: the table rule, /ingest/photos, the Chroma upsert and the search_photos tool.

Privacy is the point of most of these: a description is readable only through photos_visible, the index only ever
holds what TravelNet pushed as visible, and search re-checks visibility before returning anything.
"""
import asyncio
import sqlite3
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ingestion.photos import build_metadata, doc_id, embedding_text, upsert_photos
from retrieval import db_client
from tools import search_photos as sp


def _p(**kw):
    base = dict(photo_id=57770, local_date="2026-08-14", taken_at="2026-08-14T21:05:00Z", town="Sausalito",
                country="United States", summary="A view of the Golden Gate Bridge from a hillside overlooking the bay.",
                place_type="hillside viewpoint", group="solo", occasion=None,
                keywords=["golden gate bridge", "bay", "viewpoint"], model="gemma3:12b-it-qat", prompt_version="v8b")
    base.update(kw)
    return base


# ---- the table rule: readable only through the view -----------------------------------------------------------

VIEW = """
CREATE VIEW photos_visible AS
SELECT pm.id AS photo_id, pm.taken_at, d.summary AS description
FROM photo_metadata pm LEFT JOIN photo_files pf ON pf.photo_id = pm.id
LEFT JOIN photo_descriptions d ON d.photo_id = pm.id AND d.is_current = 1 AND d.status = 'ok'
WHERE COALESCE(pf.hidden, 0) = 0 AND pf.deleted_at IS NULL
"""


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    c = sqlite3.connect(path)
    c.executescript("""
        CREATE TABLE photo_metadata (id INTEGER PRIMARY KEY, taken_at TEXT);
        CREATE TABLE photo_files (photo_id INTEGER PRIMARY KEY, hidden INTEGER, deleted_at TEXT);
        CREATE TABLE photo_comments (photo_id INTEGER PRIMARY KEY, comment TEXT, trevor_visible INTEGER);
        CREATE TABLE photo_descriptions (id INTEGER PRIMARY KEY, photo_id INTEGER, summary TEXT, first_draft TEXT,
                                         status TEXT, is_current INTEGER);
        INSERT INTO photo_metadata VALUES (1, '2026-08-14'), (2, '2026-08-15'), (3, '2026-08-16');
        INSERT INTO photo_files VALUES (1, 0, NULL), (2, 1, NULL), (3, 0, NULL);
        INSERT INTO photo_descriptions VALUES (1, 1, 'A lake with a water park.', 'draft one', 'ok', 1);
        INSERT INTO photo_descriptions VALUES (2, 2, 'HIDDEN-PHOTO-DESCRIPTION', 'draft two', 'ok', 1);
        INSERT INTO photo_descriptions VALUES (3, 3, 'FLAGGED-DESCRIPTION', 'draft three', 'flagged', 1);
    """)
    c.execute(VIEW)
    c.commit(); c.close()
    with patch.object(db_client.settings, "db_path", str(path)):
        yield path


def test_descriptions_are_a_photo_base_table():
    assert "photo_descriptions" in db_client.PHOTO_BASE_TABLES


@pytest.mark.parametrize("sql", [
    "SELECT * FROM photo_descriptions",
    "SELECT summary FROM photo_descriptions WHERE photo_id = 2",
    "SELECT first_draft FROM PHOTO_DESCRIPTIONS",
    "SELECT v.photo_id FROM photos_visible v JOIN photo_descriptions d ON d.photo_id = v.photo_id",
    "SELECT (SELECT summary FROM photo_descriptions WHERE photo_id = 2)",
    "WITH x AS (SELECT * FROM photo_descriptions) SELECT * FROM x",
])
def test_the_descriptions_table_is_unreachable_outside_the_view(db, sql):
    out = db_client.query(sql)
    assert out["rows"] == [] and "not available" in out["error"]


def test_the_view_shows_descriptions_of_visible_ok_photos_only(db):
    out = db_client.query("SELECT photo_id, description FROM photos_visible ORDER BY photo_id")
    assert out["rows"] == [[1, "A lake with a water park."], [3, None]]   # 2 hidden: no row; 3 flagged: no text


def test_visible_ids_uses_the_view(db):
    assert sp.visible_ids([1, 2, 3, 99]) == {1, 3}
    assert sp.visible_ids([]) == set()


# ---- indexing ------------------------------------------------------------------------------------------------

def test_embedding_text_has_the_day_place_and_fields():
    t = embedding_text(_p(occasion="party", group="small group"))
    head, body = t.split("\n\n", 1)
    assert head == "Friday 2026-08-14 · Sausalito, United States"
    assert body.startswith("A view of the Golden Gate Bridge")
    assert "Place: hillside viewpoint" in body and "Occasion: party" in body and "Keywords: golden gate bridge" in body


def test_metadata_is_chroma_safe():
    m = build_metadata(_p(), "h")
    assert m["photo_id"] == 57770 and m["date_ord"] == date(2026, 8, 14).toordinal()
    assert m["keywords"] == "golden gate bridge, bay, viewpoint" and "occasion" not in m
    assert all(isinstance(v, (str, int, float, bool)) for v in m.values())


class FakeCollection:
    def __init__(self):
        self.docs, self.upserts, self.updates, self.deleted = {}, [], [], []
    def get(self, include=None):
        return {"ids": list(self.docs), "metadatas": list(self.docs.values())}
    def upsert(self, ids, documents, embeddings, metadatas):
        self.upserts.append(ids[0]); self.docs[ids[0]] = metadatas[0]
    def update(self, ids, metadatas):
        self.updates.append(ids[0]); self.docs[ids[0]] = metadatas[0]
    def delete(self, ids):
        self.deleted += ids
        for i in ids: self.docs.pop(i)


def _upsert(photos, col, reconcile=False):
    provider = MagicMock(); calls = []
    async def embed(t): calls.append(t); return [0.0]
    provider.embed = embed
    with patch("retrieval.chroma_client.get_collection", return_value=col), \
         patch("llm.provider.get_provider", return_value=provider):
        return asyncio.run(upsert_photos(photos, reconcile)), calls


def test_upsert_is_idempotent_and_reconcile_removes_photos_no_longer_visible():
    col = FakeCollection()
    r, calls = _upsert([_p(photo_id=1), _p(photo_id=2)], col)
    assert r == {"embedded": 2, "refreshed": 0, "deleted": 0} and len(calls) == 2
    assert set(col.docs) == {doc_id(1), doc_id(2)} == {"photo:1", "photo:2"}

    # photo 2 was hidden: the nightly (or immediate) reconcile no longer includes it
    r, calls = _upsert([_p(photo_id=1)], col, reconcile=True)
    assert r == {"embedded": 0, "refreshed": 1, "deleted": 1} and calls == []
    assert col.deleted == ["photo:2"]


def test_a_changed_description_is_re_embedded_and_an_empty_reconcile_is_refused():
    col = FakeCollection()
    _upsert([_p(photo_id=1)], col)
    r, calls = _upsert([_p(photo_id=1, summary="A different description.")], col)
    assert r["embedded"] == 1 and len(calls) == 1
    with pytest.raises(ValueError):
        _upsert([], col, reconcile=True)


def test_ingest_photos_route_needs_the_key_and_passes_the_set():
    from api import ingest
    app = FastAPI(); app.include_router(ingest.router, prefix="/ingest")
    seen = {}
    async def fake(photos, reconcile):
        seen["photos"], seen["reconcile"] = photos, reconcile
        return {"embedded": len(photos), "refreshed": 0, "deleted": 0}
    with patch.object(ingest.settings, "trevor_api_key", "k"), patch.object(ingest, "upsert_photos", fake):
        c = TestClient(app)
        assert c.post("/ingest/photos", json={"photos": []}).status_code == 401
        r = c.post("/ingest/photos", json={"photos": [_p()], "reconcile": True}, headers={"x-api-key": "k"})
    assert r.status_code == 200 and r.json()["embedded"] == 1
    assert seen["reconcile"] is True and seen["photos"][0]["photo_id"] == 57770


# ---- search_photos ---------------------------------------------------------------------------------------------

def _hit(pid, **kw):
    meta = {"photo_id": pid, "date": "2026-08-14", "town": "Sausalito", "country": "United States",
            "place_type": "hillside viewpoint", "group": "solo", "keywords": "golden gate bridge, bay"}
    meta.update(kw)
    return {"id": doc_id(pid), "text": f"Description {pid}", "metadata": meta, "distance": 0.1}


def _search(hits, visible, **kw):
    coll = MagicMock(); coll.count.return_value = 40
    provider = MagicMock(); provider.embed = AsyncMock(return_value=[0.1])
    search = MagicMock(return_value=hits)
    with patch("retrieval.chroma_client.get_collection", return_value=coll), \
         patch("retrieval.chroma_client.search", search), patch("llm.provider.get_provider", return_value=provider), \
         patch.object(sp, "visible_ids", return_value=visible):
        return asyncio.run(sp.run("bridge", **kw)), search


def test_search_drops_photos_hidden_since_the_last_push():
    out, _ = _search([_hit(1), _hit(2), _hit(3)], visible={1, 3})
    assert [r["photo_id"] for r in out] == [1, 3]


def test_search_fails_closed_when_visibility_cannot_be_checked():
    out, _ = _search([_hit(1)], visible=None)
    assert len(out) == 1 and "unavailable" in out[0]["text"] and "photo_id" not in out[0]


def test_search_returns_text_only_and_applies_filters_and_cap():
    out, search = _search([_hit(1)], visible={1}, n_results=500, date_from="2026-08-01", date_to="2026-08-31")
    assert set(out[0]) <= {"photo_id", "date", "taken_at", "town", "country", "description", "place_type", "group",
                           "occasion", "keywords"}
    assert search.call_args.kwargs["n_results"] == sp.MAX_RESULTS
    assert search.call_args.kwargs["where"]["$and"][0] == {"date_ord": {"$gte": date(2026, 8, 1).toordinal()}}


def test_search_reports_bad_dates_and_an_empty_index():
    out, search = _search([_hit(1)], visible={1}, date_from="soon")
    assert "YYYY-MM-DD" in out[0]["text"] and not search.called
    coll = MagicMock(); coll.count.return_value = 0
    with patch("retrieval.chroma_client.get_collection", return_value=coll):
        assert "No photo descriptions" in asyncio.run(sp.run("x"))[0]["text"]


def test_search_photos_is_offered_in_chat_and_the_interview():
    from api import chat, journal
    assert sp.TOOL_DEFINITION in chat.TOOLS and sp.TOOL_DEFINITION in journal.INTERVIEW_TOOLS
    summary = journal.summarise_call("search_photos", {"query": "lake", "date_from": "2026-08-14"},
                                     [{"photo_id": 1}, {"photo_id": 2}])
    assert summary["result"] == "2 photos" and "date_from=2026-08-14" in summary["what"]
