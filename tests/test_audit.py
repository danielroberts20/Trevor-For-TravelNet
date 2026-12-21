"""app/audit.py: what Trevor sends to the LLM provider is recorded as counts only, never as content."""
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import audit
from retrieval import db_client


@pytest.fixture
def store(tmp_path):
    path = str(tmp_path / "audit.sqlite")
    with patch.object(audit.settings, "audit_db_path", path):
        yield path


def _rows(path):
    return sqlite3.connect(path).execute("SELECT endpoint, model, llm_calls, prompt_tokens, completion_tokens, "
                                         "tools_json, tables_json, rows_sent, journal_hits, photo_hits, embedded_chars "
                                         "FROM llm_turns").fetchall()


def test_a_turn_is_written_once_with_its_counts(store):
    token = audit.begin("/chat")
    audit.note_llm("gpt-x", SimpleNamespace(prompt_tokens=100, completion_tokens=20))
    audit.note_llm("gpt-x", SimpleNamespace(prompt_tokens=50, completion_tokens=5))
    audit.note_tool("query_db"); audit.note_tool("query_db"); audit.note_tool("search_journal")
    audit.note_query({"transactions", "places"}, 12)
    audit.note_hits("journal", 6); audit.note_hits("photos", 3); audit.note_embed(400)
    audit.finish(token)
    (row,) = _rows(store)
    assert row[:5] == ("/chat", "gpt-x", 2, 150, 25)
    assert '"query_db": 2' in row[5] and '"transactions": 1' in row[6]
    assert row[7:] == (12, 6, 3, 400)


def test_requests_that_used_nothing_write_nothing(store):
    import os
    audit.finish(audit.begin("/ingest/entries"))
    assert not os.path.exists(store)          # nothing was written, so the store was never even created


def test_notes_outside_a_turn_and_a_broken_store_never_raise(tmp_path):
    audit.note_llm("m", None); audit.note_tool("x"); audit.note_query([], 0); audit.note_hits("journal", 1)
    with patch.object(audit.settings, "audit_db_path", str(tmp_path / "no" / "such" / "dir" / "a.sqlite")):
        token = audit.begin("/chat"); audit.note_tool("query_db"); audit.finish(token)     # logged, not raised
        assert audit.summary(7)["error"] == "audit store unavailable"


def test_query_records_table_names_and_row_counts_but_never_sql_or_values(store, tmp_path):
    path = tmp_path / "t.db"
    c = sqlite3.connect(path)
    c.executescript("CREATE TABLE transactions (id INTEGER, amount REAL); INSERT INTO transactions VALUES (1, -5.5), (2, -7);")
    c.commit(); c.close()
    token = audit.begin("/chat")
    with patch.object(db_client.settings, "db_path", str(path)):
        out = db_client.query("SELECT id, amount FROM transactions WHERE amount < -6 OR id = 1")
    audit.finish(token)
    assert out["row_count"] == 2
    (row,) = _rows(store)
    assert '"transactions": 1' in row[6] and row[7] == 2
    dump = str(row) + str(sqlite3.connect(store).execute("SELECT * FROM llm_turns").fetchall())
    assert "amount" not in dump and "-5.5" not in dump and "SELECT" not in dump


def test_summary_totals_and_retention(store):
    for _ in range(2):
        t = audit.begin("/chat"); audit.note_llm("m", SimpleNamespace(prompt_tokens=10, completion_tokens=1))
        audit.note_query({"places"}, 5); audit.finish(t)
    t = audit.begin("/journal/interview"); audit.note_hits("journal", 4); audit.note_tool("search_journal"); audit.finish(t)
    s = audit.summary(7)
    assert s["turns"] == 3 and s["llm_calls"] == 2 and s["prompt_tokens"] == 20 and s["rows_sent"] == 10
    assert s["journal_hits"] == 4 and s["tables"] == {"places": 2} and s["by_endpoint"] == {"/chat": 2, "/journal/interview": 1}
    c = sqlite3.connect(store)
    c.execute("UPDATE llm_turns SET ts = '2020-01-01T00:00:00Z'"); c.commit(); c.close()
    audit.prune()
    assert audit.summary(90)["turns"] == 0


def test_summary_endpoint_needs_the_key_and_returns_counts(store):
    from main import app
    with patch("main.start_background_tasks"), patch("main.get_schema", return_value=""), TestClient(app) as client:
        assert client.get("/audit/summary").status_code == 401
        r = client.get("/audit/summary?days=7", headers={"x-api-key": audit.settings.trevor_api_key})
    assert r.status_code == 200 and r.json()["turns"] == 0


def test_the_openai_provider_reports_tokens_and_embedding_size(store):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    from llm.openai import OpenAIProvider
    msg = MagicMock(); msg.tool_calls = None; msg.content = "hi"; msg.model_dump.return_value = {}
    resp = MagicMock(); resp.choices = [MagicMock(message=msg, finish_reason="stop")]
    resp.usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3)
    emb = MagicMock(); emb.data = [MagicMock(embedding=[0.1])]
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=resp)
    client.embeddings.create = AsyncMock(return_value=emb)
    async def go():
        p = OpenAIProvider()
        with patch.object(OpenAIProvider, "_client", return_value=client):
            await p.chat([{"role": "user", "content": "SECRET PROMPT"}], model="m1")
            await p.embed("twelve chars")
    token = audit.begin("/chat"); asyncio.run(go()); audit.finish(token)
    (row,) = _rows(store)
    assert row[1:5] == ("m1", 1, 7, 3) and row[10] == 12
    assert "SECRET PROMPT" not in str(sqlite3.connect(store).execute("SELECT * FROM llm_turns").fetchall())
