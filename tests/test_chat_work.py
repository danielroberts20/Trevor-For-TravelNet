"""What /chat returns besides the text: the steps, the sources and the charts (for the Dashboard's Trevor page).

Also pins the privacy points: a chart's points go to the client, not back to the model; logs hold no reply text.
"""
import asyncio
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from api import chat as C
from api.steps import SOURCE_TEXT_MAX, add_sources, sources_from, summarise_call
from tests.conftest import TEST_API_KEY
from tools import create_figure as F


class _KeepOpen:
    """db_client.query() closes its connection after each query; the tests reuse one in-memory database."""
    def __init__(self, conn):
        self._c = conn
    def close(self):
        pass
    def __getattr__(self, name):
        return getattr(self._c, name)


def _db(mem_db):
    return patch("retrieval.db_client._get_conn", return_value=_KeepOpen(mem_db))


# ---- create_figure -------------------------------------------------------------------------------------------------

def test_figure_spec_from_a_grouped_query(mem_db):
    with _db(mem_db):
        out = F.run("bar", "SELECT category, SUM(amount) AS total FROM expenses GROUP BY category ORDER BY category",
                    "category", "total", "Spend by category")
    assert out["figure"] == {"type": "bar", "title": "Spend by category", "x": "category", "y": "total", "series": None,
                             "points": [{"x": "accommodation", "y": 120.0}, {"x": "food", "y": 45.0},
                                        {"x": "transport", "y": 30.0}], "truncated": False}
    assert out["summary"].startswith("Chart ready: 3 points")


def test_figure_series_and_skipped_rows(mem_db):
    with _db(mem_db):
        out = F.run("line", "SELECT trip_id, amount, category FROM expenses UNION ALL SELECT 9, 'n/a', 'food'",
                    "trip_id", "amount", "x", series_column="category")
    assert [p["series"] for p in out["figure"]["points"]] == ["food", "accommodation", "transport"]
    assert "1 row(s) without a numeric amount were left out" in out["summary"]


def test_figure_refuses_bad_input(mem_db):
    with _db(mem_db):
        assert "chart_type" in F.run("radar", "SELECT 1 AS a", "a", "a", "t")["error"]
        assert "Only SELECT" in F.run("bar", "DELETE FROM expenses", "a", "a", "t")["error"]
        assert "Column(s) not in the query result: nope" in F.run("bar", "SELECT category, amount FROM expenses",
                                                                  "category", "nope", "t")["error"]
        assert "No numeric values" in F.run("bar", "SELECT destination, start_date FROM trips",
                                            "destination", "start_date", "t")["error"]
        assert "error" in F.run("bar", "SELECT * FROM no_such_table", "a", "b", "t")


def test_figure_is_capped(mem_db):
    with _db(mem_db), patch.object(F, "MAX_POINTS", 2):
        out = F.run("bar", "SELECT category, amount FROM expenses", "category", "amount", "t")
    assert len(out["figure"]["points"]) == 2 and out["figure"]["truncated"] is True
    assert "cut to the first 2 rows" in out["summary"]


# ---- steps and sources ---------------------------------------------------------------------------------------------

def test_step_lines_for_every_tool():
    assert summarise_call("query_db", {"sql": "SELECT  1"}, {"row_count": 1}) == \
        {"tool": "query_db", "what": "SELECT 1", "result": "1 row"}
    fig = {"figure": {"points": [{}, {}]}}
    assert summarise_call("create_figure", {"chart_type": "bar", "title": "T", "sql": "SELECT x"}, fig)["result"] == "2 points"
    assert summarise_call("create_figure", {}, {"error": "bad"})["result"] == "error: bad"
    assert summarise_call("search_docs", {"query": "backups"}, [{"url": "https://d.example/a"}])["result"] == "1 doc section"
    assert summarise_call("search_journal", {"query": "lake", "date_from": "2026-08-01"}, [])["what"] == "lake date_from=2026-08-01"


def test_sources_are_deduplicated_and_only_journal_entries_carry_text():
    seen = []
    add_sources(seen, sources_from("search_journal", [{"id": "e1", "date": "2026-08-02", "town": "Exampletown",
                                                       "text": "  A long walk.\n\nThen rain.  "},
                                                      {"text": "No journal entries matched.", "metadata": {}}]))
    add_sources(seen, sources_from("search_photos", [{"photo_id": "7", "date": "2026-08-02", "summary": "x"}]))
    add_sources(seen, sources_from("search_docs", [{"title": "Backups", "url": "https://d.example/b", "text": "doc body"},
                                                   {"title": "Bad", "url": "javascript:alert(1)"}]))
    add_sources(seen, sources_from("search_photos", [{"photo_id": 7}]))
    assert seen == [{"kind": "journal", "id": "e1", "date": "2026-08-02", "place": "Exampletown",
                     "text": "A long walk.\n\nThen rain."},
                    {"kind": "photo", "photo_id": 7, "date": "2026-08-02"},
                    {"kind": "doc", "title": "Backups", "url": "https://d.example/b"}]
    assert sources_from("query_db", {"rows": []}) == []


def test_journal_source_text_is_capped_and_optional():
    long = "word " * 2000
    [capped] = sources_from("search_journal", [{"id": "e1", "date": "2026-08-02", "text": long}])
    assert len(capped["text"]) <= SOURCE_TEXT_MAX + 1 and capped["text"].endswith("…")
    [blank] = sources_from("search_journal", [{"id": "e2", "date": "2026-08-03", "text": "   "}])
    [missing] = sources_from("search_journal", [{"id": "e3", "date": "2026-08-04"}])
    assert "text" not in blank and "text" not in missing


# ---- the turn ------------------------------------------------------------------------------------------------------

def _tool_reply(name, args, cid="c1"):
    call = {"id": cid, "name": name, "arguments": args}
    return {"finish_reason": "tool_calls", "content": "", "tool_calls": [call],
            "assistant_message": {"role": "assistant", "content": "", "tool_calls": [call]}}


def _stop(text="Here it is."):
    return {"finish_reason": "stop", "content": text, "tool_calls": [], "assistant_message": {"role": "assistant", "content": text}}


def test_turn_collects_work_and_keeps_chart_points_from_the_model(mem_db, caplog):
    provider = MagicMock()
    provider.chat = AsyncMock(side_effect=[
        _tool_reply("create_figure", {"chart_type": "bar", "title": "Spend", "x_column": "category", "y_column": "total",
                                      "sql": "SELECT category, SUM(amount) AS total FROM expenses GROUP BY category"}),
        _stop("Accommodation was the biggest cost."),
    ])
    work, messages = {}, [{"role": "user", "content": "chart my spending"}]
    with _db(mem_db), caplog.at_level(logging.INFO, logger="api.chat"):
        text = asyncio.run(C._run_turn(messages, provider, 0.5, work=work))
    assert text == "Accommodation was the biggest cost."
    assert len(work["figures"]) == 1 and len(work["figures"][0]["points"]) == 3
    assert work["steps"][0]["tool"] == "create_figure" and work["steps"][0]["result"] == "3 points"
    sent = json.loads(messages[-1]["content"])
    assert "figure" not in sent and sent["summary"].startswith("Chart ready")
    assert "Accommodation" not in caplog.text and "SELECT" not in caplog.text


def test_turn_without_work_still_returns_text():
    provider = MagicMock(); provider.chat = AsyncMock(return_value=_stop("hi"))
    assert asyncio.run(C._run_turn([{"role": "user", "content": "x"}], provider, 0.5)) == "hi"


def test_chat_route_returns_steps_sources_and_figures(client, mem_db):
    provider = MagicMock()
    provider.chat = AsyncMock(side_effect=[
        _tool_reply("search_docs", {"query": "backups"}),
        _stop("Backups run nightly."),
    ])
    docs = [{"title": "Backups", "url": "https://d.example/b", "text": "x"}]
    with patch("api.chat.get_provider", return_value=provider), patch("api.chat.record_chat"), \
         patch("tools.search_docs.run", AsyncMock(return_value=docs)):
        r = client.post("/chat", json={"message": "When do backups run?"}, headers={"x-api-key": TEST_API_KEY})
    body = r.json()
    assert r.status_code == 200 and body["response"] == "Backups run nightly."
    assert body["steps"] == [{"tool": "search_docs", "what": "backups", "result": "1 doc section"}]
    assert body["sources"] == [{"kind": "doc", "title": "Backups", "url": "https://d.example/b"}]
    assert body["figures"] == [] and [m["role"] for m in body["history"]] == ["user", "assistant"]


def test_turn_usage_is_summed_over_model_calls():
    """The evaluation prices each question from these counts (counts only, no content)."""
    import asyncio
    from unittest.mock import patch

    from api import chat

    replies = [
        {"finish_reason": "tool_calls", "model": "m", "assistant_message": {"role": "assistant"},
         "tool_calls": [{"id": "1", "name": "query_db", "arguments": {"sql": "SELECT 1"}}],
         "usage": {"input_tokens": 100, "output_tokens": 10}},
        {"finish_reason": "stop", "model": "m", "content": "done",
         "usage": {"input_tokens": 200, "cached_input_tokens": 80, "output_tokens": 20}},
    ]

    class Provider:
        async def chat(self, messages, **kw):
            return replies.pop(0)

    work: dict = {}
    with patch.object(chat, "_dispatch_tool", lambda call: {"ok": True}):
        asyncio.run(chat._run_turn([{"role": "user", "content": "hi"}], Provider(), temperature=0.5, work=work))
    assert work["usage"] == {"model": "m", "llm_calls": 2, "input_tokens": 300, "cached_input_tokens": 80, "output_tokens": 30}
