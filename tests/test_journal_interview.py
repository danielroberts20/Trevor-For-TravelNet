"""The journal interviewer: investigates with tools first, reports what it checked, never saves anything."""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import journal as J
from llm.openai import OpenAIProvider

KEY = "k"
BRIEF = "Timeline:\n15:14 - 17:52  Aquastar (2h 38m) | ROUTINE place\n\nKnown place ids (for notes): 139 = Aquastar"


def tool_turn(*calls):
    return {"finish_reason": "tool_calls", "assistant_message": {"role": "assistant", "content": None, "tool_calls": []},
            "tool_calls": [{"id": f"c{i}", "name": n, "arguments": a} for i, (n, a) in enumerate(calls)]}


def stop(text):
    return {"finish_reason": "stop", "content": text}


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(J.router, prefix="/journal")
    settings = MagicMock(); settings.trevor_api_key = KEY; settings.journal_model = "big-model"
    settings.journal_reasoning_effort = ""
    with patch.object(J, "settings", settings):
        yield TestClient(app)


def req(history=None):
    return {"date": "Thu 29 Oct 2026", "brief": BRIEF, "history": history or []}


def test_requires_api_key(client):
    assert client.post("/journal/interview", json=req(), headers={"x-api-key": "no"}).status_code == 401


def test_prompt_demands_investigation_and_forbids_asking_what_data_answers():
    p = J.INTERVIEW_PROMPT
    assert "NEVER ask about anything the brief or your tools can answer" in p
    assert "must make at least one tool call before asking" in p
    assert "<PLAN>" in p and '<NOTE place_id="139">' in p and "ONE short question" in p


def test_messages_carry_brief_in_system_and_raw_history():
    msgs = J.build_interview_messages(J.InterviewRequest(**req([
        {"role": "assistant", "content": "<PLAN>1. x</PLAN> What was the A$55.40 for?"},
        {"role": "user", "content": "posting a parcel"}])))
    assert msgs[0]["role"] == "system" and msgs[0]["content"].endswith(BRIEF)
    assert msgs[1] == {"role": "user", "content": "Interview me about Thu 29 Oct 2026. Start now."}
    assert [m["role"] for m in msgs[2:]] == ["assistant", "user"] and "<PLAN>" in msgs[2]["content"]


def test_tool_loop_investigates_then_asks_and_reports_what_it_checked(client):
    provider = MagicMock()
    provider.chat = AsyncMock(side_effect=[
        tool_turn(("query_db", {"sql": "SELECT  count(*)\nFROM place_visits"}),
                  ("search_journal", {"query": "Aquastar", "date_to": "2026-10-28"})),
        stop("<PLAN>1. parcel</PLAN> What was the A$55.40 at the post office for?")])
    dispatched = []

    def fake_dispatch(name, args):
        dispatched.append(name)
        if name == "query_db":
            return {"columns": ["c"], "rows": [[54]], "row_count": 1, "truncated": False}
        async def later(): return [{"id": "apple:x", "text": "t"}, {"id": "apple:y", "text": "t"}]
        return later()                                                    # async tool: must be awaited

    with patch.object(J, "get_provider", return_value=provider), patch.object(J, "_dispatch", fake_dispatch):
        r = client.post("/journal/interview", json=req(), headers={"x-api-key": KEY})
    assert r.status_code == 200 and dispatched == ["query_db", "search_journal"]
    body = r.json()
    assert body["response"].endswith("post office for?")
    assert body["checked"] == [
        {"tool": "query_db", "what": "SELECT count(*) FROM place_visits", "result": "1 row"},
        {"tool": "search_journal", "what": "Aquastar date_to=2026-10-28", "result": "2 earlier entries"}]
    kw = provider.chat.call_args_list[0].kwargs
    assert kw["model"] == "big-model" and kw["temperature"] == 0.4
    assert [t["function"]["name"] for t in kw["tools"]] == ["query_db", "search_journal", "search_photos"]   # no chart/docs tools


def test_schema_subset_keeps_only_relevant_tables_and_reaches_the_prompt():
    dump = "-- place_visits\nCREATE TABLE place_visits (id)\n\n-- health_quantity\nCREATE TABLE health_quantity (x)\n\n-- transactions\nCREATE TABLE transactions (y)"
    sub = J.schema_subset(dump)
    assert "place_visits" in sub and "transactions" in sub and "health_quantity" not in sub
    system = J.build_interview_messages(J.InterviewRequest(**req()), sub)[0]["content"]
    assert "every timestamp in the database is UTC" in system and "CREATE TABLE place_visits" in system
    assert "DATABASE" not in J.build_interview_messages(J.InterviewRequest(**req()))[0]["content"]


def test_unknown_tool_is_reported_not_fatal():
    out = J._dispatch("create_figure", {})
    assert "not available" in out["error"]


def test_loop_is_capped_and_forces_a_question():
    provider = MagicMock()
    provider.chat = AsyncMock(return_value=tool_turn(("query_db", {"sql": "SELECT 1"})))
    messages = J.build_interview_messages(J.InterviewRequest(**req()))
    text, checked = asyncio.run(J.run_interview_turn(provider, messages, lambda n, a: {"row_count": 1}))
    assert text == "" and len(checked) == J.MAX_TOOL_ITERATIONS and provider.chat.call_count == J.MAX_TOOL_ITERATIONS
    assert any("Ask your next question now" in str(m.get("content")) for m in messages)


def test_empty_model_reply_is_a_502(client):
    provider = MagicMock(); provider.chat = AsyncMock(return_value=stop("  "))
    with patch.object(J, "get_provider", return_value=provider):
        assert client.post("/journal/interview", json=req(), headers={"x-api-key": KEY}).status_code == 502


def test_query_errors_are_summarised():
    s = J.summarise_call("query_db", {"sql": "SELECT"}, {"error": "no such table", "row_count": 0})
    assert s["result"] == "error: no such table"


def test_draft_uses_the_journal_model(client):
    provider = MagicMock(); provider.chat = AsyncMock(return_value={"content": "A draft"})
    with patch.object(J, "get_provider", return_value=provider):
        client.post("/journal/draft", json={"date": "d", "facts": "f"}, headers={"x-api-key": KEY})
    assert provider.chat.call_args.kwargs["model"] == "big-model"


def test_openai_provider_honours_a_model_override():
    msg = MagicMock(); msg.content = "x"; msg.tool_calls = None; msg.model_dump.return_value = {}
    choice = MagicMock(); choice.message = msg; choice.finish_reason = "stop"
    resp = MagicMock(); resp.choices = [choice]
    client = MagicMock(); client.chat.completions.create = AsyncMock(return_value=resp)
    p = OpenAIProvider()
    with patch.object(OpenAIProvider, "_client", return_value=client):
        asyncio.run(p.chat([{"role": "user", "content": "hi"}], model="gpt-5.4-mini"))
        assert client.chat.completions.create.call_args.kwargs["model"] == "gpt-5.4-mini"
        asyncio.run(p.chat([{"role": "user", "content": "hi"}]))
        assert client.chat.completions.create.call_args.kwargs["model"] != "gpt-5.4-mini"


def test_openai_provider_retries_without_temperature_when_the_model_rejects_it():
    class Rejected(Exception):
        pass

    msg = MagicMock(); msg.content = "ok"; msg.tool_calls = None; msg.model_dump.return_value = {}
    choice = MagicMock(); choice.message = msg; choice.finish_reason = "stop"
    resp = MagicMock(); resp.choices = [choice]
    create = AsyncMock(side_effect=[Rejected("Unsupported value: 'temperature' does not support 0.4"), resp])
    client = MagicMock(); client.chat.completions.create = create
    with patch.object(OpenAIProvider, "_client", return_value=client), patch("llm.openai.openai_lib.BadRequestError", Rejected):
        out = asyncio.run(OpenAIProvider().chat([{"role": "user", "content": "hi"}], temperature=0.4))
    assert out["content"] == "ok" and create.call_count == 2
    assert "temperature" in create.call_args_list[0].kwargs and "temperature" not in create.call_args_list[1].kwargs

    create2 = AsyncMock(side_effect=Rejected("some other problem"))
    client.chat.completions.create = create2
    with patch.object(OpenAIProvider, "_client", return_value=client), patch("llm.openai.openai_lib.BadRequestError", Rejected):
        with pytest.raises(Rejected):
            asyncio.run(OpenAIProvider().chat([{"role": "user", "content": "hi"}], temperature=0.4))


def test_prompt_does_not_let_the_interview_end_early_or_ask_about_routine_places():
    p = J.INTERVIEW_PROMPT
    assert "Do not finish early" in p and "at least 3 questions" in p
    assert "ROUTINE or HOME BASE in the brief is not a topic" in p


def test_reasoning_effort_is_sent_only_when_configured():
    msg = MagicMock(); msg.content = "x"; msg.tool_calls = None; msg.model_dump.return_value = {}
    choice = MagicMock(); choice.message = msg; choice.finish_reason = "stop"
    resp = MagicMock(); resp.choices = [choice]
    client = MagicMock(); client.chat.completions.create = AsyncMock(return_value=resp)
    with patch.object(OpenAIProvider, "_client", return_value=client):
        asyncio.run(OpenAIProvider().chat([{"role": "user", "content": "hi"}]))
        assert "reasoning_effort" not in client.chat.completions.create.call_args.kwargs
        asyncio.run(OpenAIProvider().chat([{"role": "user", "content": "hi"}], reasoning_effort="none"))
        assert client.chat.completions.create.call_args.kwargs["reasoning_effort"] == "none"


def test_a_silent_model_after_tool_calls_is_asked_once_more_without_tools():
    provider = MagicMock()
    provider.chat = AsyncMock(side_effect=[tool_turn(("query_db", {"sql": "SELECT 1"})), stop(""), stop("What was the parcel?")])
    messages = J.build_interview_messages(J.InterviewRequest(**req()))
    text, checked = asyncio.run(J.run_interview_turn(provider, messages, lambda n, a: {"row_count": 1}))
    assert text == "What was the parcel?" and len(checked) == 1 and provider.chat.call_count == 3
    assert "tools" not in provider.chat.call_args_list[2].kwargs


def test_finish_phrase_is_the_one_the_dashboard_auto_drafts_on():
    assert "reply with exactly: That's enough to draft from. and nothing" in J.INTERVIEW_PROMPT
    assert "Press" not in J.INTERVIEW_PROMPT.split("reply with exactly:")[1][:120]
