"""Anthropic provider: translation, the personal-data refusal, and the background runner."""
import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from insights import gate, runner, store
from llm import anthropic as an
from llm.anthropic import AnthropicProvider, PersonalDataRefused, to_anthropic_messages, to_anthropic_tools


def run(c):
    return asyncio.run(c)


def test_tools_are_translated_to_input_schema():
    t = to_anthropic_tools([{"type": "function", "function": {"name": "q", "description": "d", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}])
    assert t == [{"name": "q", "description": "d", "input_schema": {"type": "object", "properties": {"a": {"type": "string"}}}}]
    assert to_anthropic_tools(None) is None


def test_messages_split_system_and_merge_tool_results():
    system, msgs = to_anthropic_messages([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "q", "arguments": '{"x": 1}'}},
            {"id": "b", "type": "function", "function": {"name": "r", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "one"},
        {"role": "tool", "tool_call_id": "b", "content": "two"},
    ])
    assert system == "be brief"
    assert msgs[1]["content"][0] == {"type": "tool_use", "id": "a", "name": "q", "input": {"x": 1}}
    assert len(msgs) == 3 and [b["tool_use_id"] for b in msgs[2]["content"]] == ["a", "b"]


def fake_response(text="hello", tool=None, stop="end_turn"):
    content = [NS(type="text", text=text)] if text else []
    if tool:
        content.append(NS(type="tool_use", id="t1", name=tool[0], input=tool[1]))
    return NS(content=content, stop_reason=stop, model="claude-x", usage=NS(input_tokens=11, output_tokens=7))


def test_personal_data_is_refused_by_default_and_never_reaches_the_api():
    p = AnthropicProvider()
    with patch.object(p, "_client") as client:
        with pytest.raises(PersonalDataRefused):
            run(p.chat([{"role": "user", "content": "my spending"}]))
        with pytest.raises(PersonalDataRefused):
            run(p.chat([{"role": "user", "content": "x"}], data_class="personal"))
        client.assert_not_called()


def test_non_personal_call_returns_the_openai_shape():
    p = AnthropicProvider()
    create = AsyncMock(return_value=fake_response("done", tool=("q", {"a": 1}), stop="tool_use"))
    with patch.object(p, "_client", return_value=NS(messages=NS(create=create))):
        out = run(p.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                         tools=[{"type": "function", "function": {"name": "q", "parameters": {}}}],
                         temperature=1.7, data_class="non_personal"))
    kw = create.call_args.kwargs
    assert kw["system"] == "s" and kw["temperature"] == 1.0 and kw["max_tokens"] > 0 and kw["tools"][0]["name"] == "q"
    assert out["content"] == "done" and out["finish_reason"] == "tool_calls"
    assert out["tool_calls"] == [{"id": "t1", "name": "q", "arguments": {"a": 1}}]
    assert json.loads(out["assistant_message"]["tool_calls"][0]["function"]["arguments"]) == {"a": 1}
    assert out["usage"] == {"input_tokens": 11, "output_tokens": 7} and out["model"] == "claude-x"


def test_embeddings_are_not_offered():
    with pytest.raises(NotImplementedError):
        run(AnthropicProvider().embed("x"))


def test_provider_choice_keeps_personal_data_with_the_default():
    from llm import provider as pv
    with patch.object(pv.settings, "anthropic_api_key", "sk-ant-real"), patch.object(pv, "get_provider", return_value="DEFAULT"):
        assert pv.get_provider_for("personal") == "DEFAULT"
        assert isinstance(pv.get_provider_for("non_personal"), AnthropicProvider)
    with patch.object(pv.settings, "anthropic_api_key", "changeme"), patch.object(pv, "get_provider", return_value="DEFAULT"):
        assert pv.get_provider_for("non_personal") == "DEFAULT"


# ---- the runner ----

class FakeProvider:
    def __init__(self):
        self.calls = 0

    async def chat(self, messages, **kw):
        self.calls += 1
        return {"content": f"insight {self.calls}", "model": "m", "usage": {"input_tokens": 1_000_000, "output_tokens": 0}}


def allow(feature):
    async def f(feature_):
        return gate.Decision(True, "ok")
    return f


def deny(reason):
    async def f(feature_):
        return gate.Decision(False, reason)
    return f


MSGS = [{"role": "user", "content": "summarise"}]


def test_runner_generates_records_cost_and_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PRICES_JSON", '{"m": [1.0, 1.0]}')
    db = str(tmp_path / "t.db")
    out = run(runner.generate("brief", "d1", MSGS, provider=FakeProvider(), gate_check=allow("brief"), path=db))
    assert out["status"] == "ok" and out["insight"]["content"] == "insight 1" and out["insight"]["cost_usd"] == 1.0
    from insights import ledger
    assert ledger.month_spend(path=db) == 1.0


def test_runner_serves_the_same_input_from_the_store_for_free(tmp_path):
    db, prov = str(tmp_path / "t.db"), FakeProvider()
    run(runner.generate("brief", "d1", MSGS, provider=prov, gate_check=allow("brief"), path=db))
    again = run(runner.generate("brief", "d1", MSGS, provider=prov, gate_check=deny("disabled"), path=db))
    assert again["status"] == "cached" and prov.calls == 1


def test_runner_paused_serves_the_last_insight_and_makes_no_call(tmp_path):
    db, prov = str(tmp_path / "t.db"), FakeProvider()
    run(runner.generate("brief", "d1", MSGS, provider=prov, gate_check=allow("brief"), path=db))
    other = [{"role": "user", "content": "a different question"}]
    out = run(runner.generate("brief", "d1", other, provider=prov, gate_check=deny("capped"), path=db))
    assert out["status"] == "paused" and out["reason"] == "capped" and out["insight"]["content"] == "insight 1"
    assert prov.calls == 1


def test_runner_paused_with_nothing_stored_yet(tmp_path):
    out = run(runner.generate("brief", "new", MSGS, provider=FakeProvider(), gate_check=deny("disabled"), path=str(tmp_path / "t.db")))
    assert out["status"] == "paused" and out["insight"] is None
