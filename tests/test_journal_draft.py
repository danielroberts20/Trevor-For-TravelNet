"""POST /journal/draft and the drafted-source reliability note."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import journal as journal_api
from llm.ollama import ComputeWarmingUp
from tools.search_journal import describe_reliability

KEY = "k"


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(journal_api.router, prefix="/journal")
    settings = MagicMock(); settings.trevor_api_key = KEY; settings.journal_model = ""
    with patch.object(journal_api, "settings", settings):
        yield TestClient(app)


def post(client, body=None, key=KEY):
    body = body or {"date": "2026-11-20", "facts": "City: Melbourne\nSteps: 15796"}
    return client.post("/journal/draft", json=body, headers={"x-api-key": key})


def test_requires_api_key(client):
    assert post(client, key="wrong").status_code == 401


def test_returns_the_model_draft_and_uses_low_temperature(client):
    provider = MagicMock(); provider.chat = AsyncMock(return_value={"content": "  I walked around Melbourne. [?]  "})
    with patch.object(journal_api, "get_provider", return_value=provider):
        r = post(client)
    assert r.status_code == 200 and r.json() == {"draft": "I walked around Melbourne. [?]", "gaps": [], "rules_used": 0}
    assert provider.chat.call_args.kwargs["temperature"] == 0.3
    assert "tools" not in provider.chat.call_args.kwargs            # no tool use: it drafts from the facts only


def test_prompt_contains_facts_conversation_and_existing_text_and_guardrails():
    req = journal_api.DraftRequest(
        date="2026-11-20", facts="Steps: 15796",
        conversation=[journal_api.Turn(role="assistant", content="What did you do?"),
                      journal_api.Turn(role="user", content="Saw a friend")],
        existing_text="Nice day.")
    system, user = journal_api.build_messages(req)
    assert "Never invent" in system["content"] and "[?]" in system["content"]
    assert "Never write about what you lack" in system["content"]
    assert "Steps: 15796" in user["content"] and "Dan: Saw a friend" in user["content"]
    assert "Trevor: What did you do?" in user["content"] and "Nice day." in user["content"]


def test_empty_draft_and_warming_up_are_reported(client):
    provider = MagicMock(); provider.chat = AsyncMock(return_value={"content": "  "})
    with patch.object(journal_api, "get_provider", return_value=provider):
        assert post(client).status_code == 502
    provider.chat = AsyncMock(side_effect=ComputeWarmingUp("starting"))
    with patch.object(journal_api, "get_provider", return_value=provider):
        r = post(client)
    assert r.status_code == 503 and r.json()["detail"]["error"] == "compute_warming_up"


def test_oversized_facts_rejected(client):
    assert post(client, {"date": "d", "facts": "x" * 13000}).status_code == 422


def test_drafted_source_is_flagged_in_reliability():
    assert "AI draft" in describe_reliability("retro", 30, "drafted")
    assert "AI draft" not in describe_reliability("retro", 30, "retro")


def test_gaps_line_is_split_off_the_draft_and_parsed():
    text, gaps = journal_api.split_gaps("went to the post shop, sent kate's package.\nSTILL TO FILL IN: who you were with; the evening")
    assert text == "went to the post shop, sent kate's package." and gaps == ["who you were with", "the evening"]
    assert journal_api.split_gaps("just a draft") == ("just a draft", [])
    assert journal_api.split_gaps("a\nstill to fill in: x; y; z; w; v")[1] == ["x", "y", "z", "w"]        # capped, case-insensitive


def test_endpoint_returns_gaps_and_counts_learned_rules(client):
    provider = MagicMock(); provider.chat = AsyncMock(return_value={"content": "went to the shop.\nSTILL TO FILL IN: the evening"})
    with patch.object(journal_api, "get_provider", return_value=provider):
        r = post(client, {"date": "d", "facts": "f", "style_rules": ["Avoid numbers"]})
    assert r.json() == {"draft": "went to the shop.", "gaps": ["the evening"], "rules_used": 1}


def test_prompt_encodes_the_voice_numbers_policy_and_gap_handling():
    p = journal_api.draft_system_prompt("voice")
    assert "all lowercase" in p and "run-on sentences" in p and "rarely saying \"i\"" in p
    assert "never convert to GBP" in p and "leave out steps, distance, sleep hours, weather and clock times" in p
    assert "STILL TO FILL IN:" in p and "no" in p and "[?] placeholders" in p
    assert "reuse his own words" in p and "reported speech" in p and "I was based at" in p
    assert "order the day happened" in p and "how it felt last" in p
    assert "background only" in p and "slept in" in p and "notes on places" in p
    assert "Never end on a feeling" in p


def test_styles_differ_and_unknown_style_falls_back_to_voice():
    assert "shorthand notes" in journal_api.draft_system_prompt("notes")
    assert "short clean prose" in journal_api.draft_system_prompt("prose")
    assert journal_api.draft_system_prompt("nonsense") == journal_api.draft_system_prompt("voice")


def test_learned_rules_are_appended_and_capped():
    p = journal_api.draft_system_prompt("voice", [f"rule {i}" for i in range(20)])
    assert "learned corrections" in p and "- rule 0" in p and "- rule 11" in p and "rule 12" not in p
    assert "learned corrections" not in journal_api.draft_system_prompt("voice", [])


def test_too_many_style_rules_are_rejected_by_validation(client):
    assert post(client, {"date": "d", "facts": "f", "style_rules": ["x"] * 13}).status_code == 422


# ---- capitals Dan typed on purpose survive a lowercase-style draft; steps are not movement -----------------------

def test_deliberate_capitals_are_found_but_ordinary_sentence_openings_are_not():
    own = ["Met T at the OH bunk. Then we went to the LITs meeting", "Went to the shop. Bought lunch with Aquastar staff"]
    assert journal_api.deliberate_capitals(own) == {"t": "T", "oh": "OH", "lits": "LITs", "aquastar": "Aquastar"}
    assert journal_api.deliberate_capitals(["Went home. I slept. We ate"]) == {}


def test_a_word_he_also_wrote_in_lowercase_is_not_deliberate():
    assert journal_api.deliberate_capitals(["oh well. then OH bunk"]) == {}


def test_restore_capitals_puts_his_spelling_back_without_touching_anything_else():
    draft = "met t at the oh bunk, went to the lits meeting, didn't see anyone else. t left early"
    out = journal_api.restore_capitals(draft, ["Met T at the OH bunk and then the LITs meeting"])
    assert out == "met T at the OH bunk, went to the LITs meeting, didn't see anyone else. T left early"
    assert journal_api.restore_capitals(draft, ["no capitals here at all"]) == draft


def test_restore_ignores_letters_inside_contractions_and_words_already_capitalised():
    out = journal_api.restore_capitals("didn't get t's text. Tea with t", ["with T, then"])
    assert out == "didn't get T's text. Tea with T"


def test_endpoint_restores_capitals_from_his_answers_and_existing_text(client):
    provider = MagicMock(); provider.chat = AsyncMock(return_value={"content": "slept in the oh bunk, then t drove to the lits"})
    body = {"date": "d", "facts": "f",
            "conversation": [{"role": "assistant", "content": "Where did you sleep? Was the Bus Station open?"},
                             {"role": "user", "content": "In the OH bunk, T drove"}],
            "existing_text": "dropped by the LITs"}
    with patch.object(journal_api, "get_provider", return_value=provider):
        r = post(client, body)
    assert r.json()["draft"] == "slept in the OH bunk, then T drove to the LITs"     # Trevor's own capitals are not his


def test_styles_ask_for_the_capitals_he_typed_on_purpose():
    for style in ("voice", "notes"):
        p = journal_api.draft_system_prompt(style)
        assert "capital wherever Dan typed one on purpose" in p
    assert "all lowercase" in journal_api.draft_system_prompt("voice")


def test_prompts_say_steps_are_walking_only():
    assert "count walking only" in journal_api.draft_system_prompt("voice")
    assert 'barely moving' in journal_api.INTERVIEW_PROMPT and "the journey itself" in journal_api.INTERVIEW_PROMPT
