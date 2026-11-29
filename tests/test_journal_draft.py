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
    assert r.status_code == 200 and r.json() == {"draft": "I walked around Melbourne. [?]"}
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
