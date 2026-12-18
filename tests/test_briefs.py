"""The daily brief: number verification, parsing, the retry, and the endpoints' auth."""
import asyncio
import json

import pytest

from insights import briefs, gate, runner, store

FACTS = {"date": "2026-12-17", "day": {"steps": 12345, "sleep_hours": 7.46, "city": "Melbourne"},
         "vs_14d_avg": {"steps": 9000.4}, "needs_you": {"open_review_items": 3}}


def run(c):
    return asyncio.run(c)


def test_numbers_in_the_facts_are_allowed_including_roundings():
    assert briefs.unsupported_numbers(["You walked 12,345 steps and slept 7.5 hours; 3 items need you."], FACTS) == []
    assert briefs.unsupported_numbers(["Average was 9,000 steps."], FACTS) == []
    assert briefs.unsupported_numbers(["Date 2026-12-17"], FACTS) == []


def test_invented_numbers_are_caught():
    assert briefs.unsupported_numbers(["You walked 15,000 steps."], FACTS) == ["15,000"]


def test_parse_brief_handles_fences_and_garbage():
    raw = 'Here:\n```json\n{"headline": "All good.", "items": [{"text": "x", "fact": "day.steps"}], "highlight": ""}\n```'
    assert briefs.parse_brief(raw)["headline"] == "All good."
    assert briefs.parse_brief("no json") is None
    assert briefs.parse_brief('{"headline": ""}') is None
    many = json.dumps({"headline": "h", "items": [{"text": str(i), "fact": ""} for i in range(9)]})
    assert len(briefs.parse_brief(many)["items"]) == 5


class Scripted:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    async def chat(self, messages, **kw):
        self.calls += 1
        return {"content": self.replies.pop(0), "model": "m", "usage": {"input_tokens": 10, "output_tokens": 10}}


def good(text="You walked 12,345 steps."):
    return json.dumps({"headline": text, "items": [], "highlight": ""})


def allow():
    async def f(feature):
        return gate.Decision(True, "ok")
    return f


@pytest.fixture
def patched(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    orig = runner.generate

    def make(prov):
        async def gen(*a, **kw):
            return await orig(*a, provider=prov, gate_check=allow(), path=db, **kw)
        monkeypatch.setattr(runner, "generate", gen)
    return make, db


def test_a_verified_brief_is_stored(patched):
    make, db = patched
    p = Scripted(good()); make(p)
    out = run(briefs.make_brief("2026-12-17", FACTS))
    assert out["status"] == "ok" and p.calls == 1
    assert store.latest_insight("brief", "2026-12-17", db) is not None


def test_one_retry_names_the_bad_number_then_succeeds(patched):
    make, db = patched
    p = Scripted(good("You walked 15,000 steps."), good()); make(p)
    out = run(briefs.make_brief("2026-12-17", FACTS))
    assert out["status"] == "ok" and p.calls == 2


def test_two_bad_attempts_store_nothing(patched):
    make, db = patched
    p = Scripted(good("15,000 steps"), good("16,000 steps")); make(p)
    out = run(briefs.make_brief("2026-12-17", FACTS))
    assert out["status"] == "unverified" and out["insight"] is None
    assert store.latest_insight("brief", "2026-12-17", db) is None


def test_endpoints_need_the_api_key():
    from fastapi.testclient import TestClient
    from fastapi import FastAPI
    from api.insights import router
    app = FastAPI(); app.include_router(router, prefix="/insights")
    c = TestClient(app)
    assert c.post("/insights/brief", json={"date": "d", "facts": {}}).status_code == 401
    assert c.get("/insights/brief/latest").status_code == 401


def test_latest_endpoint_returns_the_parsed_brief(tmp_path, monkeypatch):
    """Regression: the stored content is JSON-encoded once; the endpoint must decode it before parsing the brief."""
    from unittest.mock import patch
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.insights import router
    from config import settings
    db = str(tmp_path / "t.db")
    store.put_insight("brief", "2026-12-17", good("Fine day."), ["day"], path=db)
    monkeypatch.setattr(store, "connect", lambda path=None, _c=store.connect: _c(db))

    async def allowed(feature):
        return gate.Decision(True, "ok")

    app = FastAPI(); app.include_router(router, prefix="/insights")
    with patch("api.insights.gate.check", allowed):
        r = TestClient(app).get("/insights/brief/latest", headers={"X-API-Key": settings.trevor_api_key})
    body = r.json()
    assert r.status_code == 200 and body["paused"] is False
    assert body["insight"]["brief"]["headline"] == "Fine day." and body["insight"]["subject"] == "2026-12-17"
