"""Explanations: parsing, the number check and retry, feature validation, endpoint auth and the stored-path round trip."""
import asyncio
import json
from unittest.mock import patch

import pytest

from insights import explain, gate, runner, store

FACTS = {"item": {"type": "spend", "gbp": 182.4}, "typical_gbp": 31.2, "flow": "daily-brief", "failed_runs_7d": 3}


def run(c):
    return asyncio.run(c)


def reply(summary="Spend was 182.4 against a typical 31.2.", reasons=None):
    return json.dumps({"summary": summary, "reasons": reasons or [{"text": "3 failed runs.", "fact": "failed_runs_7d"}], "uncertainty": ""})


class Scripted:
    def __init__(self, *r):
        self.r, self.calls = list(r), 0

    async def chat(self, messages, **kw):
        self.calls += 1
        return {"content": self.r.pop(0), "model": "m", "usage": {"input_tokens": 5, "output_tokens": 5}}


@pytest.fixture
def patched(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db")
    orig = runner.generate

    async def allow(feature):
        return gate.Decision(True, "ok")

    def make(p):
        async def gen(*a, **kw):
            return await orig(*a, provider=p, gate_check=allow, path=db, **kw)
        monkeypatch.setattr(runner, "generate", gen)
    return make, db


def test_parse_handles_garbage_and_caps_reasons():
    assert explain.parse_explanation("nope") is None
    assert explain.parse_explanation('{"summary": ""}') is None
    many = json.dumps({"summary": "s", "reasons": [{"text": str(i)} for i in range(9)]})
    assert len(explain.parse_explanation(many)["reasons"]) == 4


@pytest.mark.parametrize("feature", explain.FEATURES)
def test_each_feature_stores_a_verified_explanation(patched, feature):
    make, db = patched
    p = Scripted(reply()); make(p)
    out = run(explain.make_explanation(feature, "s1", FACTS))
    assert out["status"] == "ok" and p.calls == 1
    assert store.latest_insight(feature, "s1", db) is not None


def test_invented_number_retries_once_then_succeeds(patched):
    make, db = patched
    p = Scripted(reply("Spend was 999."), reply()); make(p)
    assert run(explain.make_explanation("anomaly", "s", FACTS))["status"] == "ok" and p.calls == 2


def test_two_bad_attempts_store_nothing(patched):
    make, db = patched
    p = Scripted(reply("Spend was 999."), reply("Spend was 888.")); make(p)
    out = run(explain.make_explanation("triage", "s", FACTS))
    assert out["status"] == "unverified" and store.latest_insight("triage", "s", db) is None


def test_unknown_feature_is_rejected():
    with pytest.raises(ValueError):
        run(explain.make_explanation("nonsense", "s", FACTS))


def test_endpoints_auth_and_feature_validation(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.insights import router
    from config import settings
    db = str(tmp_path / "t.db")
    store.put_insight("explain", "card:x", reply(), ["item"], path=db)
    monkeypatch.setattr(store, "connect", lambda path=None, _c=store.connect: _c(db))

    async def allowed(feature):
        return gate.Decision(True, "ok")

    app = FastAPI(); app.include_router(router, prefix="/insights")
    c = TestClient(app); h = {"X-API-Key": settings.trevor_api_key}
    assert c.post("/insights/explain", json={"feature": "explain", "subject": "s", "facts": {}}).status_code == 401
    assert c.post("/insights/explain", json={"feature": "nonsense", "subject": "s", "facts": {}}, headers=h).status_code == 400
    with patch("api.insights.gate.check", allowed):
        r = c.get("/insights/explain/latest", params={"feature": "explain", "subject": "card:x"}, headers=h).json()
    assert r["paused"] is False and r["insight"]["explanation"]["summary"].startswith("Spend was")


def test_recent_lists_newest_first(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.insights import router
    from config import settings
    db = str(tmp_path / "t.db")
    store.put_insight("triage", "run:1", reply("Run one failed."), [], path=db)
    store.put_insight("triage", "run:2", reply("Run two failed."), [], path=db)
    store.put_insight("anomaly", "a:1", reply(), [], path=db)
    monkeypatch.setattr(store, "connect", lambda path=None, _c=store.connect: _c(db))

    async def allowed(feature):
        return gate.Decision(True, "ok")

    app = FastAPI(); app.include_router(router, prefix="/insights")
    with patch("api.insights.gate.check", allowed):
        r = TestClient(app).get("/insights/explain/recent", params={"feature": "triage"}, headers={"X-API-Key": settings.trevor_api_key}).json()
    assert [i["subject"] for i in r["items"]] == ["run:2", "run:1"]


def test_recent_can_filter_by_subject_prefix(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.insights import router
    from config import settings
    db = str(tmp_path / "t.db")
    store.put_insight("finance", "weekly:2026-11-30", reply("Story."), [], path=db)
    store.put_insight("finance", "merchant:Coles", '{"friendly_name": "Coles"}', [], path=db)
    monkeypatch.setattr(store, "connect", lambda path=None, _c=store.connect: _c(db))

    async def allowed(feature):
        return gate.Decision(True, "ok")

    app = FastAPI(); app.include_router(router, prefix="/insights")
    with patch("api.insights.gate.check", allowed):
        r = TestClient(app).get("/insights/explain/recent", params={"feature": "finance", "subject_prefix": "weekly:", "hours": 720},
                                headers={"X-API-Key": settings.trevor_api_key}).json()
    assert [i["subject"] for i in r["items"]] == ["weekly:2026-11-30"]
