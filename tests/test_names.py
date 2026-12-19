"""Merchant-name proposals: plausibility, null answers, pausing, and that nothing is stored for rejected names."""
import asyncio
import json

import pytest

from insights import gate, names, runner, store


def run(c):
    return asyncio.run(c)


@pytest.mark.parametrize("name,raw,ok", [
    ("Ashes Hotel", "Py *Ashes Hotel WARRENSBURG", True),
    ("Uber Eats", "Uber   *Eats HELP.UBER.COM", True),
    ("Revolut", "Revolut**1270* London", True),
    ("Starbucks", "Py *Ashes Hotel WARRENSBURG", False),
    ("1234", "Py *Ashes Hotel", False),
    ("https://x.com Ashes", "Py *Ashes Hotel", False),
    (None, "anything", False),
    ("A" * 80, "A" * 80, False),
])
def test_plausible(name, raw, ok):
    assert names.plausible(name, raw) is ok


def test_parse_name_null_and_garbage():
    assert names.parse_name('{"friendly_name": null, "why": "unreadable"}')["friendly_name"] is None
    assert names.parse_name("no json") is None


class P:
    def __init__(self, content): self.content = content

    async def chat(self, messages, **kw):
        return {"content": self.content, "model": "m", "usage": {"input_tokens": 5, "output_tokens": 5}}


@pytest.fixture
def gen(tmp_path, monkeypatch):
    db = str(tmp_path / "t.db"); orig = runner.generate

    def make(content, allowed=True):
        async def g(*a, **kw):
            async def chk(f): return gate.Decision(allowed, "ok" if allowed else "disabled")
            return await orig(*a, provider=P(content), gate_check=chk, path=db, **kw)
        monkeypatch.setattr(runner, "generate", g)
    return make, db


def test_a_good_suggestion_is_returned(gen):
    make, db = gen
    make(json.dumps({"friendly_name": "Ashes Hotel", "why": "Name in the text."}))
    out = run(names.propose_name("Py *Ashes Hotel WARRENSBURG", {"count": 6}))
    assert out["proposal"]["friendly_name"] == "Ashes Hotel"


def test_null_answer_is_no_proposal(gen):
    make, db = gen
    make(json.dumps({"friendly_name": None, "why": "Unreadable."}))
    assert run(names.propose_name("XJ4421 KK", {}))["proposal"] is None


def test_invented_name_is_rejected_and_not_stored(gen):
    make, db = gen
    make(json.dumps({"friendly_name": "Starbucks", "why": "guess"}))
    out = run(names.propose_name("Py *Ashes Hotel", {}))
    assert out["status"] == "no_proposal" and out["proposal"] is None
    assert store.latest_insight("finance", "merchant:Py *Ashes Hotel", db) is None


def test_paused_when_the_gate_is_closed(gen):
    make, db = gen
    make("{}", allowed=False)
    assert run(names.propose_name("Py *Ashes Hotel", {}))["status"] == "paused"


def test_endpoint_needs_key_and_caps_batch(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from api.insights import router
    from config import settings
    seen = []

    async def fake(raw, facts, **kw):
        seen.append(raw)
        return {"status": "ok", "proposal": {"friendly_name": "X", "why": ""}}

    monkeypatch.setattr(names, "propose_name", fake)
    c = TestClient(FastAPI()); app = c.app; app.include_router(router, prefix="/insights")
    items = [{"key": str(i), "raw_text": f"m{i}"} for i in range(20)]
    assert c.post("/insights/propose-names", json={"items": items}).status_code == 401
    r = c.post("/insights/propose-names", json={"items": items}, headers={"X-API-Key": settings.trevor_api_key}).json()
    assert len(seen) == 12 and len(r["proposals"]) == 12 and r["paused"] is False


def test_low_confidence_is_no_proposal_and_context_reaches_the_prompt(gen):
    make, db = gen
    make(json.dumps({"friendly_name": "Ashes Hotel", "confidence": "low", "why": "unsure"}))
    assert run(names.propose_name("Py *Ashes Hotel", {}))["proposal"] is None


def test_prompt_asks_for_context_not_just_the_first_word():
    for needle in ("categories", "places", "style_examples", "not just its first word", "confidence"):
        assert needle in names.SYSTEM


def test_person_transfers_and_reimbursements_are_excluded():
    assert names.excluded("Transfer to MORGAN DAVID MEDDOWS", {})
    assert names.excluded("Payment from J SMITH", {})
    assert names.excluded("X", {"categories": [{"sub_category": "Reimbursement Given"}]})
    assert not names.excluded("Revolut**1270* London", {"categories": [{"sub_category": "Internal Transfer"}]})
    out = run(names.propose_name("Transfer to MORGAN DAVID MEDDOWS", {}))
    assert out == {"status": "excluded", "proposal": None}


def test_locals_names_and_place_words_do_not_fool_the_check():
    place = frozenset({"kilda"})
    assert names.plausible("Woolies St Kilda", "WOOLWORTHS 3138 ST KILDA VI AUS", place)
    assert names.plausible("Coles St Kilda", "COLES 0668 ST KILDA AU", place)
    # an invented brand is not rescued by the suburb it was used in
    assert not names.plausible("Starbucks St Kilda", "COLES 0668 ST KILDA AU", place)
