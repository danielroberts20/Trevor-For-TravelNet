"""Insights store, cost ledger and the gate every background model call must pass."""
import asyncio
from datetime import datetime, timezone

import pytest

from insights import gate, ledger, store


@pytest.fixture
def db(tmp_path):
    return str(tmp_path / "trevor.db")


@pytest.fixture(autouse=True)
def _fresh_gate():
    gate.reset_cache()
    yield
    gate.reset_cache()


def test_insight_roundtrip_and_latest_wins(db):
    a = store.put_insight("brief", "2026-12-18", {"text": "one"}, ["row:1"], model="m", path=db)
    b = store.put_insight("brief", "2026-12-18", {"text": "two"}, path=db)
    got = store.latest_insight("brief", "2026-12-18", db)
    assert got["id"] == b > a and got["content"] == {"text": "two"}
    assert store.latest_insight("brief", "2026-12-19", db) is None


def test_undo_hides_an_insight_and_reveals_the_previous(db):
    store.put_insight("brief", "d", "first", path=db)
    b = store.put_insight("brief", "d", "second", path=db)
    assert store.undo_insight(b, db) is True and store.undo_insight(b, db) is False
    assert store.latest_insight("brief", "d", db)["content"] == "first"


def test_cached_by_input_hash(db):
    store.put_insight("explain", "s", "answer", input_hash="h1", path=db)
    assert store.cached_by_input("explain", "h1", db)["content"] == "answer"
    assert store.cached_by_input("explain", "other", db) is None


def test_unpriced_model_is_estimated_pessimistically(db, monkeypatch):
    monkeypatch.delenv("MODEL_PRICES_JSON", raising=False)
    cost = ledger.record_call("brief", "openai", "mystery", 1_000_000, 0, background=True, path=db)
    assert cost == 10.0
    with store.connect(db) as c:
        assert c.execute("SELECT estimated FROM trevor_cost_ledger").fetchone()[0] == 1


def test_configured_price_is_used_and_not_estimated(db, monkeypatch):
    monkeypatch.setenv("MODEL_PRICES_JSON", '{"m": [1.0, 2.0]}')
    assert ledger.cost_of("m", 1_000_000, 500_000) == (2.0, False)


def test_only_background_spend_counts_and_months_reset(db, monkeypatch):
    monkeypatch.setenv("MODEL_PRICES_JSON", '{"m": [1.0, 1.0]}')
    ledger.record_call("brief", "openai", "m", 2_000_000, 0, background=True, path=db)
    ledger.record_call("chat", "openai", "m", 9_000_000, 0, background=False, path=db)
    assert ledger.month_spend(path=db) == 2.0
    next_month = datetime(2099, 1, 5, tzinfo=timezone.utc)
    assert ledger.month_spend(next_month, db) == 0.0


@pytest.mark.parametrize("spent,state", [(0.0, "ok"), (2.39, "ok"), (2.4, "warn"), (4.99, "warn"), (5.0, "capped")])
def test_budget_states(db, monkeypatch, spent, state):
    monkeypatch.setenv("MODEL_PRICES_JSON", '{"m": [1.0, 0.0]}')
    if spent:
        ledger.record_call("brief", "openai", "m", round(spent * 1_000_000), 0, background=True, path=db)
    assert ledger.budget_state(3.0, 5.0, path=db)["state"] == state


def run(coro):
    return asyncio.run(coro)


def sw(enabled=True, brief=True, soft=3.0, hard=5.0):
    async def fetch():
        return {"enabled": enabled, "features": {"brief": enabled and brief}, "soft_limit_usd": soft, "hard_limit_usd": hard}
    return fetch


def test_gate_allows_when_on_and_under_the_cap(db):
    d = run(gate.check("brief", sw(), db))
    assert d.allowed and d.reason == "ok"


def test_gate_blocks_when_disabled_or_feature_off(db):
    assert run(gate.check("brief", sw(enabled=False), db)).reason == "disabled"
    gate.reset_cache()
    assert run(gate.check("brief", sw(brief=False), db)).reason == "disabled"
    gate.reset_cache()
    assert run(gate.check("unknown_feature", sw(), db)).reason == "disabled"


def test_gate_fails_closed_when_travelnet_is_unreadable(db):
    async def broken():
        return None
    d = run(gate.check("brief", broken, db))
    assert not d.allowed and d.reason == "unreachable"


def test_gate_pauses_at_the_hard_cap(db, monkeypatch):
    monkeypatch.setenv("MODEL_PRICES_JSON", '{"m": [1.0, 0.0]}')
    ledger.record_call("brief", "openai", "m", 5_000_000, 0, background=True, path=db)
    d = run(gate.check("brief", sw(), db))
    assert not d.allowed and d.reason == "capped" and d.budget["spent_usd"] == 5.0


def test_switch_answer_is_cached_briefly(db):
    calls = []

    async def fetch():
        calls.append(1)
        return {"features": {"brief": True}}

    run(gate.check("brief", fetch, db)); run(gate.check("brief", fetch, db))
    assert len(calls) == 1
