"""TR-001: a model-written query cannot run forever, ask for unlimited rows, or block the event loop."""
import asyncio
import sqlite3
import time
from unittest.mock import patch

import pytest

from retrieval import db_client

RUNAWAY = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE t(a INTEGER)")
    c.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(2000)])
    c.commit()
    c.close()

    def conn(*_a, **_k):
        k = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        k.row_factory = sqlite3.Row
        return k

    with patch.object(db_client, "_get_conn", conn):
        yield path


def test_runaway_query_is_stopped_at_the_deadline(db):
    t0 = time.monotonic()
    out = db_client.query(RUNAWAY, timeout_s=0.5)
    elapsed = time.monotonic() - t0
    assert elapsed < 3
    assert out["rows"] == [] and "stopped after" in out["error"]


def test_normal_query_unaffected(db):
    out = db_client.query("SELECT a FROM t WHERE a < 5 ORDER BY a")
    assert out["row_count"] == 5 and "error" not in out


def test_row_limit_is_clamped_to_the_server_ceiling(db):
    out = db_client.query("SELECT a FROM t", row_limit=10_000_000)
    assert out["row_count"] == db_client.MAX_ROWS and out["truncated"] is True


@pytest.mark.parametrize("bad", [0, -5, "abc", None])
def test_nonsense_row_limit_falls_back_safely(db, bad):
    out = db_client.query("SELECT a FROM t", row_limit=bad)
    assert 1 <= out["row_count"] <= db_client.MAX_ROWS


def test_non_deadline_errors_keep_their_message(db):
    out = db_client.query("SELECT nope FROM t")
    assert "no such column" in out["error"]


def test_slow_tool_does_not_block_the_event_loop():
    """A slow tool runs in a worker thread, so the loop keeps serving other requests (healthcheck etc.)."""
    from api import chat

    class FakeProvider:
        def __init__(self):
            self.calls = 0

        async def chat(self, messages, **kw):
            self.calls += 1
            if self.calls == 1:
                return {"finish_reason": "tool_calls", "assistant_message": {"role": "assistant", "content": None},
                        "tool_calls": [{"id": "1", "name": "query_db", "arguments": {"sql": "SELECT 1"}}]}
            return {"finish_reason": "stop", "content": "done"}

    def slow_dispatch(call):
        time.sleep(0.6)
        return {"ok": True}

    async def scenario():
        ticks = 0

        async def heartbeat():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.05)
                ticks += 1

        hb = asyncio.create_task(heartbeat())
        with patch.object(chat, "_dispatch_tool", slow_dispatch):
            text = await chat._run_turn([{"role": "user", "content": "hi"}], FakeProvider(), temperature=0.5)
        hb.cancel()
        return text, ticks

    text, ticks = asyncio.run(scenario())
    assert text == "done"
    assert ticks >= 5      # the loop kept ticking while the tool slept
