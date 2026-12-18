"""
insights/store.py
~~~~~~~~~~~~~~~~~
Trevor's own small database (STATE_PATH, a writable volume): the insights it has produced and the ledger of what
background model calls cost. It is separate from travel.db on purpose: Trevor never writes TravelNet's data, and
everything here is Tier 1 (Trevor-owned, auto-written, with provenance and an undo flag).

  trevor_insights      one row per generated insight: what, for which subject, the content, the evidence it cites
                       (row ids or queries), and its provenance (model, prompt hash, input hash, cost)
  trevor_cost_ledger   one row per model call: tokens, cost, whether it was background work or interactive,
                       and whether the cost was priced or only estimated
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS trevor_insights (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    feature TEXT NOT NULL,
    subject TEXT NOT NULL,
    content TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '[]',
    provider TEXT, model TEXT, prompt_hash TEXT,
    input_hash TEXT,
    cost_usd REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    undone INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_insights_lookup ON trevor_insights(feature, subject, id);
CREATE INDEX IF NOT EXISTS idx_insights_input ON trevor_insights(feature, input_hash);
CREATE TABLE IF NOT EXISTS trevor_cost_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    feature TEXT NOT NULL,
    kind TEXT NOT NULL,                  -- 'background' or 'interactive'
    provider TEXT NOT NULL, model TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0, output_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0,
    estimated INTEGER NOT NULL DEFAULT 0, -- 1 when no price was configured for the model and a default was assumed
    personal INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_ledger_at ON trevor_cost_ledger(at);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def connect(path: str | None = None):
    conn = sqlite3.connect(path or settings.state_path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def put_insight(feature: str, subject: str, content: dict | str, evidence: list | None = None, *, provider: str = "",
                model: str = "", prompt_hash: str = "", input_hash: str = "", cost_usd: float = 0.0,
                path: str | None = None) -> int:
    with connect(path) as c:
        cur = c.execute(
            "INSERT INTO trevor_insights (feature, subject, content, evidence, provider, model, prompt_hash, input_hash,"
            " cost_usd, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (feature, subject, json.dumps(content), json.dumps(evidence or []), provider, model, prompt_hash,
             input_hash, cost_usd, now_iso()))
        return cur.lastrowid


def _row(r) -> dict:
    d = dict(r)
    d["content"] = json.loads(d["content"])
    d["evidence"] = json.loads(d["evidence"])
    return d


def latest_insight(feature: str, subject: str, path: str | None = None) -> dict | None:
    """The newest insight that has not been undone: what a card shows, also when insights are paused."""
    with connect(path) as c:
        r = c.execute("SELECT * FROM trevor_insights WHERE feature=? AND subject=? AND undone=0 ORDER BY id DESC LIMIT 1",
                      (feature, subject)).fetchone()
        return _row(r) if r else None


def cached_by_input(feature: str, input_hash: str, path: str | None = None) -> dict | None:
    """The same input was already answered: reuse it instead of paying again."""
    with connect(path) as c:
        r = c.execute("SELECT * FROM trevor_insights WHERE feature=? AND input_hash=? AND undone=0 ORDER BY id DESC LIMIT 1",
                      (feature, input_hash)).fetchone()
        return _row(r) if r else None


def undo_insight(insight_id: int, path: str | None = None) -> bool:
    with connect(path) as c:
        return c.execute("UPDATE trevor_insights SET undone=1 WHERE id=? AND undone=0", (insight_id,)).rowcount > 0
