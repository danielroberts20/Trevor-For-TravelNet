"""
What Trevor sends to the LLM provider, as numbers only (privacy audit follow-up, 2026-12-18).

One row per request that touched the provider or the database: the endpoint, model, token counts, which tools ran, which
tables the model's SQL read, how many rows and search hits were handed to the model, and how many characters were
embedded. NEVER content: no SQL text, no row values, no journal text, no answers. It lives in Trevor's own file (the
database TravelNet owns is read-only to Trevor) and rows older than RETENTION_DAYS are pruned.

Collection is safe by construction: every public function swallows its own errors, so auditing can never break a request.
"""
import contextvars
import json
import logging
import sqlite3
import threading
from datetime import datetime, timedelta, timezone

from config import settings

logger = logging.getLogger(__name__)

RETENTION_DAYS = 90
_lock = threading.Lock()
_current: contextvars.ContextVar["Turn | None"] = contextvars.ContextVar("audit_turn", default=None)

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    model TEXT,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    embedded_chars INTEGER NOT NULL DEFAULT 0,
    tools_json TEXT NOT NULL DEFAULT '{}',
    tables_json TEXT NOT NULL DEFAULT '{}',
    rows_sent INTEGER NOT NULL DEFAULT 0,
    journal_hits INTEGER NOT NULL DEFAULT 0,
    photo_hits INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_llm_turns_ts ON llm_turns(ts);
"""


class Turn:
    """Counters for one request. Plain data; written once by finish()."""

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.model: str | None = None
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.embedded_chars = 0
        self.tools: dict[str, int] = {}
        self.tables: dict[str, int] = {}      # table name -> queries that read it
        self.rows_sent = 0
        self.journal_hits = 0
        self.photo_hits = 0
        self.queries = 0

    @property
    def active(self) -> bool:
        return bool(self.llm_calls or self.embedded_chars or self.queries or self.tools
                    or self.journal_hits or self.photo_hits)


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(settings.audit_db_path, timeout=5)
    c.executescript(SCHEMA)
    return c


def begin(endpoint: str) -> "contextvars.Token":
    return _current.set(Turn(endpoint))


def current() -> "Turn | None":
    return _current.get()


def finish(token: "contextvars.Token") -> None:
    turn = _current.get()
    try:
        _current.reset(token)
    except Exception:
        pass
    if turn is None or not turn.active:
        return
    try:
        with _lock, _conn() as c:
            c.execute(
                "INSERT INTO llm_turns (ts, endpoint, model, llm_calls, prompt_tokens, completion_tokens, embedded_chars,"
                " tools_json, tables_json, rows_sent, journal_hits, photo_hits) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), turn.endpoint, turn.model, turn.llm_calls,
                 turn.prompt_tokens, turn.completion_tokens, turn.embedded_chars, json.dumps(turn.tools, sort_keys=True),
                 json.dumps(turn.tables, sort_keys=True), turn.rows_sent, turn.journal_hits, turn.photo_hits))
    except Exception as e:                                   # auditing must never break a request
        logger.warning("Audit write failed: %s", e)


def note_llm(model: str | None, usage) -> None:
    try:
        t = current()
        if t is None:
            return
        t.llm_calls += 1
        t.model = model or t.model
        t.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        t.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
    except Exception:
        pass


def note_embed(chars: int) -> None:
    try:
        t = current()
        if t is not None:
            t.embedded_chars += int(chars)
    except Exception:
        pass


def note_tool(name: str) -> None:
    try:
        t = current()
        if t is not None:
            t.tools[name] = t.tools.get(name, 0) + 1
    except Exception:
        pass


def note_query(tables, rows: int) -> None:
    """The tables a model-written query read, and how many rows came back (these are what the model is shown)."""
    try:
        t = current()
        if t is None:
            return
        t.queries += 1
        t.rows_sent += int(rows)
        for name in tables:
            t.tables[name] = t.tables.get(name, 0) + 1
    except Exception:
        pass


def note_hits(kind: str, n: int) -> None:
    try:
        t = current()
        if t is None:
            return
        if kind == "journal":
            t.journal_hits += int(n)
        elif kind == "photos":
            t.photo_hits += int(n)
    except Exception:
        pass


def prune() -> None:
    try:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with _lock, _conn() as c:
            c.execute("DELETE FROM llm_turns WHERE ts < ?", (cutoff,))
    except Exception as e:
        logger.warning("Audit prune failed: %s", e)


def summary(days: int = 7) -> dict:
    """Totals for the last `days` days. Numbers and names of tools/tables only."""
    days = max(1, min(int(days), RETENTION_DAYS))
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = {"days": days, "since": since, "turns": 0, "llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
           "embedded_chars": 0, "rows_sent": 0, "journal_hits": 0, "photo_hits": 0, "last_call": None,
           "by_endpoint": {}, "tools": {}, "tables": {}, "models": {}}
    try:
        with _lock, _conn() as c:
            for r in c.execute("SELECT ts, endpoint, model, llm_calls, prompt_tokens, completion_tokens, embedded_chars,"
                               " tools_json, tables_json, rows_sent, journal_hits, photo_hits FROM llm_turns WHERE ts >= ?"
                               " ORDER BY ts", (since,)):
                ts, ep, model, calls, pt, ct, emb, tools, tables, rows, jh, ph = r
                out["turns"] += 1
                out["llm_calls"] += calls; out["prompt_tokens"] += pt; out["completion_tokens"] += ct
                out["embedded_chars"] += emb; out["rows_sent"] += rows; out["journal_hits"] += jh; out["photo_hits"] += ph
                out["last_call"] = ts
                out["by_endpoint"][ep] = out["by_endpoint"].get(ep, 0) + 1
                if model:
                    out["models"][model] = out["models"].get(model, 0) + calls
                for k, v in json.loads(tools).items():
                    out["tools"][k] = out["tools"].get(k, 0) + v
                for k, v in json.loads(tables).items():
                    out["tables"][k] = out["tables"].get(k, 0) + v
    except Exception as e:
        logger.warning("Audit read failed: %s", e)
        out["error"] = "audit store unavailable"
    return out
