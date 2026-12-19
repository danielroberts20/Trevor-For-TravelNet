"""
api/insights.py
~~~~~~~~~~~~~~~
Endpoints for Trevor-powered insights (the master switch and monthly cap are enforced inside the runner/gate).

  POST /insights/brief         TravelNet's daily-brief flow sends the facts; returns {status, insight}
  GET  /insights/brief/latest  What the Overview card shows: the latest stored brief, marked paused when the gate is closed
Both need the same X-API-Key as /chat.
"""
import logging

from fastapi import APIRouter, Header, HTTPException  # type: ignore
from pydantic import BaseModel

from api.auth_key import key_ok
from config import settings
from insights import briefs, explain, gate, names, store

logger = logging.getLogger(__name__)
router = APIRouter()


class BriefRequest(BaseModel):
    date: str
    facts: dict


def _present(row: dict | None) -> dict | None:
    if not row:
        return None
    parsed = briefs.parse_brief(row["content"]) if isinstance(row["content"], str) else None
    return {"id": row["id"], "subject": row["subject"], "created_at": row["created_at"], "brief": parsed,
            "evidence": row["evidence"], "model": row["model"], "cost_usd": row["cost_usd"]}


@router.post("/brief")
async def create_brief(req: BriefRequest, x_api_key: str = Header(default="")):
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    out = await briefs.make_brief(req.date, req.facts)
    return {"status": out["status"], "reason": out.get("reason"), "insight": _present(out.get("insight"))}


@router.get("/brief/latest")
async def latest_brief(x_api_key: str = Header(default="")):
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    d = await gate.check(briefs.FEATURE)
    with store.connect() as c:
        r = c.execute("SELECT * FROM trevor_insights WHERE feature=? AND undone=0 ORDER BY subject DESC, id DESC LIMIT 1",
                      (briefs.FEATURE,)).fetchone()
    row = store._row(r) if r else None
    return {"paused": not d.allowed, "reason": None if d.allowed else d.reason, "insight": _present(row)}


class ExplainRequest(BaseModel):
    feature: str
    subject: str
    facts: dict


def _present_explanation(row: dict | None) -> dict | None:
    if not row:
        return None
    return {"id": row["id"], "subject": row["subject"], "created_at": row["created_at"],
            "explanation": explain.parse_explanation(row["content"]) if isinstance(row["content"], str) else None,
            "model": row["model"]}


@router.post("/explain")
async def create_explanation(req: ExplainRequest, x_api_key: str = Header(default="")):
    """Anomaly / Explain-this / failure triage. TravelNet sends the facts; same gate, cap and number check as the brief."""
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    if req.feature not in explain.FEATURES:
        raise HTTPException(status_code=400, detail="feature must be one of " + ", ".join(explain.FEATURES))
    out = await explain.make_explanation(req.feature, req.subject[:200], req.facts)
    return {"status": out["status"], "reason": out.get("reason"), "insight": _present_explanation(out.get("insight"))}


@router.get("/explain/latest")
async def latest_explanation(feature: str, subject: str, x_api_key: str = Header(default="")):
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    if feature not in explain.FEATURES:
        raise HTTPException(status_code=400, detail="unknown feature")
    d = await gate.check(feature)
    return {"paused": not d.allowed, "reason": None if d.allowed else d.reason,
            "insight": _present_explanation(store.latest_insight(feature, subject))}


@router.get("/explain/recent")
async def recent_explanations(feature: str, limit: int = 5, hours: int = 48, subject_prefix: str = "", x_api_key: str = Header(default="")):
    """The newest stored explanations of one kind (the Overview shows recent failure triage this way)."""
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    if feature not in explain.FEATURES:
        raise HTTPException(status_code=400, detail="unknown feature")
    limit = max(1, min(limit, 20))
    with store.connect() as c:
        rows = c.execute("SELECT * FROM trevor_insights WHERE feature=? AND undone=0 AND created_at >= datetime('now', ?) "
                         "AND subject LIKE ? ESCAPE '\\' ORDER BY id DESC LIMIT ?",
                         (feature, f"-{max(1, min(hours, 720))} hours",
                          subject_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%", limit)).fetchall()
    d = await gate.check(feature)
    return {"paused": not d.allowed, "items": [_present_explanation(store._row(r)) for r in rows]}


class NameItem(BaseModel):
    key: str
    raw_text: str
    currency: str = ""
    count: int = 0
    usual_amount: float | None = None
    categories: list[dict] = []
    places: list[dict] = []
    amounts: dict = {}


class NameRequest(BaseModel):
    items: list[NameItem]
    style_examples: list[str] = []


@router.post("/propose-names")
async def propose_names(req: NameRequest, x_api_key: str = Header(default="")):
    """Finance proposals: a suggested friendly name per merchant string. Suggestions only; nothing is written to
    TravelNet. At most 12 merchants per call; the first paused/capped answer ends the batch."""
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    results: dict = {}
    paused = None
    for it in req.items[:12]:
        out = await names.propose_name(it.raw_text[:200], {
            "currency": it.currency, "count": it.count, "usual_amount": it.usual_amount, "categories": it.categories[:4],
            "places": it.places[:4], "amounts": it.amounts, "style_examples": [e[:60] for e in req.style_examples[:12]]})
        if out["status"] == "paused":
            paused = out.get("reason")
            break
        results[it.key] = out["proposal"]
    return {"paused": paused is not None, "reason": paused, "proposals": results}
