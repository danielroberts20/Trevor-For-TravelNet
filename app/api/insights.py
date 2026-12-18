"""
api/insights.py
~~~~~~~~~~~~~~~
Endpoints for Trevor-powered insights (the master switch and monthly cap are enforced inside the runner/gate).

  POST /insights/brief         TravelNet's daily-brief flow sends the facts; returns {status, insight}
  GET  /insights/brief/latest  What the Overview card shows: the latest stored brief, marked paused when the gate is closed
Both need the same X-API-Key as /chat.
"""
import json
import logging

from fastapi import APIRouter, Header, HTTPException  # type: ignore
from pydantic import BaseModel

from api.auth_key import key_ok
from config import settings
from insights import briefs, gate, store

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
    row = None
    if r:
        row = dict(r); row["evidence"] = json.loads(row["evidence"])
    return {"paused": not d.allowed, "reason": None if d.allowed else d.reason, "insight": _present(row)}
