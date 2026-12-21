"""GET /audit/summary: what Trevor has sent to the LLM provider, as counts (see app/audit.py). Needs Trevor's API key."""
from fastapi import APIRouter, Header, HTTPException, Query  # type: ignore

import audit
from api.auth_key import key_ok
from config import settings

router = APIRouter()


@router.get("/summary")
def audit_summary(days: int = Query(7, ge=1, le=90), x_api_key: str = Header(default="")):
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    return audit.summary(days)
