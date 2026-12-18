"""
insights/gate.py
~~~~~~~~~~~~~~~~
The one question every background model call asks first: may I run?

    decision = await gate.check("brief")      # Decision(allowed, reason, budget)

  reason "ok"          run it
  reason "disabled"    the master switch or this feature's toggle is off (TravelNet's runtime setting)
  reason "capped"      this month's background spend reached the hard limit: paused until next month or a higher limit
  reason "unreachable" TravelNet's answer could not be read: fail closed, spend nothing

Interactive chat and the journal interview do not go through this gate. The setting is read from TravelNet
(GET /metadata/trevor-insights, authenticated with TREVOR_API_KEY) and cached for CACHE_SECONDS.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import httpx

from config import settings
from insights import ledger

logger = logging.getLogger(__name__)

CACHE_SECONDS = 30
_cache: dict = {"at": 0.0, "value": None}


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str
    budget: dict = field(default_factory=dict)


async def fetch_switch(client_factory=httpx.AsyncClient) -> dict | None:
    try:
        async with client_factory(timeout=5) as c:
            r = await c.get(f"{settings.travelnet_url.rstrip('/')}/metadata/trevor-insights",
                            headers={"Authorization": f"Bearer {settings.trevor_api_key}"})
            r.raise_for_status()
            data = r.json()
            return data if isinstance(data, dict) and "features" in data else None
    except Exception as e:
        logger.warning("insights switch unreadable (%s): background insights stay off", type(e).__name__)
        return None


async def get_switch(fetch=fetch_switch, now=time.monotonic) -> dict | None:
    t = now()
    if _cache["value"] is not None and t - _cache["at"] < CACHE_SECONDS:
        return _cache["value"]
    value = await fetch()
    _cache.update(at=t, value=value)
    return value


def reset_cache() -> None:
    _cache.update(at=0.0, value=None)


async def check(feature: str, fetch=fetch_switch, path: str | None = None) -> Decision:
    sw = await get_switch(fetch)
    if sw is None:
        return Decision(False, "unreachable")
    if not sw.get("features", {}).get(feature, False):
        return Decision(False, "disabled")
    budget = ledger.budget_state(float(sw.get("soft_limit_usd", 3.0)), float(sw.get("hard_limit_usd", 5.0)), path=path)
    if budget["state"] == "capped":
        return Decision(False, "capped", budget)
    return Decision(True, "ok", budget)
