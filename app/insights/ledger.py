"""
insights/ledger.py
~~~~~~~~~~~~~~~~~~
The cost ledger and the monthly budget for BACKGROUND insights.

  record_call()   one row per model call (tokens, cost, background or interactive)
  month_spend()   background spend in the current UTC month (interactive chat is recorded but not capped)
  budget_state()  ok / warn (>= 80% of the soft limit) / capped (>= the hard limit), from the limits TravelNet serves

Prices: MODEL_PRICES_JSON (env) maps a model name to [input, output] USD per million tokens. A model with no
configured price is costed at a deliberately pessimistic default and marked `estimated`, so the hard cap can only err
towards pausing. The prices were not verified when this was written: set them from the vendors' current price pages.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

from insights import store

DEFAULT_PRICE_PER_M = (10.0, 30.0)     # pessimistic USD per million (input, output) tokens when a model has no price
WARN_FRACTION = 0.8


def _prices() -> dict:
    try:
        return json.loads(os.environ.get("MODEL_PRICES_JSON", "") or "{}")
    except ValueError:
        return {}


def price_for(model: str) -> tuple[tuple[float, float], bool]:
    """((input, output) USD per million tokens, estimated?)"""
    p = _prices().get(model)
    if isinstance(p, (list, tuple)) and len(p) == 2:
        return (float(p[0]), float(p[1])), False
    return DEFAULT_PRICE_PER_M, True


def cost_of(model: str, input_tokens: int, output_tokens: int) -> tuple[float, bool]:
    (pi, po), est = price_for(model)
    return round((input_tokens * pi + output_tokens * po) / 1_000_000, 6), est


def record_call(feature: str, provider: str, model: str, input_tokens: int, output_tokens: int, *,
                background: bool, personal: bool = False, path: str | None = None) -> float:
    cost, est = cost_of(model, input_tokens, output_tokens)
    with store.connect(path) as c:
        c.execute("INSERT INTO trevor_cost_ledger (at, feature, kind, provider, model, input_tokens, output_tokens,"
                  " cost_usd, estimated, personal) VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (store.now_iso(), feature, "background" if background else "interactive", provider, model,
                   input_tokens, output_tokens, cost, int(est), int(personal)))
    return cost


def month_start(now: datetime | None = None) -> str:
    n = now or datetime.now(timezone.utc)
    return n.strftime("%Y-%m-01T00:00:00Z")


def month_spend(now: datetime | None = None, path: str | None = None) -> float:
    with store.connect(path) as c:
        r = c.execute("SELECT COALESCE(SUM(cost_usd),0) FROM trevor_cost_ledger WHERE kind='background' AND at>=?",
                      (month_start(now),)).fetchone()
        return round(r[0], 6)


def budget_state(soft: float, hard: float, now: datetime | None = None, path: str | None = None) -> dict:
    spent = month_spend(now, path)
    state = "capped" if spent + 1e-9 >= hard else "warn" if spent + 1e-9 >= soft * WARN_FRACTION else "ok"
    return {"state": state, "spent_usd": spent, "soft_limit_usd": soft, "hard_limit_usd": hard}
