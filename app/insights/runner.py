"""
insights/runner.py
~~~~~~~~~~~~~~~~~~
The job runner for background insights: the one place that generates and stores them.

    out = await runner.generate("brief", "2026-12-19", messages, data_class="personal", evidence=[...])

Order of events (each step can end the run):
  1. Same input as before: serve the stored insight, free.                          -> status "cached"
  2. The gate (master switch, feature toggle, monthly hard cap, TravelNet reachable): if closed, serve the last stored
     insight for this subject marked paused, or nothing yet.                       -> status "paused"
  3. Pick the vendor: personal data goes to the default provider (OpenAI); only "non_personal" work may use Anthropic.
  4. Call the model, record tokens and cost in the ledger, store the insight with its provenance.   -> status "ok"
     (an optional validate(content) check can reject the answer: it is paid for and ledgered, not stored  -> "invalid")
"""
from __future__ import annotations

import hashlib
import json

from insights import gate, ledger, store
from llm.provider import get_provider_for


def input_hash(feature: str, messages: list[dict], data_class: str, model: str | None) -> str:
    blob = json.dumps({"f": feature, "m": messages, "d": data_class, "model": model or ""}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


async def generate(feature: str, subject: str, messages: list[dict], *, data_class: str = "personal",
                   evidence: list | None = None, prompt_hash: str = "", temperature: float = 0.3,
                   model: str | None = None, provider=None, gate_check=gate.check, path: str | None = None,
                   validate=None) -> dict:
    h = input_hash(feature, messages, data_class, model)
    hit = store.cached_by_input(feature, h, path)
    if hit:
        return {"status": "cached", "insight": hit}

    decision = await gate_check(feature)
    if not decision.allowed:
        return {"status": "paused", "reason": decision.reason, "insight": store.latest_insight(feature, subject, path)}

    prov = provider or get_provider_for(data_class)
    name = type(prov).__name__.replace("Provider", "").lower()
    kwargs = {"temperature": temperature, "model": model}
    if name == "anthropic":
        kwargs["data_class"] = data_class
    result = await prov.chat(messages, **kwargs)

    if validate is not None:
        problems = validate(result.get("content", ""))
        if problems:                    # the call was paid for, so it is recorded, but nothing is stored or shown
            usage = result.get("usage") or {}
            ledger.record_call(feature, name, result.get("model") or model or "", int(usage.get("input_tokens", 0)),
                               int(usage.get("output_tokens", 0)), background=True,
                               personal=(data_class != "non_personal"), path=path)
            return {"status": "invalid", "problems": problems, "insight": None}

    usage = result.get("usage") or {}
    used_model = result.get("model") or model or ""
    cost = ledger.record_call(feature, name, used_model, int(usage.get("input_tokens", 0)),
                              int(usage.get("output_tokens", 0)), background=True,
                              personal=(data_class != "non_personal"), path=path)
    insight_id = store.put_insight(feature, subject, result.get("content", ""), evidence, provider=name,
                                   model=used_model, prompt_hash=prompt_hash, input_hash=h, cost_usd=cost, path=path)
    return {"status": "ok", "insight": store.latest_insight(feature, subject, path) | {"id": insight_id}}
