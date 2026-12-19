"""
insights/briefs.py
~~~~~~~~~~~~~~~~~~
The daily brief: Trevor turns a small block of FACTS (assembled by TravelNet) into a few calm sentences.

Narration only: the model gets no tools and no database, so it cannot look anything up or invent a source. Every claim
carries the key of the fact it rests on, and a cheap deterministic check rejects any number in the text that is not in
the facts. A brief that fails the check is retried once with the problem named; if it still fails it is not stored
(the Overview keeps showing the previous one). Personal data: the facts contain places and health figures, so the call
goes to the default provider (OpenAI) as personal data, never to Anthropic.

This prompt is the brief's own; Trevor's chat system prompt (prompt.py) is not touched.
"""
from __future__ import annotations

import hashlib
import json
import re

from insights import runner

FEATURE = "brief"

SYSTEM = """You write the owner's short daily brief about their trip-tracking system and their previous day.
You are given FACTS as JSON. Use only those facts.
Rules:
- Plain, calm, specific. No greetings, no emojis, no advice about health: describe, never diagnose.
- Never state a number, date or place that is not in FACTS. Do not round differently from FACTS.
- Keep it SHORT. The headline is one sentence of at most 14 words that summarises the whole day. At most 4 items, each at most 12 words, one fact each. Never repeat the headline in an item.
- If something in "needs_you" is non-zero or any system source is late, say so first. If everything is fine, say that in one line.
- Mention at most one highlight from "day" that is notably different from "vs_14d_avg", only if the difference is real.
Reply with JSON only: {"headline": "<one sentence>", "items": [{"text": "<one sentence>", "fact": "<the FACTS key it rests on, such as day.steps>"}], "highlight": "<one sentence or empty>"}
At most 4 items."""

_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _norm(tok: str) -> str:
    t = tok.replace(",", "").rstrip(".")
    try:
        f = float(t)
    except ValueError:
        return t
    return str(int(f)) if f == int(f) else str(f)


def allowed_numbers(facts) -> set[str]:
    """Every number that appears in the facts, plus the whole and one-decimal roundings of the decimals."""
    out: set[str] = set()
    text = json.dumps(facts)
    for tok in _NUM.findall(text):
        out.add(_norm(tok))
    def walk(v):
        if isinstance(v, bool):
            return
        if isinstance(v, float):
            out.add(_norm(str(round(v)))); out.add(_norm(str(round(v, 1)))); out.add(_norm(str(round(v, 2))))
        elif isinstance(v, dict):
            for x in v.values(): walk(x)
        elif isinstance(v, list):
            for x in v: walk(x)
    walk(facts)
    return out


def unsupported_numbers(texts: list[str], facts) -> list[str]:
    ok = allowed_numbers(facts)
    bad = []
    for t in texts:
        for tok in _NUM.findall(t):
            if _norm(tok) not in ok:
                bad.append(tok)
    return bad


def parse_brief(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("headline"), str) or not d["headline"].strip():
        return None
    items = [i for i in d.get("items") or [] if isinstance(i, dict) and isinstance(i.get("text"), str)][:5]
    return {"headline": d["headline"].strip(), "items": [{"text": i["text"].strip(), "fact": str(i.get("fact", ""))} for i in items],
            "highlight": str(d.get("highlight") or "").strip()}


def _texts(b: dict) -> list[str]:
    return [b["headline"], b["highlight"]] + [i["text"] for i in b["items"]]


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM.encode()).hexdigest()[:12]


async def make_brief(day: str, facts: dict, **kw) -> dict:
    """Generate (or serve) the brief for `day`. Returns the runner's result; status is also 'unverified' when two
    attempts both cited numbers that are not in the facts."""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "FACTS:\n" + json.dumps(facts, sort_keys=True)}]
    last_bad: list[str] = []
    for attempt in range(2):
        msgs = messages if not last_bad else messages + [{"role": "user", "content":
            f"Your previous brief used numbers that are not in FACTS: {', '.join(last_bad)}. Rewrite it using only numbers from FACTS."}]
        out = await runner.generate(FEATURE, day, msgs, data_class="personal", evidence=sorted(facts.keys()),
                                    prompt_hash=prompt_hash(), temperature=0.3, validate=_validate(facts), **kw)
        if out["status"] != "invalid":
            return out
        last_bad = out["problems"]
    return {"status": "unverified", "problems": last_bad, "insight": None}


def _validate(facts):
    def check(content: str) -> list[str]:
        b = parse_brief(content)
        if b is None:
            return ["not valid JSON"]
        return unsupported_numbers(_texts(b), facts)
    return check
