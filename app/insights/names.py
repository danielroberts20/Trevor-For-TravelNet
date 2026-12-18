"""
insights/names.py
~~~~~~~~~~~~~~~~~
Finance proposals, first slice: suggest a short friendly name for a merchant string ("Py *Ashes Hotel WARRENSBURG" ->
"Ashes Hotel"). This is a PROPOSAL: nothing is written anywhere by Trevor. The Dashboard shows it next to the merchant and
one tap by the owner saves it through the existing name-rule endpoint (the owner's own, validated route).

The model sees only the merchant text, currency, how many times it appears and its usual amount. A suggestion is kept only if
it is plausible: short, no digits-only or URL names, and it shares at least one word of three or more letters with the
original text, so it cannot invent a business. The model may answer null when unsure, which is the right answer for
unreadable card strings.
"""
from __future__ import annotations

import hashlib
import json
import re

from insights import runner

FEATURE = "finance"

SYSTEM = """You suggest a short, friendly business name for a bank-transaction merchant string, for the owner's personal finance records.
You are given FACTS: the raw merchant text, currency, how many times it appears and its usual amount.
Rules:
- Use only what is in the raw text. Remove card-processor prefixes, branch codes, card digits, locations and legal suffixes.
- Keep the name short (1 to 4 words) and in normal capitalisation, such as "Uber Eats" or "Ashes Hotel".
- If the text is not readable as a business name, answer null. Never guess a business that is not in the text.
Reply with JSON only: {"friendly_name": "<name or null>", "why": "<one short sentence>"}"""

_FENCE = re.compile(r"\{.*\}", re.S)
_WORD = re.compile(r"[a-z]{3,}")


def prompt_hash() -> str:
    return hashlib.sha256(SYSTEM.encode()).hexdigest()[:12]


def parse_name(raw: str) -> dict | None:
    m = _FENCE.search(raw or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    name = d.get("friendly_name")
    return {"friendly_name": name.strip() if isinstance(name, str) and name.strip() else None, "why": str(d.get("why") or "").strip()[:200]}


def plausible(name: str | None, raw_text: str) -> bool:
    if not name or len(name) > 60 or "http" in name.lower() or "@" in name:
        return False
    if not re.search(r"[A-Za-z]", name):
        return False
    squashed = re.sub(r"[^a-z]", "", raw_text.lower())
    return any(w in squashed for w in _WORD.findall(name.lower()))


async def propose_name(raw_text: str, facts: dict, **kw) -> dict:
    """{"status": ..., "proposal": {"friendly_name", "why"} | None}. A null or implausible answer is no proposal."""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "FACTS:\n" + json.dumps({"raw_text": raw_text, **facts}, sort_keys=True)}]
    problems: list[str] = []

    def check(content: str) -> list[str]:
        p = parse_name(content)
        if p is None:
            return ["not valid JSON"]
        if p["friendly_name"] and not plausible(p["friendly_name"], raw_text):
            problems.append(p["friendly_name"])
            return ["name does not come from the text"]
        return []

    out = await runner.generate(FEATURE, f"merchant:{raw_text[:100]}", messages, data_class="personal", evidence=["raw_text"],
                                prompt_hash=prompt_hash(), temperature=0.1, validate=check, **kw)
    if out["status"] in ("invalid",):
        return {"status": "no_proposal", "proposal": None}
    if out["status"] == "paused":
        return {"status": "paused", "reason": out.get("reason"), "proposal": None}
    content = out["insight"]["content"] if out.get("insight") else None
    p = parse_name(content) if isinstance(content, str) else None
    return {"status": out["status"], "proposal": p if p and p["friendly_name"] else None}
