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

SYSTEM = """You suggest a short, friendly name for a merchant in the owner's personal finance records, from a bank-transaction string.
FACTS has: raw_text (the merchant string); categories (how the owner's own categoriser sorted these transactions, most common
first, with counts: this is the strongest hint of what kind of place it is); places (where the card was used, most common first);
count and amounts; and style_examples (names the owner already chose: match their style, length and capitalisation).
How to decide:
- Read the whole raw_text, not just its first word. Drop card-processor prefixes (PY *, TST*, SQ *), branch and store numbers,
  card digits, domains, legal suffixes (PTY LTD, LLC) and place names that are only the location.
- Keep every word that is part of the business name ("Fire & Ice", "Ashes Hotel", "Nomads Melbourne St Kilda" -> "Nomads St Kilda"
  only if that reads as the name). Do not reduce a multi-word name to its first word.
- Use categories and places to read cryptic strings: an abbreviation in a vending or canteen category is probably a vending machine;
  a place name in the text that matches the places is just the location. You may add a plain descriptor the category supports
  ("Vending Machine", "Laundromat") only when the text itself has a matching word.
- Shops and food chains with many branches (supermarkets, fast food, cafes, chemists): add the suburb or town from places so each
  branch stays distinguishable: "Coles St Kilda", "KFC St Kilda", "McDonald's St Kilda". Use the place the card was mostly used at.
  Do not add a place to a venue whose name already includes it, or to online services, ride-share, delivery apps or transfers.
- Use the everyday name locals use: Woolworths is "Woolies" ("Woolies St Kilda").
- Use normal capitalisation. 1 to 4 words, plus the place where it applies. Never invent a business that is not in the raw text.
- If you are not reasonably sure, answer null.
Reply with JSON only: {"friendly_name": "<name or null>", "confidence": "high" | "medium" | "low", "why": "<one short sentence naming the evidence, such as the category>"}"""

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
    conf = str(d.get("confidence") or "medium").lower()
    return {"friendly_name": name.strip() if isinstance(name, str) and name.strip() and conf != "low" else None,
            "confidence": conf if conf in ("high", "medium", "low") else "medium", "why": str(d.get("why") or "").strip()[:200]}


# Everyday short names that are not substrings of the official name.
ALIASES = {"woolies": "woolworths", "maccas": "mcdonalds", "macdonalds": "mcdonalds"}
_PERSON_TRANSFER = re.compile(r"^\s*(transfer|payment)\s+(to|from)\b", re.I)


def excluded(raw_text: str, facts: dict) -> bool:
    """Person transfers and reimbursements are never named: a name for a person is not a merchant name."""
    if _PERSON_TRANSFER.match(raw_text or ""):
        return True
    return any("reimburs" in str(c.get("sub_category", "")).lower() for c in facts.get("categories") or [])


def plausible(name: str | None, raw_text: str, ignore_words: frozenset = frozenset()) -> bool:
    """The name must share a word of 3+ letters with the raw text. Words that are only the location (ignore_words, from the
    places the card was used) do not count, so adding a suburb cannot make an invented brand look plausible."""
    if not name or len(name) > 60 or "http" in name.lower() or "@" in name:
        return False
    if not re.search(r"[A-Za-z]", name):
        return False
    squashed = re.sub(r"[^a-z]", "", raw_text.lower())
    words = [ALIASES.get(w, w) for w in _WORD.findall(name.lower()) if w not in ignore_words]
    return any(w in squashed for w in words)


def _place_words(facts: dict) -> frozenset:
    out = set()
    for p in facts.get("places") or []:
        out.update(_WORD.findall(str(p.get("place", "")).lower()))
    return frozenset(out)


async def propose_name(raw_text: str, facts: dict, **kw) -> dict:
    """{"status": ..., "proposal": {"friendly_name", "why"} | None}. A null or implausible answer is no proposal."""
    if excluded(raw_text, facts):
        return {"status": "excluded", "proposal": None}
    ignore = _place_words(facts)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "FACTS:\n" + json.dumps({"raw_text": raw_text, **facts}, sort_keys=True)}]
    problems: list[str] = []

    def check(content: str) -> list[str]:
        p = parse_name(content)
        if p is None:
            return ["not valid JSON"]
        if p["friendly_name"] and not plausible(p["friendly_name"], raw_text, ignore):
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
