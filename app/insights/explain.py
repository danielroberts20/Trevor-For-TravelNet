"""
insights/explain.py
~~~~~~~~~~~~~~~~~~~
Short, evidence-bound explanations for the other P1 features, all built the same way as the daily brief: TravelNet sends
FACTS, the model (no tools, no database) narrates, every number it writes must be in the facts (one retry, then nothing
is stored), and the result is stored in Trevor's own insights table.

  anomaly  "What was this for?"     unusually high spending plus the records around its date; a suggestion the owner accepts or corrects
  explain  "Explain this"           the figures behind one Dashboard card
  triage   "What failed?"           a failed flow run: its name, error tail, recent run history

These prompts are theirs alone; Trevor's chat prompt.py is not touched. Explanations describe and suggest where to look:
they never state a cause as certain when the facts do not show one, and never advise on health.
"""
from __future__ import annotations

import hashlib
import json
import re

from insights import runner
from insights.briefs import unsupported_numbers

FEATURES = ("anomaly", "explain", "triage", "finance")

_COMMON = """You are given FACTS as JSON. Use only those facts.
Rules:
- Plain, calm and specific. No greetings, no emojis. Keep it SHORT: the summary is one sentence of at most 25 words; at most 3 reasons, each at most 18 words, each adding something the summary does not already say. Describe; never diagnose health or give medical advice.
- Never state a number, date, place or name that is not in FACTS. Do not round differently from FACTS.
- If the facts do not show a cause, say that plainly and say what would help to check. Do not guess.
Reply with JSON only: {"summary": "<one or two sentences>", "reasons": [{"text": "<one sentence>", "fact": "<the FACTS key it rests on>"}], "uncertainty": "<one sentence, or empty>"}
At most 3 reasons."""

SYSTEMS = {
    "anomaly": "A traveller's spending was flagged as unusually large. FACTS.flag is the spending. FACTS.evidence holds records "
               "from around that date, each under an id. The traveller already knows the amount is large, so never say that. Say what "
               "it was probably for: what was bought, and what trip, event, group activity or plan it served. Photos and journal "
               "entries from the same day and the next few days often show what a purchase was used for.\n"
               "Rules: use only FACTS; never state a number, date, place or name that is not in them; never advise on health or money. "
               "Start a guess with 'Probably'. If nothing beyond the payment itself says what it was for, the summary is exactly "
               "'No explanation found'.\n"
               'Reply with JSON only: {"summary": "<at most two short sentences, without ids>", '
               '"reasons": [{"text": "<what one record shows>", "fact": "<its evidence id>"}], "uncertainty": "<one sentence, or empty>"}\n'
               "At most 4 reasons.",
    "explain": "You explain one card from the owner's trip-tracking dashboard. FACTS.lines are the figures the owner can "
               "already see. FACTS.why, when present, holds the reasons behind the warning lines, worked out from their data, "
               "and the owner is shown those sentences under your answer. So do not restate the figures or repeat those "
               "sentences: in the summary, say the main reason behind the warnings and what to do first (the quickest useful "
               "step, or that nothing is needed), and return an empty reasons list and an empty uncertainty. Without "
               "FACTS.why, say only what stands out.\n" + _COMMON,
    "triage": "You triage one failed background job in the owner's trip-tracking system for the owner. FACTS holds the job's "
              "name, the error text and recent runs. Say what failed, whether it looks one-off or repeating from the run history, "
              "and one concrete next thing to check. Never suggest deleting data or restarting services as a first step.\n" + _COMMON,
    "finance": "You write the owner's weekly spending story from FACTS: the latest seven days of spending that exist, against the average of "
               "the four weeks before, by country and category, the biggest purchases, any unusual days, and (only if present) the "
               "month pace. If data_age_days is more than 3, say first that the newest transaction data is that many days old. "
               "State a pace only from month_pace.projected_month_gbp, as an estimate. Never advise what to spend or save.\n" + _COMMON,
}

_FENCE = re.compile(r"\{.*\}", re.S)


def parse_explanation(raw: str) -> dict | None:
    m = _FENCE.search(raw or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("summary"), str) or not d["summary"].strip():
        return None
    reasons = [r for r in d.get("reasons") or [] if isinstance(r, dict) and isinstance(r.get("text"), str)][:4]
    return {"summary": d["summary"].strip(),
            "reasons": [{"text": r["text"].strip(), "fact": str(r.get("fact", ""))} for r in reasons],
            "uncertainty": str(d.get("uncertainty") or "").strip()}


def _texts(e: dict) -> list[str]:
    return [e["summary"], e["uncertainty"]] + [r["text"] for r in e["reasons"]]


def prompt_hash(feature: str) -> str:
    return hashlib.sha256(SYSTEMS[feature].encode()).hexdigest()[:12]


def _validate(facts):
    def check(content: str) -> list[str]:
        e = parse_explanation(content)
        return ["not valid JSON"] if e is None else unsupported_numbers(_texts(e), facts)
    return check


async def make_explanation(feature: str, subject: str, facts: dict, **kw) -> dict:
    if feature not in FEATURES:
        raise ValueError(f"unknown feature {feature!r}")
    messages = [{"role": "system", "content": SYSTEMS[feature]},
                {"role": "user", "content": "FACTS:\n" + json.dumps(facts, sort_keys=True)}]
    last_bad: list[str] = []
    for _ in range(2):
        msgs = messages if not last_bad else messages + [{"role": "user", "content":
            f"Your previous answer used numbers that are not in FACTS: {', '.join(last_bad)}. Rewrite it using only numbers from FACTS."}]
        out = await runner.generate(feature, subject, msgs, data_class="personal", evidence=sorted(facts.keys()),
                                    prompt_hash=prompt_hash(feature), temperature=0.2, validate=_validate(facts), **kw)
        if out["status"] != "invalid":
            return out
        last_bad = out["problems"]
    return {"status": "unverified", "problems": last_bad, "insight": None}
