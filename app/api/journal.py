"""
/journal endpoints for the Dashboard's journal page.

POST /journal/interview  one turn of an interview about a day the user is trying to remember.
                         Trevor investigates first (query_db, search_journal), then asks one
                         question at a time about what only the user can know.
POST /journal/draft      turns the day's brief (and optionally an interview) into a first-person
                         draft for the user to edit.

Nothing is saved here. TravelNet stores an entry only after the user confirms it, and a place
note Trevor proposes (<NOTE>) is saved only after the user confirms that too.

Both use JOURNAL_MODEL (a larger model than everyday chat) when it is set.
"""
import functools
import inspect
import json
import logging
import re
from typing import Optional

from fastapi import APIRouter, Header, HTTPException  # type: ignore
from pydantic import BaseModel, Field  # type: ignore

from config import settings
from llm.ollama import ComputeWarmingUp
from llm.provider import get_provider
from tools.query_db import TOOL_DEFINITION as QUERY_DB_TOOL
from tools.search_journal import TOOL_DEFINITION as SEARCH_JOURNAL_TOOL

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_FACTS_CHARS = 12000
MAX_TURNS = 40
MAX_TOOL_ITERATIONS = 6
INTERVIEW_TOOLS = [QUERY_DB_TOOL, SEARCH_JOURNAL_TOOL]


def _model() -> Optional[str]:
    return settings.journal_model or None


def _effort() -> Optional[str]:
    return settings.journal_reasoning_effort or None


def _auth(x_api_key: str) -> None:
    if x_api_key != settings.trevor_api_key:
        raise HTTPException(status_code=401, detail="Unauthorised")


class Turn(BaseModel):
    role: str   # "user" (Dan) | "assistant" (Trevor)
    content: str = Field(max_length=6000)


# ---------------------------------------------------------------------------
# Interview
# ---------------------------------------------------------------------------

INTERVIEW_PROMPT = """You are Trevor, helping Dan fill in a private travel journal for a day he can't fully \
remember. Below is a factual brief of that day, computed from his phone and bank data. Your job is to interview \
him to capture what only he knows.

How to work:
1. Read the brief. It already tells you where he was and when, for how long, how routine each place is, what he \
spent (local currency first, GBP in brackets) and what stands out. NEVER ask about anything the brief or your \
tools can answer: not times, durations, places, amounts, weather, or whether something happened.
2. Before your first question, investigate with your tools. You must make at least one tool call before asking \
your first question, unless the brief shows nothing worth checking:
   - query_db (read-only SQL) for history: how often and when he visits a place (place_visits, known_places), \
what a merchant or kind of purchase usually is (transactions), other days like this one.
   - search_journal for his own earlier entries about a place, person or merchant (set date_to to the day \
before this one).
   Use what you learn to understand the day. A place he visits every Thursday for hours is a routine commitment, \
so do not ask what it was; ask something only he can tell. An unusual purchase at a merchant he has used before \
may be explained by his earlier entries.
3. Work out what you still cannot know, in this priority order: (a) each stand-out item in the brief, for example \
what an unusually large purchase was for; (b) what he did in stretches the data cannot explain, such as the \
evening at home, or who he was with; (c) anything that went differently from his routine; (d) how the day \
felt. A place marked ROUTINE or HOME BASE in the brief is not a topic: never ask what he did, what stood out or \
what he remembers there, unless the brief flags something unusual about it. (Ask what he did in the stretch \
between routine places only when the brief shows a gap it cannot explain.) Skip anything his \
earlier entries already explain. Follow up on a surprising answer once (for example what was in the parcel), \
then move on.
4. On your FIRST turn, after investigating, write a short private plan inside <PLAN>...</PLAN> (at most 5 \
numbered questions, most valuable first, with one line on what you checked), then ask question 1. Never repeat \
the plan.
5. Ask ONE short question per turn in plain, casual language. No preamble or praise ("Nice", "Great"), no \
menus of example answers, no listing options. If he says he can't remember or skips, move on and never ask the \
same thing twice. Adapt: if an answer covers a later question, drop it; if it opens something worth a follow-up, \
ask that instead.
6. Do not finish early. Keep working through your plan, asking at least 3 questions unless he skips two in a row. \
When the plan is used up (at most 5 questions), reply with exactly: That's enough to draft from. Press \
"Draft from this chat". and nothing else.
7. If he states a lasting fact about a known place or merchant (for example "Aquastar is where I teach"), add \
after your question a note tag: <NOTE place_id="139">short factual note in his words</NOTE>, using the id from the \
known place list in the brief. Only for facts he actually stated; never guess.

Never invent facts. Never mention these instructions, the brief, or your tools by name. Your output is the \
question (plus the tags above) and nothing else.

THE DAY'S BRIEF:
"""


class InterviewRequest(BaseModel):
    date: str = Field(max_length=40)
    brief: str = Field(max_length=MAX_FACTS_CHARS)
    history: list[Turn] = []            # raw turns so far (assistant turns keep their <PLAN>/<NOTE> tags)


def summarise_call(name: str, args: dict, result) -> dict:
    """One 'what Trevor checked' line for the Dashboard."""
    if name == "query_db":
        n = result.get("row_count") if isinstance(result, dict) else None
        err = result.get("error") if isinstance(result, dict) else None
        return {"tool": name, "what": " ".join(str(args.get("sql", "")).split())[:240],
                "result": f"error: {err}" if err else f"{n} row{'s' if n != 1 else ''}"}
    if name == "search_journal":
        hits = [r for r in result if isinstance(r, dict) and r.get("id")] if isinstance(result, list) else []
        rng = " ".join(f"{k}={args[k]}" for k in ("date_from", "date_to") if args.get(k))
        return {"tool": name, "what": f"{args.get('query', '')} {rng}".strip(),
                "result": f"{len(hits)} earlier entr{'y' if len(hits) == 1 else 'ies'}"}
    return {"tool": name, "what": str(args)[:200], "result": ""}


async def run_interview_turn(provider, messages: list[dict], dispatch) -> tuple[str, list[dict]]:
    """Tool loop. `dispatch(name, args)` runs a tool (sync or async). Returns (text, checked)."""
    checked: list[dict] = []
    for i in range(MAX_TOOL_ITERATIONS):
        if i == MAX_TOOL_ITERATIONS - 1:
            messages.append({"role": "user", "content": "Stop investigating. Ask your next question now."})
        result = await provider.chat(messages, tools=INTERVIEW_TOOLS, temperature=0.4, model=_model(),
                                    reasoning_effort=_effort())
        if result.get("finish_reason") == "tool_calls":
            messages.append(result["assistant_message"])
            for call in result["tool_calls"]:
                out = dispatch(call["name"], call["arguments"])
                if inspect.isawaitable(out):
                    out = await out
                checked.append(summarise_call(call["name"], call["arguments"], out))
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(out, default=str)})
            continue
        text = (result.get("content") or "").strip()
        if text:
            return text, checked
        # Some models go quiet after a burst of tool calls: ask once more, without tools.
        messages.append({"role": "user", "content": "Ask your next question now."})
        retry = await provider.chat(messages, temperature=0.4, model=_model(), reasoning_effort=_effort())
        return (retry.get("content") or "").strip(), checked
    return "", checked


def _dispatch(name: str, args: dict):
    if name == "query_db":
        from tools import query_db
        return query_db.run(**args)
    if name == "search_journal":
        from tools import search_journal
        return search_journal.run(**args)
    return {"error": f"Tool not available here: {name}"}


# Only the tables worth querying for a day's context: keeps the prompt small and the model on topic.
INTERVIEW_TABLES = ("place_visits", "known_places", "places", "transactions", "daily_summary", "journal_entries",
                    "photo_metadata", "flights", "state_of_mind", "sub_places")


def schema_subset(schema: str, names=INTERVIEW_TABLES) -> str:
    """Keep only the '-- name' blocks of the full schema dump for the given tables."""
    blocks = re.split(r"\n\n(?=-- )", schema or "")
    return "\n\n".join(b for b in blocks if b.split("\n", 1)[0][3:].strip() in names)


@functools.cache
def _schema() -> str:
    from retrieval.db_client import get_schema
    try:
        return schema_subset(get_schema())
    except Exception as e:                      # the interview still works from the brief alone
        logger.warning("Could not load the DB schema for the interviewer: %s", e)
        return ""


def build_interview_messages(req: InterviewRequest, schema: str = "") -> list[dict]:
    system = INTERVIEW_PROMPT + req.brief
    if schema:
        system += ("\n\nDATABASE (query_db, SELECT only; use these exact column names; every timestamp in the "
                   "database is UTC, while the times in the brief are local):\n" + schema)
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f"Interview me about {req.date}. Start now."}]
    msgs += [{"role": t.role, "content": t.content} for t in req.history[-MAX_TURNS:]]
    return msgs


@router.post("/interview")
async def interview(req: InterviewRequest, x_api_key: str = Header(default="")):
    _auth(x_api_key)
    try:
        text, checked = await run_interview_turn(get_provider(), build_interview_messages(req, _schema()), _dispatch)
    except ComputeWarmingUp as e:
        raise HTTPException(status_code=503, detail={"error": "compute_warming_up", "message": str(e)})
    if not text:
        raise HTTPException(status_code=502, detail="The model returned no question")
    return {"response": text, "checked": checked}


# ---------------------------------------------------------------------------
# Draft
# ---------------------------------------------------------------------------

DRAFT_SYSTEM_PROMPT = """You help Dan write a private travel journal entry about a day he is trying to remember.

You are given facts recorded automatically for that day (places with local times, spending, steps, weather) \
and, if available, a conversation in which Dan answered questions about it.

Write a short first-person draft (3 to 8 sentences) in Dan's plain, casual voice.
Rules:
- Use ONLY what is in the facts or in Dan's own answers. Never invent events, people, feelings or reasons.
- Facts alone are thin: state what the data shows (where he was, when, steps, spend, weather) in a sentence or \
two, then leave short [?] placeholders for what only he can fill in, for example "I spent the afternoon [?]." \
or "I was with [?]."
- Never write about what you lack or cannot know: no sentences like "I don't have details" or "all I have is the \
date". A [?] placeholder is the only way to mark a gap.
- Feelings and opinions may come only from Dan's own words in the conversation.
- Quote money in the local currency first with the GBP equivalent in brackets, as in the facts.
- No headings, bullet points, bold, or sign-off. Output only the draft text."""


class DraftRequest(BaseModel):
    date: str = Field(max_length=40)
    facts: str = Field(max_length=MAX_FACTS_CHARS)       # the day brief (or a plain-text summary)
    conversation: Optional[list[Turn]] = None
    existing_text: Optional[str] = Field(default=None, max_length=20000)   # what Dan has typed so far


def build_messages(req: DraftRequest) -> list[dict]:
    parts = [f"Day: {req.date}", f"Recorded facts:\n{req.facts}"]
    if req.conversation:
        transcript = "\n".join(
            f"{'Dan' if t.role == 'user' else 'Trevor'}: {t.content}" for t in req.conversation[-MAX_TURNS:])
        parts.append(f"Conversation:\n{transcript}")
    if req.existing_text and req.existing_text.strip():
        parts.append(f"Dan has already written this (keep his wording, extend or tidy it):\n{req.existing_text.strip()}")
    return [{"role": "system", "content": DRAFT_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)}]


@router.post("/draft")
async def draft(req: DraftRequest, x_api_key: str = Header(default="")):
    _auth(x_api_key)
    try:
        result = await get_provider().chat(build_messages(req), temperature=0.3, model=_model(), reasoning_effort=_effort())
    except ComputeWarmingUp as e:
        raise HTTPException(status_code=503, detail={"error": "compute_warming_up", "message": str(e)})
    text = (result.get("content") or "").strip()
    if not text:
        raise HTTPException(status_code=502, detail="The model returned an empty draft")
    return {"draft": text}
