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
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field  # type: ignore

from config import settings
import audit
from api.auth_key import key_ok
from api.steps import summarise_call  # noqa: F401  (shared with /chat; tests use journal.summarise_call)
from llm.ollama import ComputeWarmingUp
from llm.provider import get_provider
from tools.query_db import TOOL_DEFINITION as QUERY_DB_TOOL
from tools.search_journal import TOOL_DEFINITION as SEARCH_JOURNAL_TOOL
from tools.search_photos import TOOL_DEFINITION as SEARCH_PHOTOS_TOOL

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_FACTS_CHARS = 12000
MAX_TURNS = 40
MAX_TOOL_ITERATIONS = 6
INTERVIEW_TOOLS = [QUERY_DB_TOOL, SEARCH_JOURNAL_TOOL, SEARCH_PHOTOS_TOOL]


def _model() -> Optional[str]:
    return settings.journal_model or None


def _effort() -> Optional[str]:
    return settings.journal_reasoning_effort or None


def _auth(x_api_key: str) -> None:
    if not key_ok(x_api_key, settings.trevor_api_key):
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
what a merchant or kind of purchase usually is (transactions), other days like this one. Spend lines in the \
brief carry the bank's own detail (payee, reference, place) in brackets; read it, and query transactions for \
anything more, before asking what a purchase was for.
   - search_journal for his own earlier entries about a place, person or merchant (set date_to to the day \
before this one).
   - search_photos for what his photos that day show (set date_from and date_to to the day): where he went, \
what he did and ate. Do not ask about anything a photo description already answers.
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
When the plan is used up (at most 5 questions), reply with exactly: That's enough to draft from. and nothing \
else (the app starts the draft automatically).
7. If he states a lasting fact about a known place or merchant (for example "Aquastar is where I teach"), add \
after your question a note tag: <NOTE place_id="139">short factual note in his words</NOTE>, using the id from the \
known place list in the brief. Only for facts he actually stated; never guess.

8. Steps and walking distance count walking only. NEVER read low steps or distance as being inactive, resting \
or "barely moving": a day on a bus, train or plane has few steps and was not a quiet day. When the brief shows a \
Travel section or a travel day, ask about the journey itself (what it was like, who he travelled with, what he did \
on the way), never why he moved little.

Never invent facts. Never mention these instructions, the brief, or your tools by name. Your output is the \
question (plus the tags above) and nothing else.

THE DAY'S BRIEF:
"""


class InterviewRequest(BaseModel):
    date: str = Field(max_length=40)
    brief: str = Field(max_length=MAX_FACTS_CHARS)
    history: list[Turn] = []            # raw turns so far (assistant turns keep their <PLAN>/<NOTE> tags)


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
                out = await run_in_threadpool(dispatch, call["name"], call["arguments"])   # blocking tools stay off the event loop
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
    audit.note_tool(name)
    if name == "query_db":
        from tools import query_db
        return query_db.run(**args)
    if name == "search_journal":
        from tools import search_journal
        return search_journal.run(**args)
    if name == "search_photos":
        from tools import search_photos
        return search_photos.run(**args)
    return {"error": f"Tool not available here: {name}"}


# Only the tables worth querying for a day's context: keeps the prompt small and the model on topic.
INTERVIEW_TABLES = ("place_visits", "known_places", "places", "transactions", "daily_summary", "journal_visible",
                    "photos_visible", "flights", "state_of_mind", "sub_places")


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

# What every style shares.
DRAFT_BASE = """You help Dan write a private travel journal entry about a day he is trying to remember.

You are given facts recorded automatically for that day and, if available, a conversation in which Dan \
answered questions about it. Draft the entry in his voice, as if he had written it himself.

Rules for every style:
- Use ONLY what is in the facts or in Dan's own answers. Never invent events, people, feelings or reasons.
- Earlier journal entries and notes on places ("note: ...") in the facts are background only: use a place's \
name, but never state what he did there today (for example "taught") unless Dan said so in the conversation.
- Never end on a feeling or reflection unless Dan gave one in the conversation. If he did not say how it felt, \
do not write how it felt.
- Do not turn data into claims about what he did or felt: long sleep does not mean he "slept in", a long stay \
is not "relaxing", a big purchase is not "expensive for him" unless he said so. Low steps do not mean he did \
little: steps count walking only, and a day of travel has few of them.
- Stay faithful to his answers: reuse his own words and phrases from the conversation almost as he said them, \
joined with the lightest glue. Do not turn them into reported speech ("the highlight of X was...").
- Numbers: leave out steps, distance, sleep hours, weather and clock times unless Dan said them or the facts \
flag them as unusual. Money: write it the way he would say it in the local currency ("$55", "about $6"), drop \
the cents unless tiny, and never convert to GBP.
- Never write about what you lack or cannot know: no "I don't have details", "all I have is the date" and no \
[?] placeholders. If a few important things only he can fill in are missing (who he was with, what he did in \
the evening), add ONE final line, exactly in this form and nothing after it: \
STILL TO FILL IN: first thing; second thing  (at most 3 short items). Leave the line out if nothing matters.
- Tell it in the order the day happened (morning to night) and put how it felt last, not in the order the \
questions were asked.
- Length: as long as his answers justify, usually 2 to 6 sentences; a thin day gets 1 to 3. Never pad.
- Avoid stock phrasing: "I was based at", "a quick trip to", "I spent A$X at Y to do Z", "the highlight of", \
"I ended up", "a couple of hours", "later in the day".
- Feelings and opinions only from Dan's own words. No headings, bullet points, bold, or sign-off.
- Output only the draft (plus the one optional STILL TO FILL IN line)."""

STYLES = {
    "voice": """Style: Dan's own voice. He writes in all lowercase, including sentence openings and names, in long \
run-on sentences joined with commas, "and" and "then", often dropping the subject ("went to the post shop, got \
...") and rarely saying "i". He lists concrete specifics (brands, amounts, what was eaten, who was there), is \
blunt and a bit deadpan, never explains or summarises his feelings, and swears mildly only where his own words did. \
Write like that, but keep a capital wherever Dan typed one on purpose in his answers (a nickname or initial, an \
acronym like OH or LITs, a name): copy those words exactly as he wrote them.""",
    "notes": """Style: shorthand notes. Terse lowercase fragments separated by full stops, no filler and no full \
sentences, only the key facts and what he said. Keep a capital wherever Dan typed one on purpose (a nickname or \
initial, an acronym like OH, a name): copy those words exactly as he wrote them.""",
    "prose": """Style: short clean prose. Plain, tidy first-person sentences with normal capitalisation, natural and \
unforced, with no flourish.""",
}
DEFAULT_STYLE = "voice"
MAX_RULES = 12
GAPS_RE = re.compile(r"^\s*STILL TO FILL IN:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def draft_system_prompt(style: str = DEFAULT_STYLE, rules: Optional[list[str]] = None) -> str:
    parts = [DRAFT_BASE, STYLES.get(style, STYLES[DEFAULT_STYLE])]
    if rules:
        parts.append("Dan's learned corrections (from drafts he edited before saving; follow them):\n"
                     + "\n".join(f"- {r}" for r in rules[:MAX_RULES]))
    return "\n\n".join(parts)


_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:['\u2019][A-Za-z]+)*")


def deliberate_capitals(texts: list[str]) -> dict[str, str]:
    """Words Dan capitalised on purpose in his own text, as {lowercase: his spelling}.

    A capital counts when it is not just a sentence opening: a capital inside a sentence (a nickname, an initial,
    a name), or two or more capitals anywhere (OH, LITs). A lone capital that opens a sentence is ordinary grammar
    and does not count, nor does a word he also wrote in lowercase (then it is not a deliberate choice)."""
    found: dict[str, set[str]] = {}
    lower: set[str] = set()
    for text in texts:
        for m in _WORD.finditer(text):
            w = re.split(r"['’]", m.group(0))[0]          # "T's" is the word T
            key = w.casefold()
            before = text[:m.start()].rstrip(" \t\"'(\u201c")
            opening = not before or before[-1] in ".!?\n"
            capitals = sum(c.isupper() for c in w)
            if w == "I" or (w.isupper() and len(w) == 1 and opening):
                continue
            if capitals >= 2 or (capitals == 1 and not opening and w[0].isupper()):
                found.setdefault(key, set()).add(w)
            elif capitals == 0:
                lower.add(key)
    return {k: next(iter(v)) for k, v in found.items() if len(v) == 1 and k not in lower}


def restore_capitals(draft: str, texts: list[str]) -> str:
    """Put back the capitals Dan typed on purpose that a lowercase-style draft lost. Only whole lowercase words of
    the draft are changed, and only to the spelling Dan used; nothing else in the draft is touched."""
    wanted = deliberate_capitals(texts)
    if not wanted:
        return draft

    def fix(m: re.Match) -> str:
        whole = m.group(0)
        w, tail = re.match(r"([A-Za-z0-9]+)(.*)", whole).groups()      # "t's" is the word t plus "'s"
        return wanted[w.casefold()] + tail if w == w.lower() and w.casefold() in wanted else whole

    return _WORD.sub(fix, draft)


def split_gaps(text: str) -> tuple[str, list[str]]:
    """Separate the trailing 'STILL TO FILL IN: a; b' line from the draft."""
    m = None
    for m in GAPS_RE.finditer(text):
        pass
    if not m:
        return text.strip(), []
    gaps = [g.strip(" .") for g in re.split(r"[;·]", m.group(1)) if g.strip(" .")][:4]
    return (text[:m.start()] + text[m.end():]).strip(), gaps


class DraftRequest(BaseModel):
    date: str = Field(max_length=40)
    facts: str = Field(max_length=MAX_FACTS_CHARS)       # the day brief (or a plain-text summary)
    conversation: Optional[list[Turn]] = None
    existing_text: Optional[str] = Field(default=None, max_length=20000)   # what Dan has typed so far
    style: str = Field(default=DEFAULT_STYLE, max_length=20)
    style_rules: list[str] = Field(default_factory=list, max_length=MAX_RULES)   # learned from his edits


def build_messages(req: DraftRequest) -> list[dict]:
    parts = [f"Day: {req.date}", f"Recorded facts:\n{req.facts}"]
    if req.conversation:
        transcript = "\n".join(
            f"{'Dan' if t.role == 'user' else 'Trevor'}: {t.content}" for t in req.conversation[-MAX_TURNS:])
        parts.append(f"Conversation:\n{transcript}")
    if req.existing_text and req.existing_text.strip():
        parts.append(f"Dan has already written this (keep his wording, extend or tidy it):\n{req.existing_text.strip()}")
    return [{"role": "system", "content": draft_system_prompt(req.style, req.style_rules)},
            {"role": "user", "content": "\n\n".join(parts)}]


@router.post("/draft")
async def draft(req: DraftRequest, x_api_key: str = Header(default="")):
    _auth(x_api_key)
    try:
        result = await get_provider().chat(build_messages(req), temperature=0.3, model=_model(), reasoning_effort=_effort())
    except ComputeWarmingUp as e:
        raise HTTPException(status_code=503, detail={"error": "compute_warming_up", "message": str(e)})
    text, gaps = split_gaps((result.get("content") or "").strip())
    if not text:
        raise HTTPException(status_code=502, detail="The model returned an empty draft")
    own = [t.content for t in (req.conversation or []) if t.role == "user"] + ([req.existing_text] if req.existing_text else [])
    text = restore_capitals(text, own)
    return {"draft": text, "gaps": gaps, "rules_used": len(req.style_rules)}
