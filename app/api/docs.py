"""
POST /help/ask: answer a question from the PUBLIC documentation only (the Dashboard's "Ask the docs" help box).

Deliberately narrow: the only tool is search_docs. No database, journal, photo or chart tools, no schema in the
prompt, no conversation history beyond what the client sends, so this route can never surface the owner's personal
data. Returns the answer and the pages it drew on (title and link on the public docs site).
"""

import json
import logging

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from config import settings
from api.auth_key import key_ok
from tools.search_docs import TOOL_DEFINITION as SEARCH_DOCS_TOOL

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_TOOL_ITERATIONS = 3
DOCS_TOOLS = [SEARCH_DOCS_TOOL]

SYSTEM_PROMPT = (
    "You answer questions about how the TravelNet system works (TravelNet, its Dashboard, the assistant Trevor and the "
    "Watchdog), using only its public documentation, which you search with search_docs. You have no access to the "
    "owner's data, so do not answer questions about it; say the help box only covers how the system works. Search "
    "before answering. Answer briefly and plainly. Cite the pages you used as markdown links with their url. If the "
    "docs do not cover the question, say so rather than guessing. If a page's last_verified date is old, mention it."
)


class AskMessage(BaseModel):
    role: str
    content: str = Field(max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[AskMessage] = Field(default_factory=list, max_length=10)


class Source(BaseModel):
    title: str
    url: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


def _sources(results) -> list[dict]:
    out = []
    for r in results if isinstance(results, list) else []:
        if isinstance(r, dict) and r.get("url") and r.get("title"):
            out.append({"title": r["title"], "url": r["url"]})
    return out


PRE_SEARCH_RESULTS = 5


async def pre_search(messages: list[dict], question: str) -> list[dict]:
    """Search with the user's exact question before the model's first turn, recorded as if the model had called
    search_docs itself. The model picks its own search words and can miss sections that match the question as asked
    (seen on 2026-12-05); it still searches further if it needs to. Returns the sources found."""
    from tools import search_docs
    results = await search_docs.run(question, n_results=PRE_SEARCH_RESULTS)
    call = {"id": "pre_search", "type": "function",
            "function": {"name": "search_docs", "arguments": json.dumps({"query": question, "n_results": PRE_SEARCH_RESULTS})}}
    messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
    messages.append({"role": "tool", "tool_call_id": "pre_search", "content": json.dumps(results)})
    return _sources(results)


async def run_docs_turn(provider, messages: list[dict], sources: list[dict] | None = None) -> tuple[str, list[dict]]:
    """Tool loop restricted to search_docs. Returns (answer, sources seen)."""
    from tools import search_docs
    sources = list(sources or [])
    for i in range(MAX_TOOL_ITERATIONS):
        if i == MAX_TOOL_ITERATIONS - 1:
            messages.append({"role": "user", "content": "Please answer now with what you found."})
        result = await provider.chat(messages, tools=DOCS_TOOLS, temperature=0.2)
        if result.get("finish_reason") != "tool_calls":
            return (result.get("content") or "").strip(), sources
        messages.append(result["assistant_message"])
        for call in result["tool_calls"]:
            if call["name"] != "search_docs":           # the model can only be offered this one tool
                content = {"error": f"Tool not available here: {call['name']}"}
            else:
                args = {k: v for k, v in (call.get("arguments") or {}).items() if k in ("query", "n_results", "service")}
                content = await search_docs.run(**args)
                sources += [s for s in _sources(content) if s not in sources]
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(content)})
    return "I couldn't find an answer in the documentation.", sources


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest, x_api_key: str = Header(default="")):
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    from llm.provider import get_provider
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m.role, "content": m.content} for m in request.history if m.role in ("user", "assistant")]
    messages.append({"role": "user", "content": request.question})
    found = await pre_search(messages, request.question)
    answer, sources = await run_docs_turn(get_provider(), messages, found)
    return AskResponse(answer=answer or "I couldn't find an answer in the documentation.", sources=sources)


__all__ = ["router", "run_docs_turn", "pre_search", "DOCS_TOOLS"]
