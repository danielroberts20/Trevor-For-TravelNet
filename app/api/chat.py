"""
/chat endpoint.

Accepts a user message and the current conversation history.
Returns the assistant's response and the updated history.
State is managed client-side; this endpoint is stateless.

If the Ollama provider is selected and the PC is offline, returns 503
with a warming-up message. The client should display this and retry.

TODO (frontend / SSE): When a frontend is built, replace the 503 with an
SSE stream. Catch ComputeWarmingUp here, switch to StreamingResponse, and
emit status events while polling compute.manager.is_pc_active(), then
stream the LLM response once online. See app/llm/ollama.py for the TODO.
"""

import inspect
import logging

from llm.ollama import ComputeWarmingUp
from llm.provider import get_provider
from fastapi import APIRouter, HTTPException, Header, Request #type: ignore
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel #type: ignore
from datetime import date
import json
from config import settings
import audit
from api.auth_key import key_ok
from compute.manager import record_chat
from tools.search_journal import TOOL_DEFINITION as SEARCH_JOURNAL_TOOL
from tools.query_db import TOOL_DEFINITION as QUERY_DB_TOOL
from api.steps import summarise_call, sources_from, add_sources
from tools.create_figure import TOOL_DEFINITION as CREATE_FIGURE_TOOL
from tools.search_docs import TOOL_DEFINITION as SEARCH_DOCS_TOOL
from tools.search_photos import TOOL_DEFINITION as SEARCH_PHOTOS_TOOL
from prompt import SYSTEM_PROMPT_BASE, SCHEMA_BLOCK_TEMPLATE
from api.prompt_handling import parse_travel_yml

logger = logging.getLogger(__name__)

router = APIRouter()


TOOLS = [SEARCH_JOURNAL_TOOL, QUERY_DB_TOOL, CREATE_FIGURE_TOOL, SEARCH_DOCS_TOOL, SEARCH_PHOTOS_TOOL]


def _build_system_prompt(db_schema: str) -> str:
    """
    Build the system prompt, injecting the DB schema if available.
    If the schema failed to load at startup, the schema block is omitted
    and the LLM will indicate it cannot query structured data.
    """
    today = date.today().isoformat()
    date_line = f"Today's date: {today}.\n"

    if db_schema:
        schema_block = SCHEMA_BLOCK_TEMPLATE.format(schema=db_schema)
    else:
        schema_block = "(Database schema unavailable — structured queries are disabled.)"
    
    travel_yml = parse_travel_yml()

    return SYSTEM_PROMPT_BASE.format(date_line=date_line, schema_block=schema_block, travel_yml=travel_yml)


class Message(BaseModel):
    role: str   # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[Message] = []
    reasoning_freedom: int = 5  # 0–10 slider; see Reasoning Freedom spec


class ChatResponse(BaseModel):
    response: str
    history: list[Message]
    # How Trevor answered (for the Dashboard; older clients ignore them): one line per tool call, the journal
    # entries, photos and doc sections its searches returned, and the charts create_figure made.
    steps: list[dict] = []
    sources: list[dict] = []
    figures: list[dict] = []
    # Model name and token counts for this turn (counts only), so the evaluation can price each question.
    usage: dict = {}

def _add_usage(total: dict, result: dict) -> None:
    """Add one model call's token counts to the turn's total."""
    usage = result.get("usage")
    if not usage:
        return
    total["model"] = result.get("model") or total.get("model", "")
    total["llm_calls"] = total.get("llm_calls", 0) + 1
    for k in ("input_tokens", "cached_input_tokens", "output_tokens"):
        total[k] = total.get(k, 0) + int(usage.get(k, 0))


def _build_messages(request: ChatRequest, db_schema: str) -> list[dict]:
    """
    Assemble the full message list in OpenAI format:
      [system, ...history, current user message]
 
    TODO: map reasoning_freedom to temperature and extend system prompt accordingly.
    """
    system_prompt = _build_system_prompt(db_schema)
    messages = [{"role": "system", "content": system_prompt}]
    for m in request.history:
        messages.append({"role": m.role, "content": m.content})
    messages.append({"role": "user", "content": request.message})
    return messages

MAX_TOOL_ITERATIONS = 5

async def _run_turn(messages: list[dict], provider, temperature: float, work: dict | None = None) -> str:
    """The tool loop. Returns the reply text. If `work` is given, it is filled with steps, sources, figures and usage."""
    if work is not None:
        work.setdefault("steps", []); work.setdefault("sources", []); work.setdefault("figures", []); work.setdefault("usage", {})
    for i in range(MAX_TOOL_ITERATIONS):
        is_last = i == MAX_TOOL_ITERATIONS - 1

        if is_last:
            messages.append({
                "role": "user",
                "content": (
                    "Please stop calling tools and give your best answer "
                    "using the information you have already retrieved."
                ),
            })

        result = await provider.chat(messages, tools=TOOLS, temperature=temperature)
        finish_reason = result.get("finish_reason")
        if work is not None:
            _add_usage(work["usage"], result)
        # Sizes and tool names only: replies and tool arguments hold the owner's private data.
        logger.info("Chat step %d: finish=%s, tools=%s, %d characters", i + 1, finish_reason,
                    [c.get("name") for c in result.get("tool_calls") or []], len(result.get("content") or ""))

        if finish_reason == "stop":
            return result["content"]

        if finish_reason == "tool_calls":
            messages.append(result["assistant_message"])
            for tool_call in result["tool_calls"]:
                # Tools do blocking work (SQLite, embeddings): keep it off the event loop so one slow call cannot freeze every request.
                tool_result = await run_in_threadpool(_dispatch_tool, tool_call)
                if inspect.isawaitable(tool_result):    # search_journal / search_docs / search_photos are async
                    tool_result = await tool_result
                if work is not None:
                    work["steps"].append(summarise_call(tool_call["name"], tool_call["arguments"], tool_result))
                    add_sources(work["sources"], sources_from(tool_call["name"], tool_result))
                # A chart goes to the client; the model only hears that it is ready.
                if isinstance(tool_result, dict) and isinstance(tool_result.get("figure"), dict):
                    if work is not None:
                        work["figures"].append(tool_result["figure"])
                    tool_result = {k: v for k, v in tool_result.items() if k != "figure"}
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(tool_result, default=str),
                })
            continue

        logger.warning("Unexpected finish_reason: %s", finish_reason)
        return result.get("content", "")

    logger.warning("Tool-calling loop exhausted MAX_TOOL_ITERATIONS without stop")
    return "I wasn't able to complete that request."


def _dispatch_tool(tool_call: dict) -> dict:
    name = tool_call["name"]
    args = tool_call["arguments"]  # already parsed from JSON by provider
    audit.note_tool(name)

    if name == "query_db":
        from tools import query_db
        return query_db.run(**args)
    if name == "search_journal":
        from tools import search_journal
        return search_journal.run(**args)
    if name == "create_figure":
        from tools import create_figure
        return create_figure.run(**args)
    if name == "search_docs":
        from tools import search_docs
        return search_docs.run(**args)
    if name == "search_photos":
        from tools import search_photos
        return search_photos.run(**args)

    return {"error": f"Unknown tool: {name}"}

@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    raw_request: Request,
    x_api_key: str = Header(default=""),
):
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
 
    try:
        db_schema = getattr(raw_request.app.state, "db_schema", "")
        messages = _build_messages(request, db_schema)
        provider = get_provider()
        work: dict = {}
        response_text = await _run_turn(messages, provider, temperature=request.reasoning_freedom / 10, work=work)
        logger.info("Chat reply: %d characters, %d tool calls, %d charts",
                    len(response_text or ""), len(work["steps"]), len(work["figures"]))
 
        record_chat()
 
        updated_history = list(request.history) + [
            Message(role="user", content=request.message),
            Message(role="assistant", content=response_text),
        ]
        
        return ChatResponse(response=response_text, history=updated_history,
                            steps=work["steps"], sources=work["sources"], figures=work["figures"],
                            usage=work["usage"])
 
    except ComputeWarmingUp as e:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "compute_warming_up",
                "message": str(e),
            },
        )