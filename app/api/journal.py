"""
/journal endpoints.

POST /journal/draft turns a day's recorded facts (and, optionally, an interview
conversation with the user) into a first-person journal draft for the user to
edit. The draft is never saved here: TravelNet stores it only after the user
confirms it, as a retro entry marked source "drafted".
"""
import logging
from typing import Optional

from fastapi import APIRouter, Header, HTTPException  # type: ignore
from pydantic import BaseModel, Field  # type: ignore

from config import settings
from llm.ollama import ComputeWarmingUp
from llm.provider import get_provider

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_FACTS_CHARS = 12000
MAX_TURNS = 40

DRAFT_SYSTEM_PROMPT = """You help Dan write a private travel journal entry about a day he is trying to remember.

You are given facts recorded automatically for that day (places, steps, spending, weather, photos) and, if \
available, a conversation in which Dan answered questions about it.

Write a short first-person draft (3 to 8 sentences) in Dan's plain, casual voice.
Rules:
- Use ONLY what is in the facts or in Dan's own answers. Never invent events, people, feelings or reasons.
- Facts alone are thin: state what the data shows (where he was, steps, spend, weather) in a sentence or two, \
then leave short [?] placeholders for what only he can fill in, for example "I spent the afternoon [?]." \
or "I was with [?]."
- Never write about what you lack or cannot know: no sentences like "I don't have details" or "all I have is the \
date". A [?] placeholder is the only way to mark a gap.
- Feelings and opinions may come only from Dan's own words in the conversation.
- No headings, bullet points, bold, or sign-off. Output only the draft text."""


class Turn(BaseModel):
    role: str   # "user" (Dan) | "assistant" (Trevor)
    content: str = Field(max_length=4000)


class DraftRequest(BaseModel):
    date: str = Field(max_length=40)
    facts: str = Field(max_length=MAX_FACTS_CHARS)       # plain-text summary of the day, built by the dashboard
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
    if x_api_key != settings.trevor_api_key:
        raise HTTPException(status_code=401, detail="Unauthorised")
    try:
        result = await get_provider().chat(build_messages(req), temperature=0.3)
    except ComputeWarmingUp as e:
        raise HTTPException(status_code=503, detail={"error": "compute_warming_up", "message": str(e)})
    text = (result.get("content") or "").strip()
    if not text:
        raise HTTPException(status_code=502, detail="The model returned an empty draft")
    return {"draft": text}
