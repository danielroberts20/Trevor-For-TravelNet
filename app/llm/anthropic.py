"""
Anthropic provider (non-personal work only).

Uses anthropic.AsyncAnthropic with an API key (ANTHROPIC_API_KEY), never a Claude.ai or Pro login: Anthropic's terms
point products and services at API-key authentication, and a login would also draw on the owner's own usage limits.

PERSONAL DATA STAYS WITH ONE VENDOR (OpenAI). So chat() REFUSES unless the caller declares data_class="non_personal"
(docs, operations triage, anything with no travel, health, finance or journal content). The default is "personal",
which means a misconfigured LLM_PROVIDER=anthropic fails loudly instead of sending personal data to a second vendor.

Messages come in OpenAI format (as everywhere in Trevor) and are translated: system messages become the system
prompt, tool calls become tool_use blocks, tool results become tool_result blocks. The reply is returned in the same
shape the OpenAI provider returns, so the tool loop does not care which vendor answered.
"""
import json

import anthropic as anthropic_lib

from llm.base import BaseLLMProvider
from config import settings

NON_PERSONAL = "non_personal"
DEFAULT_MAX_TOKENS = 2048
_STOP = {"end_turn": "stop", "stop_sequence": "stop", "tool_use": "tool_calls", "max_tokens": "length"}


class PersonalDataRefused(ValueError):
    """Raised when personal data is about to go to Anthropic."""


def to_anthropic_tools(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return None
    out = []
    for t in tools:
        fn = t.get("function", t)
        out.append({"name": fn["name"], "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}}})
    return out


def to_anthropic_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """(system prompt, messages). Consecutive tool results are merged into one user turn, as the API requires."""
    system, out = [], []
    for m in messages:
        role = m.get("role")
        if role == "system":
            system.append(str(m.get("content") or ""))
        elif role == "user":
            out.append({"role": "user", "content": str(m.get("content") or "")})
        elif role == "assistant":
            blocks = []
            if m.get("content"):
                blocks.append({"type": "text", "text": str(m["content"])})
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                args = fn.get("arguments") or "{}"
                blocks.append({"type": "tool_use", "id": tc["id"], "name": fn["name"],
                               "input": json.loads(args) if isinstance(args, str) else args})
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        elif role == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": str(m.get("content") or "")}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return "\n\n".join(s for s in system if s), out


class AnthropicProvider(BaseLLMProvider):

    def _client(self) -> anthropic_lib.AsyncAnthropic:
        return anthropic_lib.AsyncAnthropic(api_key=settings.anthropic_api_key)

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.7,
        model: str | None = None,
        reasoning_effort: str | None = None,
        data_class: str = "personal",
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> dict:
        if data_class != NON_PERSONAL:
            raise PersonalDataRefused("Anthropic is for non-personal work only; personal data stays with OpenAI")
        system, msgs = to_anthropic_messages(messages)
        kwargs = {"model": model or settings.anthropic_model, "max_tokens": max_tokens, "messages": msgs,
                  "temperature": max(0.0, min(1.0, float(temperature)))}      # Anthropic accepts 0 to 1
        if system:
            kwargs["system"] = system
        t = to_anthropic_tools(tools)
        if t:
            kwargs["tools"] = t
        resp = await self._client().messages.create(**kwargs)

        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        tool_calls = [{"id": b.id, "name": b.name, "arguments": dict(b.input or {})}
                      for b in resp.content if getattr(b, "type", "") == "tool_use"]
        assistant = {"role": "assistant", "content": text or None}
        if tool_calls:
            assistant["tool_calls"] = [{"id": c["id"], "type": "function",
                                        "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                       for c in tool_calls]
        return {
            "content": text,
            "tool_calls": tool_calls,
            "finish_reason": _STOP.get(resp.stop_reason, "stop"),
            "assistant_message": assistant,
            "model": resp.model,
            "usage": {"input_tokens": int(resp.usage.input_tokens), "output_tokens": int(resp.usage.output_tokens)},
        }

    async def embed(self, text: str) -> list[float]:
        # Anthropic has no first-party embedding endpoint; embeddings stay with OpenAI (text-embedding-3-small).
        raise NotImplementedError("Anthropic does not provide embeddings; use the OpenAI provider")
