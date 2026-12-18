"""
Abstract base class for LLM providers.
All providers must implement chat() and embed().
"""

from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):

    @abstractmethod
    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.7,
        model: str | None = None,
        reasoning_effort: str | None = None,
        data_class: str = "personal",
    ) -> dict:
        """
        Send a chat request.

        Args:
            messages: Conversation history in OpenAI message format.
            tools: Optional list of tool definitions (function-calling).
            temperature: Sampling temperature.
            model: Optional model override for this call (providers that cannot switch ignore it).
            reasoning_effort: Optional reasoning setting passed to models that support it.
            data_class: "personal" (default) or "non_personal". Only the Anthropic provider acts on it: it refuses personal data.

        Returns:
            Dict with at minimum:
                "content": str — the assistant's text response
                "tool_calls": list — any tool calls requested (may be empty)
        """
        ...

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        """
        Embed a string and return the vector.
        Used for journal ingestion and query-time retrieval.
        """
        ...
