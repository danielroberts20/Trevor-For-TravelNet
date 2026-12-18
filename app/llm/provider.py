"""
LLM provider abstraction.

All LLM calls go through get_provider(), which returns the correct
backend based on LLM_PROVIDER env var. Swap providers without touching
any other part of the codebase.

Decision log: Provider is configurable from day one to avoid lock-in.
Ollama (local) is used during development; OpenAI/Anthropic for production
or when model quality matters for a demo.
"""

from config import settings
from llm.ollama import OllamaProvider
from llm.openai import OpenAIProvider
from llm.anthropic import AnthropicProvider


def get_provider():
    """Return the configured LLM provider instance."""
    match settings.llm_provider:
        case "ollama":
            return OllamaProvider()
        case "openai":
            return OpenAIProvider()
        case "anthropic":
            return AnthropicProvider()
        case _:
            raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")


def anthropic_available() -> bool:
    """A real API key is configured (empty and placeholder values do not count)."""
    return settings.anthropic_api_key.startswith("sk-ant-")


def get_provider_for(data_class: str = "personal"):
    """The provider for one task. Personal data always goes to the default provider (OpenAI in production). Only
    non-personal work (docs, operations triage) may use Anthropic, and only when an API key is configured."""
    if data_class == "non_personal" and anthropic_available():
        return AnthropicProvider()
    return get_provider()
