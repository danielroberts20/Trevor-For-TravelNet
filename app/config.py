"""
Central configuration. All environment variables are read here.
Other modules import `settings` from this file rather than reading os.environ directly.
"""

from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # LLM provider selection
    llm_provider: str = Field(alias="LLM_PROVIDER")  # "ollama" | "openai" | "anthropic"

    # Ollama
    ollama_base_url: str = Field(alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(alias="OLLAMA_MODEL")
    ollama_embed_model: str = Field(alias="OLLAMA_EMBED_MODEL")

    # OpenAI
    openai_api_key: str = Field(alias="OPENAI_API_KEY")
    openai_model: str = Field(alias="OPENAI_MODEL")

    # Anthropic
    anthropic_api_key: str = Field(alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(alias="ANTHROPIC_MODEL")

    # Storage paths (inside container)
    db_path: str = Field(alias="DB_PATH")
    # True only for a frozen snapshot that nothing writes to (the post-trip, TravelNet-free deployment). For the live
    # database it must stay False: `immutable` makes SQLite ignore the -wal file, so recent writes are invisible.
    db_immutable: bool = Field(default=False, alias="DB_IMMUTABLE")
    chroma_path: str = Field(alias="CHROMA_PATH")
    # Trevor's own writable database (insights and the cost ledger). Separate from travel.db, which stays read-only here.
    state_path: str = Field(default="/state/trevor.db", alias="STATE_PATH")
    # Read replica of travel.db for BACKGROUND jobs (TravelNet refreshes it daily). Chat reads the live database.
    db_replica_path: str = Field(default="/data/replica/travel_replica.db", alias="DB_REPLICA_PATH")

    # Model for the journal interview and drafts only (empty = use the provider's default model).
    # A larger model than the everyday chat one: interviews need multi-step lookups.
    journal_model: str = Field(default="", alias="JOURNAL_MODEL")
    # Some newer models reject function tools unless this is "none" (chat-completions API). Empty = not sent.
    journal_reasoning_effort: str = Field(default="", alias="JOURNAL_REASONING_EFFORT")

    # TravelNet API (same Docker network — use service name, not Tailscale hostname). Trevor authenticates to TravelNet
    # with its own TREVOR_API_KEY (below), the secret TravelNet already sends to Trevor; TravelNet accepts it only on the
    # routes Trevor calls (journal import, PC wake and shutdown). TRAVELNET_API_KEY, the old shared upload token, is no
    # longer read (plan: docs plans/NARROW_TOKENS.md).
    travelnet_url: str = Field(alias="TRAVELNET_URL")
 
    # Compute node SSH (used by Trevor for polling PC state only)
    compute_host: str = Field(alias="COMPUTE_HOST")
    compute_port: int = Field(alias="COMPUTE_PORT")
    compute_username: str = Field(alias="COMPUTE_USERNAME")
    # Prefer a key (COMPUTE_SSH_KEY_PATH); the password is only a fallback while migrating.
    compute_password: Optional[str] = Field(default=None, alias="COMPUTE_PASSWORD")
    compute_ssh_key_path: Optional[str] = Field(default=None, alias="COMPUTE_SSH_KEY_PATH")
    # known_hosts file (from `ssh-keyscan -p PORT HOST`): unknown or changed host keys are then refused.
    compute_known_hosts_path: Optional[str] = Field(default=None, alias="COMPUTE_KNOWN_HOSTS_PATH")
 
    # Seconds of chat inactivity before the PC is automatically shut down
    compute_inactivity_timeout: int = Field(alias="COMPUTE_INACTIVITY_TIMEOUT")

    # API security
    trevor_api_key: str = Field(alias="TREVOR_API_KEY")

    travel_yml_path: Path = Field(alias="TRAVEL_YML_PATH")

    # Trevor's own record of what it sent to the LLM provider (counts only; see app/audit.py). In the /state volume,
    # Trevor's own writable database folder.
    audit_db_path: str = Field(default="/state/trevor_audit.sqlite", alias="AUDIT_DB_PATH")

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
