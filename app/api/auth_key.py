"""
The shared API-key check for Trevor's routes (remediation 3.1, 2026-12-06).

Constant-time comparison (no timing leak from `!=`), and fail closed: an empty TREVOR_API_KEY refuses every request
instead of accepting an empty header.
"""
import hmac

from config import settings


def key_ok(given: str | None, expected: str | None = None) -> bool:
    """`expected` is the route module's own settings.trevor_api_key (so tests that replace a module's settings work);
    without it, the shared settings are used."""
    expected = (settings.trevor_api_key if expected is None else expected) or ""
    return bool(expected) and hmac.compare_digest((given or "").encode(), expected.encode())
