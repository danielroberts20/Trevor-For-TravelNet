"""Remediation 3.1: Trevor's API key is compared in constant time and fails closed when unset."""
from pathlib import Path
from unittest.mock import patch

from api import auth_key

APP = Path(__file__).resolve().parents[1] / "app"


def test_right_key_only():
    with patch.object(auth_key.settings, "trevor_api_key", "k-secret"):
        assert auth_key.key_ok("k-secret") is True
        assert auth_key.key_ok("k-secreT") is False and auth_key.key_ok("") is False and auth_key.key_ok(None) is False


def test_an_empty_configured_key_refuses_everything():
    with patch.object(auth_key.settings, "trevor_api_key", ""):
        assert auth_key.key_ok("") is False and auth_key.key_ok(None) is False


def test_no_route_compares_the_key_with_not_equal():
    for p in (APP / "api").glob("*.py"):
        src = p.read_text()
        assert "x_api_key != settings.trevor_api_key" not in src, p.name
        if "x_api_key" in src:
            assert "key_ok(x_api_key, settings.trevor_api_key)" in src, p.name


def test_a_route_modules_own_settings_are_used():
    assert auth_key.key_ok("a", "a") is True and auth_key.key_ok("a", "b") is False and auth_key.key_ok("", "") is False
