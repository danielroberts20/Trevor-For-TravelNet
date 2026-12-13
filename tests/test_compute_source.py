"""Trevor tells TravelNet it is the one waking or shutting down the PC, so the PC push can name it."""
from unittest.mock import MagicMock, patch

from compute import manager


def _client():
    c = MagicMock()
    c.__enter__.return_value = c
    return c


def test_wake_and_shutdown_name_trevor_as_the_source():
    c = _client()
    with patch.object(manager.httpx, "Client", return_value=c), patch.object(manager.threading, "Thread"):
        manager.wake_pc()
        manager.shutdown_pc()
    urls = [(call.args[0].rsplit("/", 1)[1], call.kwargs["params"]) for call in c.post.call_args_list]
    assert urls == [("wake", {"source": "trevor"}), ("shutdown", {"source": "trevor"})]


def test_trevor_sends_its_own_key_not_the_old_upload_token():
    """TravelNet accepts TREVOR_API_KEY on wake, shutdown and journal import (plan NARROW_TOKENS)."""
    c = _client()
    with patch.object(manager.httpx, "Client", return_value=c), patch.object(manager.threading, "Thread"), \
            patch.object(manager.settings, "trevor_api_key", "trevor-own-key"):
        manager.wake_pc()
        manager.shutdown_pc()
    assert [call.kwargs["headers"] for call in c.post.call_args_list] == [{"Authorization": "Bearer trevor-own-key"}] * 2


def test_journal_import_sends_trevors_own_key():
    import asyncio
    from ingestion.journal import ingest
    client = MagicMock()
    client.__aenter__.return_value = client
    resp = MagicMock()
    resp.json.return_value = {"inserted": 0}

    async def post(*args, **kwargs):
        post.kwargs = kwargs
        return resp
    client.post = post
    with patch.object(ingest.httpx, "AsyncClient", return_value=client), \
            patch.object(ingest.settings, "trevor_api_key", "trevor-own-key"):
        asyncio.run(ingest.send_to_travelnet([]))
    assert post.kwargs["headers"] == {"Authorization": "Bearer trevor-own-key"}
