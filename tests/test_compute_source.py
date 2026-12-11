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
