"""search_journal: filters, reliability labelling, and the chat loop awaiting async tools."""
import asyncio
import json
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

from api.chat import _run_turn
from tools import search_journal as sj


def test_where_filters_overlap_and_exclude_drafts_by_default():
    assert sj.build_where(None, None, True) is None
    assert sj.build_where(None, None, False) == {"provenance": {"$ne": "drafted_from_telemetry"}}
    w = sj.build_where("2026-09-01", "2026-09-30", False)
    assert w == {"$and": [
        {"date_end_ord": {"$gte": date(2026, 9, 1).toordinal()}},   # entry ends on/after the range start
        {"date_ord": {"$lte": date(2026, 9, 30).toordinal()}},      # and starts on/before the range end
        {"provenance": {"$ne": "drafted_from_telemetry"}},
    ]}
    assert sj.build_where("2026-09-01", None, True) == {"date_end_ord": {"$gte": date(2026, 9, 1).toordinal()}}


def test_written_filter_lists_each_day_and_combines_with_the_about_filter():
    assert sj.written_dates(None, None) is None
    assert sj.written_dates("2026-12-06", None) == ["2026-12-06"]           # one bound alone means that day
    assert sj.written_dates("2026-12-07", "2026-12-05") == ["2026-12-05", "2026-12-06", "2026-12-07"]
    assert sj.build_where(None, None, True, "2026-12-06", "2026-12-06") == {"written_date": {"$in": ["2026-12-06"]}}
    w = sj.build_where("2026-10-01", None, False, written_from="2026-12-06")
    assert w == {"$and": [
        {"date_end_ord": {"$gte": date(2026, 10, 1).toordinal()}},
        {"written_date": {"$in": ["2026-12-06"]}},
        {"provenance": {"$ne": "drafted_from_telemetry"}},
    ]}


def test_written_filter_span_is_capped():
    import pytest
    with pytest.raises(ValueError, match="days apart"):
        sj.written_dates("2026-01-01", "2027-06-01")


def test_reliability_wording():
    assert sj.describe_reliability("contemporaneous", None) == "written at the time"
    assert "fairly fresh" in sj.describe_reliability("retro", 2)
    assert "1 day after" in sj.describe_reliability("retro", 1)
    assert "reconstructed from memory" in sj.describe_reliability("retro", 21)
    assert "not Dan's own account" in sj.describe_reliability("drafted_from_telemetry", None)


def _hit(**meta):
    base = {"date": "2026-09-04", "date_end": "2026-09-04", "written_date": "2026-09-04",
            "provenance": "contemporaneous", "valence": 0.5, "valence_source": "healthkit", "town": "Seattle"}
    base.update(meta)
    return {"id": "e1", "text": "Hiked.", "metadata": base, "distance": 0.1}


def test_result_format_carries_id_provenance_and_mood_and_drops_empties():
    r = sj.format_result(_hit())
    assert r["id"] == "e1" and r["reliability"] == "written at the time"
    assert r["valence"] == 0.5 and r["valence_source"] == "healthkit" and "date_end" not in r
    assert "energy" not in r


def test_ranges_and_retro_lag_are_reported():
    r = sj.format_result(_hit(date_end="2026-09-10", provenance="retro", lag_days=30))
    assert r["date_end"] == "2026-09-10" and r["lag_days"] == 30 and "less reliable" in r["reliability"]


def test_entries_indexed_before_provenance_existed_read_as_contemporaneous():
    m = _hit(); del m["metadata"]["provenance"]
    assert sj.format_result(m)["provenance"] == "contemporaneous"


def _run(**kw):
    coll = MagicMock(); coll.count.return_value = 13
    provider = MagicMock(); provider.embed = AsyncMock(return_value=[0.1])
    search = MagicMock(return_value=[_hit()])
    with patch("retrieval.chroma_client.get_collection", return_value=coll), \
         patch("retrieval.chroma_client.search", search), patch("llm.provider.get_provider", return_value=provider):
        out = asyncio.run(sj.run("waterfall", **kw))
    return out, search


def test_run_passes_filters_and_formats():
    out, search = _run(n_results=3, date_from="2026-09-01", date_to="2026-09-30")
    assert out[0]["id"] == "e1"
    assert search.call_args.kwargs["where"]["$and"][0] == {"date_end_ord": {"$gte": date(2026, 9, 1).toordinal()}}
    assert search.call_args.kwargs["n_results"] == 3


def test_run_rejects_bad_dates_and_reports_no_matches():
    out, search = _run(date_from="soon")
    assert "YYYY-MM-DD" in out[0]["text"] and not search.called
    coll = MagicMock(); coll.count.return_value = 5
    provider = MagicMock(); provider.embed = AsyncMock(return_value=[0.1])
    with patch("retrieval.chroma_client.get_collection", return_value=coll), \
         patch("retrieval.chroma_client.search", return_value=[]), patch("llm.provider.get_provider", return_value=provider):
        assert "No journal entries matched" in asyncio.run(sj.run("x"))[0]["text"]


def test_run_filters_by_written_date_and_explains_a_too_long_span():
    out, search = _run(written_from="2026-12-06", written_to="2026-12-06")
    assert out[0]["id"] == "e1"
    assert {"written_date": {"$in": ["2026-12-06"]}} in search.call_args.kwargs["where"]["$and"]
    out, search = _run(written_from="2025-01-01", written_to="2026-12-06")
    assert "days apart" in out[0]["text"] and not search.called
    out, search = _run(written_from="6 Dec")
    assert "YYYY-MM-DD" in out[0]["text"] and not search.called


def test_chat_loop_awaits_async_tools_instead_of_serialising_a_coroutine():
    """Regression: search_journal.run is async; the loop used to json.dumps the un-awaited coroutine."""
    provider = MagicMock()
    provider.chat = AsyncMock(side_effect=[
        {"finish_reason": "tool_calls", "assistant_message": {"role": "assistant", "content": None},
         "tool_calls": [{"id": "t1", "name": "search_journal", "arguments": {"query": "waterfall"}}]},
        {"finish_reason": "stop", "content": "done"},
    ])
    results = [{"id": "e1", "text": "Hiked."}]
    with patch("tools.search_journal.run", new=AsyncMock(return_value=results)):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
        assert asyncio.run(_run_turn(messages, provider, 0.0)) == "done"
    tool_msg = next(m for m in messages if m["role"] == "tool")
    assert json.loads(tool_msg["content"]) == results
