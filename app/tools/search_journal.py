"""
Tool: search_journal

Given a natural language query, embeds it and retrieves the most semantically
similar journal entries from Chroma, optionally limited to a date range.

This is one of the tools available to the LLM via function/tool calling. Every
result says how reliable it is (when it was written relative to what it describes),
so the model can weigh a same-day account differently from a memory written weeks later.
"""

from datetime import date, timedelta

import audit

from retrieval.periods import retro_days_for

# Longest written_from..written_to span. The filter is a list of dates (Chroma range filters are numeric-only and
# written_date is stored as text), so it is capped to keep the query small.
MAX_WRITTEN_SPAN_DAYS = 400

# Entries written more than this many days after the day they describe are
# reconstructed from memory. Mirrors TravelNet's JOURNAL_RETRO_COUNT_DAYS; the limit of the period the entry's day falls in
# (retrieval/periods.py) wins when it has one.
RELIABLE_LAG_DAYS = 3

# Tool definition in OpenAI function-calling format.
# Normalised to Anthropic's input_schema format in the Anthropic provider if needed.
TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "search_journal",
        "description": (
            "Search Dan's travel journal entries for content semantically related to a query. "
            "Use for questions about experiences, feelings, reflections, or events described in the journal. "
            "Optionally limit to a period with date_from/date_to (YYYY-MM-DD, about the day described, not "
            "the day written). Only set a period when the question names a date or period, never one guessed from "
            "other data, and if a dated search does not contain the answer, search again without dates before "
            "saying the journal does not mention it: an entry can be filed under the day after the one it "
            "describes. To find entries by the day Dan wrote them (e.g. \"what did I write on 6 December\"), "
            "use written_from/written_to instead. Each result has an id (cite it), the date(s) it is about, how it was written "
            "(provenance, lag_days, reliability) and its mood (valence and valence_source). "
            "Unconfirmed drafts generated from telemetry are excluded unless include_drafts is true."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A natural language search query."},
                "n_results": {"type": "integer", "description": "Number of journal entries to retrieve (default 5).", "default": 5},
                "date_from": {"type": "string", "description": "Only entries about days on or after this date (YYYY-MM-DD)."},
                "date_to": {"type": "string", "description": "Only entries about days on or before this date (YYYY-MM-DD)."},
                "written_from": {"type": "string", "description": "Only entries written on or after this date (YYYY-MM-DD), whatever day they are about."},
                "written_to": {"type": "string", "description": "Only entries written on or before this date (YYYY-MM-DD). At most 400 days after written_from."},
                "include_drafts": {"type": "boolean", "description": "Include unconfirmed drafts generated from telemetry (default false).", "default": False},
            },
            "required": ["query"],
        },
    },
}


def describe_reliability(provenance: str, lag_days: int | None, source: str | None = None,
                         fresh_within_days: int = RELIABLE_LAG_DAYS) -> str:
    if provenance == "drafted_from_telemetry":
        return "unconfirmed draft generated from data, not Dan's own account"
    if provenance == "retro":
        lag = lag_days or 0
        note = "; started from an AI draft built from recorded data, which Dan edited and confirmed" if source == "drafted" else ""
        if lag <= fresh_within_days:
            return f"written {lag} day{'s' if lag != 1 else ''} after the fact, still fairly fresh{note}"
        return f"written {lag} days after the fact, reconstructed from memory (less reliable){note}"
    return "written at the time"


def written_dates(written_from: str | None, written_to: str | None) -> list[str] | None:
    """Every day in [written_from, written_to] as YYYY-MM-DD, or None if neither is given. One alone means that day."""
    if not written_from and not written_to:
        return None
    start = date.fromisoformat(written_from or written_to)
    end = date.fromisoformat(written_to or written_from)
    if end < start:
        start, end = end, start
    if (end - start).days >= MAX_WRITTEN_SPAN_DAYS:
        raise ValueError(f"written_from and written_to must be under {MAX_WRITTEN_SPAN_DAYS} days apart.")
    return [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]


def build_where(date_from: str | None, date_to: str | None, include_drafts: bool,
                written_from: str | None = None, written_to: str | None = None) -> dict | None:
    """Metadata filter: entries OVERLAPPING [date_from, date_to] and written in [written_from, written_to],
    minus drafts unless asked."""
    clauses = []
    if date_from:
        clauses.append({"date_end_ord": {"$gte": date.fromisoformat(date_from).toordinal()}})
    if date_to:
        clauses.append({"date_ord": {"$lte": date.fromisoformat(date_to).toordinal()}})
    written = written_dates(written_from, written_to)
    if written:
        clauses.append({"written_date": {"$in": written}})
    if not include_drafts:
        clauses.append({"provenance": {"$ne": "drafted_from_telemetry"}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def format_result(hit: dict) -> dict:
    m = hit["metadata"]
    provenance = m.get("provenance", "contemporaneous")   # entries indexed before provenance existed
    out = {
        "id": hit["id"],
        "text": hit["text"],
        "date": m.get("date"),
        "date_end": m.get("date_end") if m.get("date_end") != m.get("date") else None,
        "written_date": m.get("written_date"),
        "provenance": provenance,
        "lag_days": m.get("lag_days"),
        "reliability": describe_reliability(provenance, m.get("lag_days"), m.get("source"),
                                             retro_days_for(m.get("date"))),
        "town": m.get("town"),
        "country": m.get("country"),
        "valence": m.get("valence"),
        "valence_source": m.get("valence_source"),
        "mood_labels": m.get("mood_labels"),
        "energy": m.get("energy"),
        "day_rating": m.get("day_rating"),
        "tags": m.get("tags"),
    }
    return {k: v for k, v in out.items() if v is not None}


async def run(query: str, n_results: int = 5, date_from: str | None = None,
              date_to: str | None = None, include_drafts: bool = False,
              written_from: str | None = None, written_to: str | None = None) -> list[dict]:
    from llm.provider import get_provider
    from retrieval.chroma_client import search, Collection, get_collection

    # Return early if collection is empty — avoids Chroma error when
    # n_results exceeds document count
    collection = get_collection(Collection.JOURNAL)
    count = collection.count()
    if count == 0:
        return [{"text": "No journal entries have been ingested yet.", "metadata": {}}]

    try:
        where = build_where(date_from, date_to, include_drafts, written_from, written_to)
    except ValueError as e:
        if "days apart" in str(e):
            return [{"text": str(e), "metadata": {}}]
        return [{"text": "Dates (date_from, date_to, written_from, written_to) must be YYYY-MM-DD.", "metadata": {}}]

    provider = get_provider()
    embedding = await provider.embed(query)
    hits = search(Collection.JOURNAL, embedding, n_results=min(n_results, count), where=where)
    if not hits:
        return [{"text": "No journal entries matched that query and date range.", "metadata": {}}]
    audit.note_hits("journal", len(hits))
    return [format_result(h) for h in hits]
