"""
Tool: search_journal

Given a natural language query, embeds it and retrieves the most semantically
similar journal entries from Chroma, optionally limited to a date range.

This is one of the tools available to the LLM via function/tool calling. Every
result says how reliable it is (when it was written relative to what it describes),
so the model can weigh a same-day account differently from a memory written weeks later.
"""

from datetime import date

# Entries written more than this many days after the day they describe are
# reconstructed from memory. Mirrors TravelNet's JOURNAL_RETRO_COUNT_DAYS.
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
            "the day written). Each result has an id (cite it), the date(s) it is about, how it was written "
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
                "include_drafts": {"type": "boolean", "description": "Include unconfirmed drafts generated from telemetry (default false).", "default": False},
            },
            "required": ["query"],
        },
    },
}


def describe_reliability(provenance: str, lag_days: int | None, source: str | None = None) -> str:
    if provenance == "drafted_from_telemetry":
        return "unconfirmed draft generated from data, not Dan's own account"
    if provenance == "retro":
        lag = lag_days or 0
        note = "; started from an AI draft built from recorded data, which Dan edited and confirmed" if source == "drafted" else ""
        if lag <= RELIABLE_LAG_DAYS:
            return f"written {lag} day{'s' if lag != 1 else ''} after the fact, still fairly fresh{note}"
        return f"written {lag} days after the fact, reconstructed from memory (less reliable){note}"
    return "written at the time"


def build_where(date_from: str | None, date_to: str | None, include_drafts: bool) -> dict | None:
    """Metadata filter: entries OVERLAPPING [date_from, date_to], minus drafts unless asked."""
    clauses = []
    if date_from:
        clauses.append({"date_end_ord": {"$gte": date.fromisoformat(date_from).toordinal()}})
    if date_to:
        clauses.append({"date_ord": {"$lte": date.fromisoformat(date_to).toordinal()}})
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
        "reliability": describe_reliability(provenance, m.get("lag_days"), m.get("source")),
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
              date_to: str | None = None, include_drafts: bool = False) -> list[dict]:
    from llm.provider import get_provider
    from retrieval.chroma_client import search, Collection, get_collection

    # Return early if collection is empty — avoids Chroma error when
    # n_results exceeds document count
    collection = get_collection(Collection.JOURNAL)
    count = collection.count()
    if count == 0:
        return [{"text": "No journal entries have been ingested yet.", "metadata": {}}]

    try:
        where = build_where(date_from, date_to, include_drafts)
    except ValueError:
        return [{"text": "date_from and date_to must be YYYY-MM-DD.", "metadata": {}}]

    provider = get_provider()
    embedding = await provider.embed(query)
    hits = search(Collection.JOURNAL, embedding, n_results=min(n_results, count), where=where)
    if not hits:
        return [{"text": "No journal entries matched that query and date range.", "metadata": {}}]
    return [format_result(h) for h in hits]
