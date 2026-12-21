"""
Tool: search_photos

Semantic search over the text descriptions of Dan's photos (written by a vision model on his own PC; Trevor never
sees an image). Returns text only: photo id, day, place and the description. No file paths, no image data.

Privacy: the index holds only photos that were visible when TravelNet last pushed. Every hit is checked again
against TravelNet's photos_visible view before it is returned, so a photo hidden or deleted since the last push
never comes back. If that check cannot run, nothing is returned (fail closed).
"""

from datetime import date

import audit

TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "search_photos",
        "description": (
            "Search short text descriptions of Dan's photos for what they show: places, activities, food, landmarks, "
            "occasions (for example 'swimming in a lake', 'a museum with aircraft', 'a night out in a bar'). "
            "Optionally limit to a period with date_from/date_to (YYYY-MM-DD, the local day the photo was taken). "
            "Each result has photo_id, date, town and country, the description, the kind of place, who was in it "
            "(none, solo, pair, small group, large group, crowd), the occasion if any, and keywords. Descriptions "
            "never identify people. For exact counts or filters use query_db on photos_visible."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in natural language."},
                "n_results": {"type": "integer", "description": "Number of photos to return (default 8, at most 25).", "default": 8},
                "date_from": {"type": "string", "description": "Only photos taken on or after this local date (YYYY-MM-DD)."},
                "date_to": {"type": "string", "description": "Only photos taken on or before this local date (YYYY-MM-DD)."},
            },
            "required": ["query"],
        },
    },
}

MAX_RESULTS = 25


def build_where(date_from: str | None, date_to: str | None) -> dict | None:
    clauses = []
    if date_from:
        clauses.append({"date_ord": {"$gte": date.fromisoformat(date_from).toordinal()}})
    if date_to:
        clauses.append({"date_ord": {"$lte": date.fromisoformat(date_to).toordinal()}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def visible_ids(photo_ids: list[int]) -> set[int] | None:
    """Which of these photos are still in photos_visible. None when the check could not run (caller fails closed)."""
    if not photo_ids:
        return set()
    from retrieval import db_client
    marks = ",".join("?" * len(photo_ids))
    try:
        res = db_client.query(f"SELECT photo_id FROM photos_visible WHERE photo_id IN ({marks})",
                              tuple(photo_ids), row_limit=len(photo_ids))
    except Exception:
        return None
    if res.get("error"):
        return None
    return {int(r[0]) for r in res["rows"]}


def format_result(hit: dict) -> dict:
    m = hit["metadata"]
    out = {
        "photo_id": m.get("photo_id"),
        "date": m.get("date"),
        "taken_at": m.get("taken_at"),
        "town": m.get("town"),
        "country": m.get("country"),
        "description": hit["text"],
        "place_type": m.get("place_type"),
        "group": m.get("group"),
        "occasion": m.get("occasion"),
        "keywords": m.get("keywords"),
    }
    return {k: v for k, v in out.items() if v is not None}


async def run(query: str, n_results: int = 8, date_from: str | None = None, date_to: str | None = None) -> list[dict]:
    from llm.provider import get_provider
    from retrieval.chroma_client import search, Collection, get_collection

    collection = get_collection(Collection.PHOTOS)
    count = collection.count()
    if count == 0:
        return [{"text": "No photo descriptions have been indexed yet."}]
    try:
        where = build_where(date_from, date_to)
    except ValueError:
        return [{"text": "date_from and date_to must be YYYY-MM-DD."}]
    try:
        n = max(1, min(int(n_results), MAX_RESULTS))
    except (TypeError, ValueError):
        n = 8

    embedding = await get_provider().embed(query)
    hits = search(Collection.PHOTOS, embedding, n_results=min(n, count), where=where)
    ids = [int(h["metadata"]["photo_id"]) for h in hits if h.get("metadata", {}).get("photo_id") is not None]
    allowed = visible_ids(ids)
    if allowed is None:
        return [{"text": "Photo search is unavailable right now (could not check which photos are visible)."}]
    results = [format_result(h) for h in hits if h.get("metadata", {}).get("photo_id") in allowed]
    if not results:
        return [{"text": "No photos matched that query and date range."}]
    audit.note_hits("photos", len(results))
    return results
