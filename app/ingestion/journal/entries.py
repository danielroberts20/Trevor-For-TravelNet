"""
Index journal entries pushed by TravelNet into Chroma.

TravelNet's journal_entries table is the source of truth; Chroma is a derived
index. Entries arrive already resolved (final valence, labels, place), so this
module does no DB access and no mood join.

What gets embedded is the entry text plus a short header (date, place and, for
retro entries, how long after the fact it was written). That keeps one-line
quick entries retrievable ("what did I do in Seattle?") and lets the LLM see
the provenance. The stored document is the raw text.
"""

import hashlib
import logging
from datetime import date

logger = logging.getLogger(__name__)


def _ordinal(iso: str) -> int:
    return date.fromisoformat(iso).toordinal()


def embedding_text(e: dict) -> str:
    start, end = e["covers_start"], e["covers_end"]
    try:
        day = date.fromisoformat(start).strftime("%A %Y-%m-%d")
    except ValueError:
        day = start
    when = day if start == end else f"{day} to {end}"
    place = ", ".join(p for p in (e.get("town"), e.get("country")) if p)
    header = when + (f" · {place}" if place else "")
    if e.get("provenance") == "retro" and e.get("lag_days"):
        header += f" · written {e['lag_days']} days later"
    elif e.get("provenance") == "drafted_from_telemetry":
        header += " · drafted from telemetry, unconfirmed"
    return f"{header}\n\n{e['text']}"


def build_metadata(e: dict, content_hash: str) -> dict:
    """Flatten to Chroma metadata: str/int/float/bool only, no None, no lists."""
    meta = {
        "date": e["covers_start"],           # the day the entry is ABOUT
        "date_end": e["covers_end"],
        # Chroma range filters are numeric-only, so dates also exist as day ordinals.
        "date_ord": _ordinal(e["covers_start"]),
        "date_end_ord": _ordinal(e["covers_end"]),
        "written_date": e["local_date"],
        "timestamp_utc": e["ts_utc"],
        "provenance": e["provenance"],
        "source": e["source"],
        "content_hash": content_hash,
    }
    optional = {
        "utc_offset": e.get("utc_offset"), "lag_days": e.get("lag_days"),
        "town": e.get("town"), "country": e.get("country"),
        "lat": e.get("latitude"), "lon": e.get("longitude"),
        "energy": e.get("energy"), "day_rating": e.get("rating"), "tags": e.get("tags"),
        "valence": e.get("valence"), "valence_source": e.get("valence_source"),
        "valence_class": e.get("valence_class"),
        "mood_labels": ", ".join(e.get("mood_labels") or []) or None,
        "mood_associations": ", ".join(e.get("mood_associations") or []) or None,
    }
    meta.update({k: v for k, v in optional.items() if v is not None})
    return meta


async def upsert_entries(entries: list[dict], reconcile: bool = False, delete_ids: list[str] | None = None) -> dict:
    """Upsert entries; with reconcile=True, delete documents not in `entries`.

    An entry whose embedding text is unchanged only has its metadata refreshed
    (no embedding call), so the nightly full reconcile is cheap.
    """
    from llm.provider import get_provider
    from retrieval.chroma_client import get_collection, Collection, refresh_metadata

    if reconcile and not entries:
        raise ValueError("Refusing to reconcile against an empty entry set")

    collection = get_collection(Collection.JOURNAL)
    existing = collection.get(include=["metadatas"])
    known = dict(zip(existing["ids"], existing["metadatas"]))

    provider = get_provider()
    embedded = refreshed = 0
    for e in entries:
        etext = embedding_text(e)
        h = hashlib.sha256(etext.encode()).hexdigest()[:16]
        meta = build_metadata(e, h)
        if (known.get(e["id"]) or {}).get("content_hash") == h:
            # Metadata only: passing documents would make Chroma re-embed with its own
            # default (384-dim) model and fail against our 1536-dim collection.
            refresh_metadata(collection, e["id"], meta, known.get(e["id"]))
            refreshed += 1
            continue
        embedding = await provider.embed(etext)
        collection.upsert(ids=[e["id"]], documents=[e["text"]], embeddings=[embedding], metadatas=[meta])
        embedded += 1

    deleted = 0
    if delete_ids:
        # Entries the owner switched "hide from Trevor" off. Chroma ignores ids it does not hold.
        present = [i for i in delete_ids if i in known]
        if present:
            collection.delete(ids=present)
        deleted += len(present)
    if reconcile:
        stale = [i for i in known if i not in {e["id"] for e in entries} and i not in set(delete_ids or [])]
        if stale:
            collection.delete(ids=stale)
            deleted = len(stale)
            logger.info("Reconcile removed %d journal documents no longer in TravelNet", deleted)

    return {"embedded": embedded, "refreshed": refreshed, "deleted": deleted}
