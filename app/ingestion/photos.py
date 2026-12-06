"""
Index photo descriptions pushed by TravelNet into Chroma.

TravelNet writes a short text description of each photo (on the owner's GPU PC; Trevor never sees an image) and
pushes the descriptions of VISIBLE photos here: after each batch, and nightly as the complete set with
reconcile=true, so a hidden or deleted photo's document is removed. Chroma is a derived index; TravelNet's
photo_descriptions table, read through photos_visible, is the source of truth.

The embedded text is the description plus a header (day, place) and the structured fields, so "a museum in
Seattle" and "lake swimming in July" both match. The stored document is the summary alone.
"""

import hashlib
import logging
from datetime import date

logger = logging.getLogger(__name__)


def doc_id(photo_id: int) -> str:
    return f"photo:{int(photo_id)}"


def embedding_text(p: dict) -> str:
    try:
        day = date.fromisoformat(p["local_date"]).strftime("%A %Y-%m-%d")
    except (KeyError, TypeError, ValueError):
        day = p.get("local_date") or ""
    place = ", ".join(x for x in (p.get("town"), p.get("country")) if x)
    header = day + (f" · {place}" if place else "")
    facts = [f"{label}: {p[key]}" for key, label in
             (("place_type", "Place"), ("group", "People"), ("occasion", "Occasion")) if p.get(key)]
    if p.get("keywords"):
        facts.append("Keywords: " + ", ".join(p["keywords"]))
    return f"{header}\n\n{p['summary']}" + ("\n" + ". ".join(facts) if facts else "")


def build_metadata(p: dict, content_hash: str) -> dict:
    """Flatten to Chroma metadata: str/int/float/bool only, no None, no lists."""
    meta = {
        "photo_id": int(p["photo_id"]),
        "date": p["local_date"],
        # Chroma range filters are numeric-only, so the day is also stored as an ordinal.
        "date_ord": date.fromisoformat(p["local_date"]).toordinal(),
        "content_hash": content_hash,
    }
    optional = {
        "taken_at": p.get("taken_at"), "town": p.get("town"), "country": p.get("country"),
        "place_type": p.get("place_type"), "group": p.get("group"), "occasion": p.get("occasion"),
        "keywords": ", ".join(p.get("keywords") or []) or None,
        "model": p.get("model"), "prompt_version": p.get("prompt_version"),
    }
    meta.update({k: v for k, v in optional.items() if v is not None})
    return meta


async def upsert_photos(photos: list[dict], reconcile: bool = False) -> dict:
    """Upsert photo descriptions; with reconcile=True, delete documents not in `photos`.

    Unchanged text only refreshes the metadata (no embedding call), so the nightly reconcile is cheap.
    """
    from llm.provider import get_provider
    from retrieval.chroma_client import get_collection, Collection, refresh_metadata

    if reconcile and not photos:
        raise ValueError("Refusing to reconcile against an empty photo set")

    collection = get_collection(Collection.PHOTOS)
    existing = collection.get(include=["metadatas"])
    known = dict(zip(existing["ids"], existing["metadatas"]))

    provider = get_provider()
    embedded = refreshed = 0
    for p in photos:
        i = doc_id(p["photo_id"])
        etext = embedding_text(p)
        h = hashlib.sha256(etext.encode()).hexdigest()[:16]
        meta = build_metadata(p, h)
        if (known.get(i) or {}).get("content_hash") == h:
            # Metadata only: passing documents would make Chroma re-embed with its own default model.
            refresh_metadata(collection, i, meta, known.get(i))
            refreshed += 1
            continue
        embedding = await provider.embed(etext)
        collection.upsert(ids=[i], documents=[p["summary"]], embeddings=[embedding], metadatas=[meta])
        embedded += 1

    deleted = 0
    if reconcile:
        keep = {doc_id(p["photo_id"]) for p in photos}
        stale = [i for i in known if i not in keep]
        if stale:
            collection.delete(ids=stale)
            deleted = len(stale)
            logger.info("Reconcile removed %d photo descriptions no longer visible in TravelNet", deleted)

    return {"embedded": embedded, "refreshed": refreshed, "deleted": deleted}
