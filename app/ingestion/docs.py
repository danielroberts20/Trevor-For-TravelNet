"""
Index sections of the PUBLIC documentation pushed by TravelNet into Chroma (collection doc_pages).

TravelNet builds the public edition of the docs nightly (internal pages and blocks removed, scanned for private terms),
splits it at H2/H3 headings and pushes the complete set here with reconcile=true, so removed sections disappear.
Only public text ever arrives; nothing here reads the private docs repository.

The embedded text is the section title ("Page > Section") plus its text. Unchanged sections only refresh metadata.
"""

import hashlib
import logging

logger = logging.getLogger(__name__)


def embedding_text(s: dict) -> str:
    return f"{s['title']}\n\n{s['text']}"


def build_metadata(s: dict, content_hash: str) -> dict:
    """Flatten to Chroma metadata: str/int/float/bool only, no None."""
    meta = {"title": s["title"], "url": s["url"], "content_hash": content_hash}
    optional = {"page": s.get("page"), "service": s.get("service"), "last_verified": s.get("last_verified")}
    meta.update({k: v for k, v in optional.items() if v})
    return meta


async def upsert_docs(sections: list[dict], reconcile: bool = False) -> dict:
    """Upsert doc sections; with reconcile=True, delete sections not in `sections`."""
    from llm.provider import get_provider
    from retrieval.chroma_client import get_collection, Collection, refresh_metadata

    if reconcile and not sections:
        raise ValueError("Refusing to reconcile against an empty set of doc sections")

    collection = get_collection(Collection.DOCS)
    existing = collection.get(include=["metadatas"])
    known = dict(zip(existing["ids"], existing["metadatas"]))

    provider = get_provider()
    embedded = refreshed = 0
    for s in sections:
        etext = embedding_text(s)
        h = hashlib.sha256(etext.encode()).hexdigest()[:16]
        meta = build_metadata(s, h)
        if (known.get(s["id"]) or {}).get("content_hash") == h:
            # Metadata only: passing documents would make Chroma re-embed with its own default model.
            refresh_metadata(collection, s["id"], meta, known.get(s["id"]))
            refreshed += 1
            continue
        embedding = await provider.embed(etext)
        collection.upsert(ids=[s["id"]], documents=[s["text"]], embeddings=[embedding], metadatas=[meta])
        embedded += 1

    deleted = 0
    if reconcile:
        keep = {s["id"] for s in sections}
        stale = [i for i in known if i not in keep]
        if stale:
            collection.delete(ids=stale)
            deleted = len(stale)
            logger.info("Reconcile removed %d doc sections no longer in the public docs", deleted)

    return {"embedded": embedded, "refreshed": refreshed, "deleted": deleted}
