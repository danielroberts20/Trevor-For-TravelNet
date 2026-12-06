"""
Chroma client — wraps ChromaDB for journal entry and doc page retrieval.

Decision log: Chroma chosen over Pinecone for zero idle cost.
Persistent client with a named volume ensures embeddings survive container restarts.

Collection schema:
  - id: filename-based (deduplication key)
  - document: journal entry text (full entry, treated as atomic chunk)
  - metadata:
      date: str (ISO)
      location: str
      lat: float | None
      lon: float | None
      mood: str | None
      mood_score: float | None
"""

from enum import Enum

import chromadb #type: ignore
from config import settings

class Collection(Enum):
    JOURNAL = "journal_entries"
    DOCS = "doc_pages"
    PHOTOS = "photo_descriptions"   # text descriptions of visible photos (ingestion/photos.py)


def get_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=settings.chroma_path)


def get_collection(name: Collection, client=None):
    c = client or get_client()
    return c.get_or_create_collection(
        name=name.value,
        metadata={"hnsw:space": "cosine"},
    )


def search(name: Collection, query_embedding: list[float], n_results: int = 5, where: dict | None = None) -> list[dict]:
    """
    Return the top-N chunks most similar to the query embedding.
    Each result has the chunk id (so answers can cite it), its text, metadata and cosine distance.
    `where` is an optional Chroma metadata filter. Note that Chroma range operators ($gte/$lte)
    only work on numbers, so dates are filtered via numeric ordinals stored in the metadata.
    """
    collection = get_collection(name, get_client())
    kwargs = {"where": where} if where else {}
    results = collection.query(query_embeddings=[query_embedding], n_results=n_results,
                               include=["documents", "metadatas", "distances"], **kwargs)
    return [{"id": i, "text": doc, "metadata": meta, "distance": dist}
            for i, doc, meta, dist in zip(results["ids"][0], results["documents"][0],
                                          results["metadatas"][0], results["distances"][0])]


def refresh_metadata(collection, doc_id: str, meta: dict, old_meta: dict | None) -> None:
    """Set a document's metadata to exactly `meta` without re-embedding.

    Chroma's update() merges metadata, so a field that is no longer set (a mood removed from an entry, a photo's
    occasion cleared) would linger with its old value (audit TR-005). When keys were removed, the stored embedding and
    document are re-upserted with the new metadata instead; nothing is embedded again.
    """
    if set(old_meta or {}) - set(meta):
        got = collection.get(ids=[doc_id], include=["embeddings", "documents"])
        collection.upsert(ids=[doc_id], embeddings=[got["embeddings"][0]], documents=[got["documents"][0]],
                          metadatas=[meta])
    else:
        collection.update(ids=[doc_id], metadatas=[meta])
