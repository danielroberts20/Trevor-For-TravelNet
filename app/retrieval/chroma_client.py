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
