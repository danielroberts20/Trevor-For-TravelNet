"""Audit TR-005 (remediation 2.17): a metadata-only refresh must CLEAR fields that are no longer set.

Chroma's update() merges metadata, so a mood removed from an entry used to linger in the index.
"""
import asyncio
from unittest.mock import MagicMock, patch

from retrieval.chroma_client import refresh_metadata
from ingestion.journal.entries import upsert_entries


class Store:
    """A small stand-in with Chroma's semantics: update() MERGES metadata, upsert() REPLACES the record."""
    def __init__(self):
        self.rec = {}                      # id -> {"embedding", "document", "metadata"}
        self.upserts = 0
    def get(self, ids=None, include=None):
        keys = ids if ids is not None else list(self.rec)
        return {"ids": keys, "metadatas": [self.rec[k]["metadata"] for k in keys],
                "embeddings": [self.rec[k]["embedding"] for k in keys], "documents": [self.rec[k]["document"] for k in keys]}
    def update(self, ids, metadatas):
        self.rec[ids[0]]["metadata"] = {**self.rec[ids[0]]["metadata"], **metadatas[0]}
    def upsert(self, ids, documents, embeddings, metadatas):
        self.upserts += 1
        self.rec[ids[0]] = {"embedding": embeddings[0], "document": documents[0], "metadata": dict(metadatas[0])}
    def delete(self, ids):
        for i in ids: self.rec.pop(i)


def test_a_removed_field_is_cleared_without_re_embedding():
    st = Store()
    st.upsert(["a"], ["text"], [[0.1, 0.2]], [{"date": "2026-09-04", "valence": 0.5, "content_hash": "h"}])
    refresh_metadata(st, "a", {"date": "2026-09-04", "content_hash": "h"}, st.rec["a"]["metadata"])
    assert st.rec["a"]["metadata"] == {"date": "2026-09-04", "content_hash": "h"}
    assert st.rec["a"]["embedding"] == [0.1, 0.2] and st.rec["a"]["document"] == "text"


def test_a_changed_value_uses_a_plain_update():
    st = Store()
    st.upsert(["a"], ["text"], [[0.1]], [{"valence": 0.5}])
    refresh_metadata(st, "a", {"valence": 0.9}, st.rec["a"]["metadata"])
    assert st.rec["a"]["metadata"] == {"valence": 0.9} and st.upserts == 1     # no extra upsert


def _entry(**kw):
    base = dict(id="e1", text="A good day.", ts_utc="2026-09-05T03:04:02Z", local_date="2026-09-04",
                covers_start="2026-09-04", covers_end="2026-09-04", source="quick", provenance="contemporaneous",
                valence=0.5, valence_source="healthkit", mood_labels=["content"])
    base.update(kw)
    return base


def test_journal_reconcile_drops_a_mood_that_was_removed():
    st = Store(); calls = []
    provider = MagicMock()
    async def embed(t): calls.append(t); return [0.3]
    provider.embed = embed
    with patch("retrieval.chroma_client.get_collection", return_value=st), \
         patch("llm.provider.get_provider", return_value=provider):
        asyncio.run(upsert_entries([_entry()]))
        asyncio.run(upsert_entries([_entry(valence=None, valence_source=None, mood_labels=[])], reconcile=True))
    meta = st.rec["e1"]["metadata"]
    assert "valence" not in meta and "mood_labels" not in meta and "valence_source" not in meta
    assert len(calls) == 1                                                    # the text did not change: one embedding
