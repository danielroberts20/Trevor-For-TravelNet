"""
Tool: search_docs

Semantic search over the PUBLIC documentation of TravelNet, the Dashboard, Trevor and the Watchdog: how the system
works and what its data means. TravelNet pushes the public edition nightly (ingestion/docs.py); internal pages never
reach this index. Each result carries the page's link on the public docs site and the date the page was last verified,
so answers can cite their source.
"""

# Tool definition in OpenAI function-calling format.
TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": (
            "Search the documentation of the system itself: how TravelNet, the Dashboard, Trevor (you) and the Watchdog "
            "work, what tables, metrics and settings mean, how values such as correlations or mood are computed, and "
            "what scheduled jobs do. Use it for 'how does X work' or 'what does Y mean' questions, not for Dan's data "
            "(use query_db for that; if the docs and the data disagree, trust the data and say so). Each result has a "
            "title, a url to cite, the date the page was last verified, and the text."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A natural language search query."},
                "n_results": {"type": "integer", "description": "Number of sections to return (default 5, at most 10).", "default": 5},
                "service": {"type": "string", "enum": ["travelnet", "dashboard", "trevor", "watchdog", "platform"],
                            "description": "Only search one part of the system."},
            },
            "required": ["query"],
        },
    },
}

MAX_RESULTS = 10


def format_result(hit: dict) -> dict:
    m = hit.get("metadata") or {}
    out = {"title": m.get("title"), "url": m.get("url"), "last_verified": m.get("last_verified"),
           "service": m.get("service"), "text": hit.get("text")}
    return {k: v for k, v in out.items() if v}


async def run(query: str, n_results: int = 5, service: str | None = None) -> list[dict]:
    from llm.provider import get_provider
    from retrieval.chroma_client import search, Collection, get_collection

    collection = get_collection(Collection.DOCS)
    count = collection.count()
    if count == 0:
        return [{"text": "No documentation has been indexed yet."}]
    try:
        n = max(1, min(int(n_results), MAX_RESULTS))
    except (TypeError, ValueError):
        n = 5
    where = {"service": service} if service else None
    embedding = await get_provider().embed(query)
    hits = search(Collection.DOCS, embedding, n_results=min(n, count), where=where)
    if not hits:
        return [{"text": "No documentation matched that query."}]
    return [format_result(h) for h in hits]
