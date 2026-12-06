"""
What Trevor did to answer: one short line per tool call, and the sources its searches returned.

Shared by /chat and the journal interview. The Dashboard shows these under a reply ("How Trevor answered"). They
are summaries for reading at a glance: the SQL and the search words, a count, never the rows themselves.
"""

from urllib.parse import urlparse


def _plural(n, one, many):
    return f"{n} {one if n == 1 else many}"


def _range(args: dict) -> str:
    return " ".join(f"{k}={args[k]}" for k in ("date_from", "date_to") if args.get(k))


def summarise_call(name: str, args: dict, result) -> dict:
    """One 'what Trevor checked' line: {tool, what, result}."""
    err = result.get("error") if isinstance(result, dict) else None
    if name == "query_db":
        n = result.get("row_count") if isinstance(result, dict) else None
        return {"tool": name, "what": " ".join(str(args.get("sql", "")).split())[:240],
                "result": f"error: {err}" if err else _plural(n, "row", "rows")}
    if name == "create_figure":
        fig = result.get("figure") if isinstance(result, dict) else None
        n = len(fig.get("points", [])) if isinstance(fig, dict) else 0
        what = f"{args.get('chart_type', '')} chart: {args.get('title', '')} · " + " ".join(str(args.get("sql", "")).split())
        return {"tool": name, "what": what.strip()[:240], "result": f"error: {err}" if err else _plural(n, "point", "points")}
    if name == "search_journal":
        hits = [r for r in result if isinstance(r, dict) and r.get("id")] if isinstance(result, list) else []
        return {"tool": name, "what": f"{args.get('query', '')} {_range(args)}".strip(),
                "result": _plural(len(hits), "earlier entry", "earlier entries")}
    if name == "search_photos":
        hits = [r for r in result if isinstance(r, dict) and r.get("photo_id")] if isinstance(result, list) else []
        return {"tool": name, "what": f"{args.get('query', '')} {_range(args)}".strip(),
                "result": _plural(len(hits), "photo", "photos")}
    if name == "search_docs":
        hits = [r for r in result if isinstance(r, dict) and r.get("url")] if isinstance(result, list) else []
        return {"tool": name, "what": str(args.get("query", "")).strip(),
                "result": _plural(len(hits), "doc section", "doc sections")}
    return {"tool": name, "what": str(args)[:200], "result": f"error: {err}" if err else ""}


def _safe_url(url) -> str | None:
    try:
        p = urlparse(str(url))
    except ValueError:
        return None
    return str(url) if p.scheme in ("http", "https") and p.netloc else None


def sources_from(name: str, result) -> list[dict]:
    """What a search returned, as links for the page: journal entries, photos, doc sections."""
    if not isinstance(result, list):
        return []
    out = []
    for r in result:
        if not isinstance(r, dict):
            continue
        if name == "search_journal" and r.get("id") and r.get("date"):
            out.append({"kind": "journal", "id": str(r["id"]), "date": r["date"],
                        **({"place": r["town"]} if r.get("town") else {})})
        elif name == "search_photos" and r.get("photo_id") is not None:
            try:
                pid = int(r["photo_id"])
            except (TypeError, ValueError):
                continue
            out.append({"kind": "photo", "photo_id": pid, **({"date": r["date"]} if r.get("date") else {})})
        elif name == "search_docs" and _safe_url(r.get("url")):
            out.append({"kind": "doc", "title": str(r.get("title") or r["url"]), "url": r["url"]})
    return out


def add_sources(seen: list[dict], new: list[dict]) -> None:
    """Append sources not already listed (by kind and id, photo id or url), keeping first-seen order."""
    key = lambda s: (s["kind"], s.get("id") or s.get("photo_id") or s.get("url"))
    have = {key(s) for s in seen}
    for s in new:
        if key(s) not in have:
            seen.append(s)
            have.add(key(s))
