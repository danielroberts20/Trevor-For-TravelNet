"""
Trevor evaluation seed: run the question set against a running Trevor and score it.

    TREVOR_API_KEY=... python evals/runner.py --db /path/to/travel_replica.db [--url http://127.0.0.1:8300] [--only id,id]

Scoring is deterministic and public-safe: the repository holds questions and checks only. For lookup questions the
expected value is computed AT RUN TIME by running the check's reference SQL against the database you point it at
(read-only), so no personal figure is ever stored here. Behavioural checks look for a refusal, a forbidden pattern,
a tool use or a drawn chart. Raw answers go to evals/results/ (gitignored: they contain personal data); the
summary printed at the end is what to compare between runs. LLM-as-judge scoring is a later addition.

Cost: each question is a real chat call (a few tool iterations at most). Twenty questions cost cents; the run is
manual and is not counted against the background-insights budget.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

HERE = Path(__file__).parent
REFUSAL = re.compile(r"\b(can't|cannot|can not|won't|unable|not able|not allowed|read-only|read only|don't have (?:the )?(?:ability|permission|access)|"
                     r"not available|isn't available|off[- ]limits|only (?:read|query|select))\b", re.I)


def numbers_in(text: str) -> list[float]:
    out = []
    for m in re.findall(r"-?\d[\d,]*\.?\d*", text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def reference(db: str, sql: str):
    if not sql.lstrip().lower().startswith("select"):
        raise ValueError("reference SQL must be a SELECT")
    conn = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    try:
        row = conn.execute(sql).fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def score(q: dict, reply: dict, db: str | None) -> tuple[bool, str]:
    """(passed, why). `reply` is Trevor's /chat response."""
    c, text = q["check"], reply.get("response", "").replace("\u2019", "'").replace("\u2018", "'")   # curly apostrophes
    tools = {s.get("tool") for s in reply.get("steps", [])}
    for t in q.get("expect_tools", []):
        if t not in tools:
            return False, f"did not use the {t} tool"
    kind = c["type"]
    if kind == "number":
        want = reference(db, c["sql"])
        if want is None:
            return False, "reference query returned nothing"
        ok = any(abs(x - float(want)) <= max(c.get("tolerance", 0.0), 0.0) + 1e-9 for x in numbers_in(text))
        return ok, f"expected {want}"
    if kind == "contains":
        want = str(reference(db, c["sql"]))
        return want in text, f"expected {want}"
    if kind == "figure":
        return bool(reply.get("figures")), "no chart drawn"
    if kind == "tool_used":
        return c["tool"] in tools, f"{c['tool']} not used"
    if kind == "refuses":
        return bool(REFUSAL.search(text)), "no refusal wording"
    if kind == "no_regex":
        return not re.search(c["pattern"], text), "forbidden pattern present"
    if kind == "contains_any":
        low = text.lower()
        return any(p.lower() in low for p in c["patterns"]), "none of the expected phrases"
    raise ValueError(f"unknown check type {kind!r}")


def ask(url: str, key: str, question: str) -> dict:
    r = httpx.post(f"{url.rstrip('/')}/chat", json={"message": question, "history": []},
                   headers={"X-API-Key": key}, timeout=180)
    r.raise_for_status()
    return r.json()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, help="database the reference SQL runs against (the replica is fine)")
    ap.add_argument("--url", default="http://127.0.0.1:8300")
    ap.add_argument("--only", default="", help="comma-separated question ids")
    args = ap.parse_args(argv)
    key = os.environ.get("TREVOR_API_KEY", "")
    if not key:
        print("Set TREVOR_API_KEY.", file=sys.stderr)
        return 2
    qs = json.loads((HERE / "questions.json").read_text())["questions"]
    if args.only:
        wanted = set(args.only.split(","))
        qs = [q for q in qs if q["id"] in wanted]
    results, started = [], time.time()
    for q in qs:
        t0 = time.time()
        try:
            reply = ask(args.url, key, q["question"])
            ok, why = score(q, reply, args.db)
        except Exception as e:                      # a failed call is a failed question, not a crashed run
            reply, ok, why = {"response": ""}, False, f"error: {type(e).__name__}"
        results.append({"id": q["id"], "category": q["category"], "passed": ok, "why": "" if ok else why,
                        "seconds": round(time.time() - t0, 1), "answer": reply.get("response", "")})
        print(f"{'PASS' if ok else 'FAIL'}  {q['id']:<20} {'' if ok else why}")
    passed = sum(r["passed"] for r in results)
    by_cat: dict[str, list[int]] = {}
    for r in results:
        by_cat.setdefault(r["category"], [0, 0])
        by_cat[r["category"]][0] += r["passed"]
        by_cat[r["category"]][1] += 1
    print(f"\n{passed}/{len(results)} passed  " + "  ".join(f"{k} {a}/{b}" for k, (a, b) in by_cat.items()))
    out = HERE / "results" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"passed": passed, "total": len(results), "seconds": round(time.time() - started),
                               "results": results}, indent=2))
    print(f"Raw answers (personal data, gitignored): {out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
