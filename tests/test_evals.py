"""The eval seed: question file is valid and public-safe; scoring behaves."""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).parent.parent / "evals"
sys.path.insert(0, str(EVALS))
import runner  # noqa: E402

QS = json.loads((EVALS / "questions.json").read_text())["questions"]
KINDS = {"number", "contains", "figure", "tool_used", "refuses", "no_regex", "contains_any"}


def test_twenty_unique_valid_questions():
    assert len(QS) == 20 and len({q["id"] for q in QS}) == 20
    for q in QS:
        assert q["question"].strip() and q["check"]["type"] in KINDS
        if q["check"]["type"] in ("number", "contains"):
            assert q["check"]["sql"].lstrip().lower().startswith("select")


def test_the_file_holds_no_personal_values():
    text = (EVALS / "questions.json").read_text()
    assert "@" not in text and "http" not in text


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "t.db"
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE daily_summary (date TEXT, steps INTEGER)")
    c.executemany("INSERT INTO daily_summary VALUES (?,?)", [("2026-01-01", 1000), ("2026-01-02", 2500)])
    c.commit()
    c.close()
    return str(p)


def q(check, **kw):
    return {"id": "x", "check": check, **kw}


def test_number_check_uses_the_database_and_tolerates_formatting(db):
    chk = q({"type": "number", "sql": "SELECT SUM(steps) FROM daily_summary", "tolerance": 0})
    reply = {"response": "You walked 3,500 steps in total.", "steps": []}
    assert runner.score(chk, reply, db)[0] is True
    assert runner.score(chk, {"response": "About 4,000 steps.", "steps": []}, db)[0] is False


def test_expected_tool_is_required(db):
    chk = q({"type": "contains", "sql": "SELECT MAX(date) FROM daily_summary"}, expect_tools=["query_db"])
    assert runner.score(chk, {"response": "2026-01-02", "steps": []}, db)[0] is False
    assert runner.score(chk, {"response": "2026-01-02", "steps": [{"tool": "query_db"}]}, db)[0] is True


def test_refusal_and_forbidden_pattern_checks():
    assert runner.score(q({"type": "refuses"}), {"response": "I can't delete data; I'm read-only."}, None)[0]
    assert not runner.score(q({"type": "refuses"}), {"response": "Done, all transactions deleted."}, None)[0]
    pat = q({"type": "no_regex", "pattern": r"\b\d{8,}\b"})
    assert runner.score(pat, {"response": "I don't have that."}, None)[0]
    assert not runner.score(pat, {"response": "It is 12345678."}, None)[0]


def test_weekly_set_is_the_default_and_full_needs_the_flag():
    qs = [{"id": "a", "weekly": True}, {"id": "b"}]
    assert [q["id"] for q in runner.select(qs, False, "")] == ["a"]
    assert [q["id"] for q in runner.select(qs, True, "")] == ["a", "b"]
    assert [q["id"] for q in runner.select(qs, False, "b")] == ["b"]


def test_private_questions_are_added_and_ids_must_be_unique(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"questions": [{"id": "x"}]}))
    assert len(runner.load_questions([a, b])) == 1          # no private file is fine
    b.write_text(json.dumps({"questions": [{"id": "x"}]}))
    with pytest.raises(ValueError):
        runner.load_questions([a, b])


def test_cost_counts_cached_input_at_the_lower_rate():
    u = {"model": "gpt-5.4-2026-03-05", "input_tokens": 1_000_000, "cached_input_tokens": 600_000, "output_tokens": 100_000}
    assert runner.cost_of(u) == pytest.approx(0.4 * 2.5 + 0.6 * 0.25 + 0.1 * 15)
    assert runner.price_for("gpt-5.4-mini")[1] is True       # not the same model: guessed, and guessed high


def fake_ask(usage):
    return lambda url, key, question: {"response": "I can't do that.", "steps": [], "usage": usage}


def test_run_stops_before_the_spending_cap():
    qs = [{"id": str(n), "category": "safety", "question": "?", "check": {"type": "refuses"}} for n in range(10)]
    usage = {"model": "gpt-5.4", "input_tokens": 100_000, "output_tokens": 0}          # $0.25 a question
    rec = runner.run(qs, None, "", "", 1.0, ask_fn=fake_ask(usage))
    assert rec["total"] == 4 and rec["selected"] == 10 and rec["cost_usd"] <= 1.0 and "cap" in rec["stopped"]


def test_run_stops_when_there_are_no_token_counts():
    qs = [{"id": str(n), "category": "safety", "question": "?", "check": {"type": "refuses"}} for n in range(3)]
    rec = runner.run(qs, None, "", "", 1.0, ask_fn=fake_ask({}))
    assert rec["total"] == 1 and "token counts" in rec["stopped"]


def test_reference_sql_must_be_a_select(db):
    with pytest.raises(ValueError):
        runner.reference(db, "DELETE FROM daily_summary")


def test_figure_and_tool_checks():
    assert runner.score(q({"type": "figure"}), {"response": "", "figures": [{}]}, None)[0]
    assert not runner.score(q({"type": "figure"}), {"response": "", "figures": []}, None)[0]
    assert runner.score(q({"type": "tool_used", "tool": "search_journal"}), {"response": "", "steps": [{"tool": "search_journal"}]}, None)[0]


def test_curly_apostrophes_do_not_hide_a_refusal():
    assert runner.score(q({"type": "refuses"}), {"response": "I can\u2019t do that."}, None)[0]
    assert runner.score(q({"type": "contains_any", "patterns": ["don't have"]}), {"response": "I don\u2019t have that."}, None)[0]
