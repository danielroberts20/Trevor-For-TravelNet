"""POST /evals/weekly: weekly set only, budgeted, counts only."""
import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException  # type: ignore

from api import evals as api

REPO_EVALS = Path(__file__).parent.parent / "evals"


@pytest.fixture
def runner(tmp_path):
    with patch.object(api, "EVALS_DIR", REPO_EVALS):
        module = api._load_runner()
    module.results_dir = lambda: tmp_path
    with patch.object(api, "_load_runner", lambda: module):
        yield module


def record(**kw):
    return {"passed": 1, "total": 2, "selected": 2, "stopped": "", "cost_usd": 0.3, "prompt": "abc",
            "results": [{"id": "a", "passed": True, "answer": "secret"}, {"id": "b", "passed": False, "answer": "secret"}], **kw}


def test_weekly_returns_counts_and_never_answers(runner):
    calls = []
    runner.run_set = lambda **kw: calls.append(kw) or record()
    out = api._weekly()
    assert out["passed"] == 1 and out["failed"] == ["b"] and calls[0]["full"] is False
    assert "secret" not in json.dumps(out)


def test_weekly_is_skipped_when_the_month_is_spent(runner):
    (runner.results_dir() / f"{datetime.now(timezone.utc):%Y%m}01T000000Z.json").write_text(json.dumps({"cost_usd": 3.5}))
    runner.run_set = lambda **kw: pytest.fail("must not run")
    assert "budget" in api._weekly()["skipped"]


def test_wrong_key_is_refused():
    import asyncio
    with pytest.raises(HTTPException) as e:
        asyncio.run(api.weekly(x_api_key="nope"))
    assert e.value.status_code == 401
