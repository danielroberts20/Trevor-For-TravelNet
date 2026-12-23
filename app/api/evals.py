"""
POST /evals/weekly: run the weekly evaluation set and return the counts.

TravelNet calls this once a week. Only the weekly set can be run from here: the full set costs a few dollars and is run
by hand. The run is skipped once this month's evaluation spend reaches the budget, and only one can run at a time.
The response holds counts, question ids and cost, never questions or answers.
"""
import importlib.util
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException  # type: ignore
from starlette.concurrency import run_in_threadpool

from api.auth_key import key_ok
from config import settings

logger = logging.getLogger(__name__)

router = APIRouter()

EVALS_DIR = Path(os.environ.get("EVALS_DIR", "/evals"))
MONTHLY_BUDGET_USD = float(os.environ.get("EVAL_MONTHLY_BUDGET_USD", "4.0"))
WARN_FRACTION = 0.7
_running = threading.Lock()


def _load_runner():
    spec = importlib.util.spec_from_file_location("eval_runner", EVALS_DIR / "runner.py")
    if spec is None or not (EVALS_DIR / "runner.py").exists():
        raise HTTPException(status_code=503, detail="The evaluation files are not mounted")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def month_spend(results: Path) -> float:
    """USD spent by every saved run (by hand or scheduled) in the current UTC month."""
    total = 0.0
    for f in results.glob(f"{datetime.now(timezone.utc):%Y%m}*.json"):
        try:
            total += float(json.loads(f.read_text()).get("cost_usd", 0))
        except (ValueError, OSError, AttributeError):
            continue
    return total


def _weekly() -> dict:
    runner = _load_runner()
    spent = month_spend(runner.results_dir())
    base = {"month_budget_usd": MONTHLY_BUDGET_USD}
    if spent + runner.DEFAULT_CAP_WEEKLY > MONTHLY_BUDGET_USD:
        return {**base, "skipped": "monthly evaluation budget reached", "month_spend_usd": round(spent, 2)}
    record = runner.run_set(key=settings.trevor_api_key, db=settings.db_path, full=False)
    spent += record["cost_usd"]
    return {**base,
            "passed": record["passed"], "total": record["total"], "selected": record["selected"],
            "failed": [r["id"] for r in record["results"] if not r["passed"]], "stopped": record["stopped"],
            "cost_usd": record["cost_usd"], "month_spend_usd": round(spent, 2),
            "budget_warning": spent >= WARN_FRACTION * MONTHLY_BUDGET_USD, "prompt": record["prompt"]}


@router.post("/weekly")
async def weekly(x_api_key: str = Header(default="")):
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    if not _running.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An evaluation is already running")
    try:
        result = await run_in_threadpool(_weekly)     # the runner calls /chat on this server: keep the loop free
    finally:
        _running.release()
    logger.info("Weekly evaluation: %s", {k: v for k, v in result.items() if k != "failed"})
    return result
