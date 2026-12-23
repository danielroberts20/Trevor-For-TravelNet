"""
Trevor — conversational AI query interface over TravelNet data.
FastAPI entrypoint.
"""

import sqlite3
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI #type: ignore
from fastapi.middleware.cors import CORSMiddleware #type: ignore

from api.chat import router as chat_router
from compute.manager import start_background_tasks
from retrieval.db_client import get_schema
from config import settings
from logging_config import configure_logging
from api.ingest import router as ingest_router
from api.journal import router as journal_router
from api.docs import router as docs_router
from api.insights import router as insights_router
from api.audit import router as audit_router
from api.evals import router as evals_router
import audit

configure_logging()
# chromadb 0.5.5 calls posthog.capture() with the old signature; with a newer posthog every client
# creation logs a harmless "Failed to send telemetry event" ERROR even though telemetry is disabled.
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
logger = logging.getLogger(__name__)


def _check_db() -> dict:
    """Verify travel.db is reachable and returns a row count as a sanity check."""
    try:
        from retrieval.db_client import open_readonly
        conn = open_readonly()
        cursor = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table';")
        table_count = cursor.fetchone()[0]
        conn.close()
        return {"status": "ok", "tables": table_count}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


def _check_chroma() -> dict:
    """Verify Chroma is reachable and the client can be instantiated."""
    try:
        import chromadb #type: ignore
        client = chromadb.PersistentClient(path=settings.chroma_path)
        collections = client.list_collections()
        return {"status": "ok", "collections": len(collections)}
    except Exception as e:
        return {"status": "error", "detail": str(e)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup checks and start background tasks."""
    logger.info("Trevor starting up...")
    logger.info(f"LLM provider: {settings.llm_provider}")
    logger.info(f"DB path: {settings.db_path}")
    logger.info(f"Chroma path: {settings.chroma_path}")

    db_status = _check_db()
    logger.info(f"DB check: {db_status}")

    chroma_status = _check_chroma()
    logger.info(f"Chroma check: {chroma_status}")

    # Load schema once; stored on app.state for the lifetime of the process
    app.state.db_schema = get_schema()

    app.state.startup_checks = {
        "db": db_status,
        "chroma": chroma_status,
    }

    audit.prune()
    start_background_tasks()

    yield

    logger.info("Trevor shutting down.")


app = FastAPI(
    title="Trevor",
    description="Conversational AI query interface over TravelNet data.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten for production
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router, prefix="/chat", tags=["chat"])
app.include_router(ingest_router, prefix="/ingest")
app.include_router(journal_router, prefix="/journal", tags=["journal"])
app.include_router(docs_router, prefix="/help", tags=["help"])   # POST /help/ask; /docs is FastAPI's own API page
app.include_router(insights_router, prefix="/insights", tags=["insights"])
app.include_router(audit_router, prefix="/audit", tags=["audit"])
app.include_router(evals_router, prefix="/evals", tags=["evals"])


@app.middleware("http")
async def audit_turns(request, call_next):
    """One audit record per request that used the LLM provider or the database (counts only, never content)."""
    if request.url.path in ("/health", "/docs", "/openapi.json") or request.url.path.startswith("/audit"):
        return await call_next(request)
    token = audit.begin(request.url.path)
    try:
        return await call_next(request)
    finally:
        audit.finish(token)

@app.get("/health")
async def health():
    """
    Health check endpoint.
    Returns Trevor's status plus results of startup dependency checks.
    """
    return {
        "status": "ok",
        "provider": settings.llm_provider,
        "checks": app.state.startup_checks,
        "schema_loaded": bool(app.state.db_schema),
    }