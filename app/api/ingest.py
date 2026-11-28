"""
/ingest/journal endpoint.

Accepts a path to a pre-saved journal export zip on the shared /data volume.
Runs ingestion as a background task — returns immediately.
Called internally by TravelNet after saving an uploaded export.
"""
import logging
from pathlib import Path
from typing import Optional
from fastapi import APIRouter, BackgroundTasks, Header, HTTPException
from pydantic import BaseModel, ConfigDict
from config import settings
from ingestion.journal.entries import upsert_entries
from ingestion.journal.ingest import ingest_from_zip

logger = logging.getLogger(__name__)
router = APIRouter()


class EntryIn(BaseModel):
    """One journal entry as resolved by TravelNet (its journal_entries table is the source of truth)."""
    model_config = ConfigDict(extra="ignore")
    id: str
    text: str
    ts_utc: str
    local_date: str
    covers_start: str
    covers_end: str
    source: str
    provenance: str
    utc_offset: Optional[str] = None
    tz: Optional[str] = None
    lag_days: Optional[int] = None
    town: Optional[str] = None
    country: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    energy: Optional[int] = None
    rating: Optional[int] = None
    tags: Optional[str] = None
    valence: Optional[float] = None
    valence_source: Optional[str] = None
    valence_class: Optional[str] = None
    mood_labels: list[str] = []
    mood_associations: list[str] = []


class EntriesRequest(BaseModel):
    entries: list[EntryIn]
    reconcile: bool = False   # True: `entries` is the complete set; delete anything else


class IngestRequest(BaseModel):
    zip_path: str  # absolute path inside the container (shared /data volume)

def _run_ingestion(zip_path: Path) -> None:
    import asyncio
    try:
        logger.info("Starting journal ingestion from %s", zip_path)
        asyncio.run(ingest_from_zip(zip_path))
        logger.info("Journal ingestion complete")
    except Exception as e:
        logger.error("Journal ingestion failed: %s", e, exc_info=True)


@router.post("/journal")
async def ingest_journal(
    request: IngestRequest,
    background_tasks: BackgroundTasks,
    x_api_key: str = Header(default=""),
):
    if x_api_key != settings.trevor_api_key:
        raise HTTPException(status_code=401, detail="Unauthorised")

    zip_path = Path(request.zip_path)

    if not zip_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Zip file not found at {zip_path}"
        )

    if not zip_path.suffix == ".zip":
        raise HTTPException(status_code=400, detail="Path must point to a .zip file")

    background_tasks.add_task(_run_ingestion, zip_path)

    return {
        "status": "accepted",
        "zip_path": str(zip_path),
        "message": "Ingestion started in background",
    }


@router.post("/entries")
async def ingest_entries(request: EntriesRequest, x_api_key: str = Header(default="")):
    """Called by TravelNet when entries are saved (and nightly with reconcile=true)."""
    if x_api_key != settings.trevor_api_key:
        raise HTTPException(status_code=401, detail="Unauthorised")
    try:
        result = await upsert_entries([e.model_dump() for e in request.entries], request.reconcile)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    logger.info("Journal entries ingested: %s", result)
    return {"status": "ok", **result}
