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
from api.auth_key import key_ok
from ingestion.journal.entries import upsert_entries
from ingestion.journal.ingest import ingest_from_zip
from ingestion.photos import upsert_photos
from ingestion.docs import upsert_docs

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
    delete_ids: list[str] = []   # entries the owner hid from Trevor: drop their documents now


class PhotoIn(BaseModel):
    """The description of one VISIBLE photo, as written by TravelNet's photo-description batch."""
    model_config = ConfigDict(extra="ignore")
    photo_id: int
    local_date: str
    summary: str
    taken_at: Optional[str] = None
    town: Optional[str] = None
    country: Optional[str] = None
    place_type: Optional[str] = None
    group: Optional[str] = None
    occasion: Optional[str] = None
    keywords: list[str] = []
    model: Optional[str] = None
    prompt_version: Optional[str] = None


class PhotosRequest(BaseModel):
    photos: list[PhotoIn]
    reconcile: bool = False   # True: `photos` is the complete visible set; delete anything else


class DocSectionIn(BaseModel):
    """One section of the PUBLIC docs, as split by TravelNet's nightly docs flow."""
    model_config = ConfigDict(extra="ignore")
    id: str
    title: str
    url: str
    text: str
    page: Optional[str] = None
    service: Optional[str] = None
    last_verified: Optional[str] = None


class DocsRequest(BaseModel):
    sections: list[DocSectionIn]
    reconcile: bool = False   # True: `sections` is the complete public set; delete anything else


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
    if not key_ok(x_api_key, settings.trevor_api_key):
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
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    try:
        result = await upsert_entries([e.model_dump() for e in request.entries], request.reconcile, request.delete_ids)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    logger.info("Journal entries ingested: %s", result)
    return {"status": "ok", **result}


@router.post("/photos")
async def ingest_photos(request: PhotosRequest, x_api_key: str = Header(default="")):
    """Called by TravelNet after a photo-description batch, nightly with reconcile=true, and after a photo is
    hidden or deleted (reconcile), so the index only ever holds visible photos."""
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    try:
        result = await upsert_photos([p.model_dump() for p in request.photos], request.reconcile)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    logger.info("Photo descriptions ingested: %s", result)
    return {"status": "ok", **result}


@router.post("/docs")
async def ingest_docs(request: DocsRequest, x_api_key: str = Header(default="")):
    """Called nightly by TravelNet with the complete public docs set (reconcile=true)."""
    if not key_ok(x_api_key, settings.trevor_api_key):
        raise HTTPException(status_code=401, detail="Unauthorised")
    try:
        result = await upsert_docs([s.model_dump() for s in request.sections], request.reconcile)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    logger.info("Doc sections ingested: %s", result)
    return {"status": "ok", **result}
