"""
Apple Journal export → TravelNet.

TravelNet's journal_entries table is the source of truth, and Chroma is derived
from it (see entries.py). So this module no longer embeds anything: it parses an
Apple Journal export (the HTML parser lives here), folds the template fields into
the entry text, and sends the entries to TravelNet's import endpoint. TravelNet
stores them idempotently (keyed on the filename), resolves mood from HealthKit,
and pushes them back to Trevor's /ingest/entries for indexing.

Usage:
    python -m ingestion.journal.ingest --input /path/to/export.zip --zip
    python -m ingestion.journal.ingest --input /path/to/export_dir

Entries before the first period's start (TravelNet's `periods` table), and entries without prose, are skipped.
If the periods cannot be read, no date filter is applied.
"""

import argparse
import asyncio
import logging
import tempfile
import zipfile
from pathlib import Path

import httpx

from ingestion.journal.parse import JournalEntry, parse_entry
from config import settings
from retrieval.periods import first_period_start

logger = logging.getLogger(__name__)

_EMPTY = {"", "none", "n/a", "na", "-", "nothing", "no"}

# Template one-liners that have no column of their own are folded into the text,
# where they are embedded and searchable.
_FOLDED = (
    ("Best moment", "best_moment"), ("Low moment", "low_moment"),
    ("Who with", "who_with"), ("Transport", "transport"), ("Rough spend", "rough_spend"),
)


def _meaningful(v) -> bool:
    return bool(v) and str(v).strip().lower() not in _EMPTY


def entry_text(entry: JournalEntry) -> str:
    lines = [f"{label}: {getattr(entry, attr).strip()}"
             for label, attr in _FOLDED if _meaningful(getattr(entry, attr))]
    return "\n\n".join(p for p in (entry.journal_prose, "\n".join(lines)) if p)


def to_import_payload(entry: JournalEntry) -> dict:
    loc, w, mood = entry.location, entry.weather, entry.mood
    enrichment: dict = {}
    if loc:
        enrichment["location"] = {k: v for k, v in {
            "town": loc.town or loc.city, "city": loc.city, "country": loc.country,
            "latitude": loc.latitude, "longitude": loc.longitude}.items() if v is not None}
    if w:
        enrichment["weather"] = {k: v for k, v in {
            "temp_c": w.temp_c, "max_c": w.max_c, "min_c": w.min_c, "condition": w.condition}.items()
            if v is not None}
    if mood and (mood.labels or mood.associations):
        enrichment["mood"] = {"labels": mood.labels, "associations": mood.associations}
    return {
        "import_key": Path(entry.filename).stem,
        "ts_utc": entry.timestamp_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "local_date": entry.timestamp_local.date().isoformat(),
        "utc_offset": entry.utc_offset_str,
        "text": entry_text(entry),
        "rating": entry.day_rating_raw,
        "energy": entry.energy,
        "tags": ", ".join(entry.tags) if entry.tags else None,
        "latitude": loc.latitude if loc else None,
        "longitude": loc.longitude if loc else None,
        "enrichment": enrichment,
    }


async def send_to_travelnet(payloads: list[dict]) -> dict:
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{settings.travelnet_url}/upload/journal/import",
            json={"entries": payloads},
            headers={"Authorization": f"Bearer {settings.trevor_api_key}"},
        )
    resp.raise_for_status()
    return resp.json()


async def ingest_from_zip(zip_path: Path) -> dict:
    """Extract zip to a temp directory and import. Cleans up after."""
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        return await ingest(Path(tmp))


async def ingest(input_dir: Path) -> dict:
    # Support both structured (Entries/ subdir) and flat layouts
    entries_dir = input_dir / "Entries"
    if not entries_dir.exists():
        entries_dir = input_dir  # flat zip — all files in root
    resources_dir = input_dir / "Resources"
    if not resources_dir.exists():
        resources_dir = input_dir  # flat zip — JSON sidecars alongside HTML

    # Exclude index.html which Apple Journal includes as a TOC
    html_files = [f for f in sorted(entries_dir.glob("*.html")) if f.stem != "index"]
    if not html_files:
        raise FileNotFoundError(f"No .html files found in {entries_dir}")

    payloads: list[dict] = []
    excluded = 0
    record_start = first_period_start()      # ISO date or None (then nothing is dropped by date)
    for html_path in html_files:
        try:
            entry = parse_entry(html_path, resources_dir)
        except ValueError as e:
            logger.info(f"SKIP {html_path.name}: {e}")
            excluded += 1
            continue
        except Exception as e:
            logger.error(f"ERROR {html_path.name}: {type(e).__name__}: {e}")
            excluded += 1
            continue

        if record_start and entry.timestamp_local.date().isoformat() < record_start:
            excluded += 1
            continue
        if not entry.journal_prose:
            logger.info(f"SKIP {html_path.name}: no journal prose")
            excluded += 1
            continue
        payloads.append(to_import_payload(entry))

    logger.info(f"Sending {len(payloads)} entries to TravelNet ({excluded} excluded)")
    result = await send_to_travelnet(payloads) if payloads else {"received": 0, "inserted": 0, "skipped": 0}
    logger.info(f"TravelNet import: {result}")
    return {**result, "excluded": excluded}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Import an Apple Journal export into TravelNet's journal_entries (and so Trevor).")
    parser.add_argument("--input", required=True,
        help="Path to the export directory (Entries/ and Resources/), or a zip with --zip")
    parser.add_argument("--zip", dest="use_zip", action="store_true",
        help="Treat --input as a zip file path rather than a directory")
    args = parser.parse_args()

    if args.use_zip:
        asyncio.run(ingest_from_zip(Path(args.input)))
    else:
        asyncio.run(ingest(Path(args.input)))
