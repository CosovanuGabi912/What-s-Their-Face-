"""Cheap check that the local ChromaDB data is the one data/ingestion_manifest.json describes.

Only the number of chunks in each collection is compared, read straight from Chroma's SQLite files (read-only,
without importing chromadb), so the MCP server can run it at every start and tests can use it to skip.
scripts/validate_ingestion.py is the full check (raw files, held-out listings, embedding model). All three use
mismatch_message(), which names the data zip to get.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Iterable, Optional

import config

log = logging.getLogger(__name__)

MANIFEST_PATH = config.DATA_DIR / "ingestion_manifest.json"
# collection -> the config setting with its directory (read at call time)
COLLECTIONS = {"knowledge": "CHROMA_KNOWLEDGE_DIR", "knowledge_90w": "CHROMA_KNOWLEDGE_DIR",
               "listings": "CHROMA_LISTINGS_DIR"}


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def expected_zip(manifest: dict) -> str:
    """The name of the team's data zip: data_<first 7 characters of the commit the data was built from>.zip."""
    commit = (manifest.get("source_commit") or {}).get("commit")
    return f"data_{commit[:7]}.zip" if commit else "data_<commit>.zip"


def mismatch_message(manifest: dict, differences: Iterable[str]) -> str:
    return (f"MISMATCH the local data does not match data/ingestion_manifest.json ({'; '.join(differences)}). "
            "To update it, stop the app and the MCP server, then: "
            "(1) git pull; "
            "(2) delete the old data/chroma_knowledge/ and data/chroma_listings/ folders (unzipping on top of them can "
            "mix old and new files); "
            f"(3) get the new {expected_zip(manifest)} from Gabi (Part A) via the team chat (after the pull, the name "
            "in this message may have changed: run the check again); "
            "(4) unzip it into data/; "
            "(5) run `python scripts/validate_ingestion.py`, which must say OK. "
            "See README.md, 'Updating to a new data zip'.")


def collection_counts(directory: Path) -> dict[str, int]:
    """{collection name: number of chunks} of one Chroma directory; empty when it holds no database."""
    database = Path(directory) / "chroma.sqlite3"
    if not database.exists():
        return {}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as connection:
        return dict(connection.execute(
            "SELECT c.name, COUNT(e.id) FROM collections c "
            "JOIN segments s ON s.collection = c.id AND s.scope = 'METADATA' "
            "LEFT JOIN embeddings e ON e.segment_id = s.id GROUP BY c.name"))


def data_mismatch(collections: Iterable[str] = tuple(COLLECTIONS)) -> Optional[str]:
    """The mismatch message for these collections, or None when no difference from the manifest was found. Never
    raises: a collection that cannot be checked (an unreadable database) is logged and the others are still compared;
    without a readable manifest nothing can be compared."""
    try:
        manifest = load_manifest()
        expected_counts = manifest["chunk_counts"]
    except Exception as error:  # noqa: BLE001 - a check must never stop the server
        log.warning("could not compare the local data with %s: %s", MANIFEST_PATH, error)
        return None
    differences = []
    for name in collections:
        try:
            expected = expected_counts[name]
            actual = collection_counts(getattr(config, COLLECTIONS[name])).get(name)
        except Exception as error:  # noqa: BLE001
            log.warning("could not compare the collection %s with %s: %s", name, MANIFEST_PATH, error)
            continue
        if actual != expected:
            found = "missing" if actual is None else f"{actual} chunks"
            differences.append(f"{name}: {found}, the manifest has {expected}")
    return mismatch_message(manifest, differences) if differences else None


def warn_if_out_of_date() -> None:
    message = data_mismatch()
    if message:
        log.warning(message)
