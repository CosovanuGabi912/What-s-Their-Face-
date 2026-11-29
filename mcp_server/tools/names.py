"""suggest_names (Part A, issue #14): names of the adoption listings most similar to the user's pet.

Retrieval: the listings collection is filtered by species (and colour, when given), the description is embedded
with config.EMBED_QUERY_PREFIX through LM Studio, and the names of the config.NAME_NEIGHBOURS_K closest listings
are counted. shared.names cleans them (shared with the stub), drops `exclude_names` and returns at most 10. When
fewer than 5 names are left, more listings are fetched (40, 80, ...) until there are enough or none remain.
The held-out listings of golden Part E are never in the collection (scripts/ingest.py).

Behaviour:
- Invalid arguments raise (shared.schemas.SuggestNamesInput rules: species "dog"/"cat", a colour from
  config.PET_COLOURS or None).
- A blank description returns no names.
- A broken setup (LM Studio not running, collection not ingested, any Chroma failure) raises a RuntimeError that
  says what failed.

As in knowledge.py, the Chroma client is cached: RESTART the MCP server after re-ingesting, or call reset_caches().
Never write to stdout (the MCP stdio stream); use logging.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

import config
from mcp_server.tools import knowledge
from shared.names import widening_suggestions
from shared.schemas import SuggestNamesInput, SuggestNamesOutput

log = logging.getLogger(__name__)

LISTINGS_COLLECTION = "listings"  # scripts/ingest.py


@lru_cache(maxsize=1)
def _collection():
    import chromadb

    if not (config.CHROMA_LISTINGS_DIR / "chroma.sqlite3").exists():  # PersistentClient would create an empty DB
        raise RuntimeError(f"No listings database in {config.CHROMA_LISTINGS_DIR}. Unzip the data from Part A "
                           "or run `python scripts/ingest.py --all` (see the README, 'How to run').")
    client = chromadb.PersistentClient(path=str(config.CHROMA_LISTINGS_DIR))
    try:
        return client.get_collection(LISTINGS_COLLECTION)
    except Exception as error:  # noqa: BLE001 - chromadb raises different errors by version
        if knowledge._is_not_found(error):
            raise RuntimeError(f"Collection {LISTINGS_COLLECTION!r} not found in {config.CHROMA_LISTINGS_DIR}: run "
                               "`python scripts/ingest.py --collection listings`.") from error
        raise RuntimeError(f"Cannot open collection {LISTINGS_COLLECTION!r} in {config.CHROMA_LISTINGS_DIR}: "
                           f"{error}") from error


def reset_caches() -> None:
    """Forget the cached collection (after re-ingesting, and in tests)."""
    _collection.cache_clear()


def suggest_names(species: str, colour: Optional[str], description: str,
                  exclude_names: Optional[list[str]] = None) -> SuggestNamesOutput:
    """The most frequent names among the listings most similar to `description`, same species and colour."""
    args = SuggestNamesInput(species=species, colour=colour, description=description, exclude_names=exclude_names)
    text = args.description.strip()
    if not text:
        return SuggestNamesOutput(names=[])

    collection = _collection()
    embedding = knowledge._embed(text)  # same model, prefix and error messages as search_knowledge
    where: dict = {"species": args.species}
    if args.colour:  # Chroma needs $and for two conditions
        where = {"$and": [where, {"colour": args.colour}]}

    def closest(count: int) -> list[tuple[str, str]]:
        try:
            result = collection.query(query_embeddings=[embedding], n_results=count, where=where,
                                      include=["metadatas"])
        except Exception as error:  # noqa: BLE001
            raise RuntimeError(f"The search in collection {LISTINGS_COLLECTION!r} failed: {error}. If this is a "
                               f"vector size error, load {config.EMBED_MODEL_ID!r} (nomic-embed-text-v1.5 "
                               "Q4_K_M).") from error
        return [(meta["name"], meta["listing_id"]) for meta in result["metadatas"][0]]

    names = widening_suggestions(closest, args.exclude_names)
    log.info("suggest_names: species=%s colour=%s -> names %s", args.species, args.colour,
             [item.name for item in names])
    return SuggestNamesOutput(names=names)
