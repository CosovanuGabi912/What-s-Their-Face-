"""The golden Part E hold-out listings never reach the listings collection (issue #14)."""

from __future__ import annotations

import csv
import re

import pytest

import config
from scripts import ingest
from shared.schemas import LISTING_ID_PATTERN


def holdout() -> list[str]:
    path = config.EVAL_DIR / "holdout_listing_ids.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_holdout_file_has_50_listing_ids():
    ids = holdout()
    assert len(ids) == len(set(ids)) == 50
    assert all(re.match(LISTING_ID_PATTERN, i) for i in ids)


def test_holdout_is_excluded_by_default_and_extra_ids_are_added(tmp_path):
    assert ingest.held_out_ids() == set(holdout())
    extra = tmp_path / "extra.txt"
    extra.write_text("abc123def\n", encoding="utf-8")
    assert ingest.held_out_ids(extra) == set(holdout()) | {"pf:abc123def"}


@pytest.mark.parametrize("content", [None, "", "# only a comment\n"])
def test_a_missing_or_empty_holdout_file_stops_ingestion(tmp_path, monkeypatch, content):
    path = tmp_path / "holdout.txt"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(ingest, "HOLDOUT_PATH", path)
    with pytest.raises(SystemExit):
        ingest.held_out_ids()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class FakeEmbedder:
    def embed(self, documents):
        return [[1.0, 0.0] for _ in documents]


def test_ingestion_skips_held_out_listings_and_deletes_old_ones(tmp_path, monkeypatch):
    """Without any --exclude-ids: a held-out listing in the raw data is not added, one already stored is removed."""
    pytest.importorskip("chromadb")
    held, kept = holdout()[0], "pf:abc123def"
    raw = tmp_path / "petfinder"
    raw.mkdir()
    write_csv(raw / "breed_labels.csv", [{"BreedID": "1", "BreedName": "Beagle"}])
    write_csv(raw / "color_labels.csv", [{"ColorID": "2", "ColorName": "Brown"}])
    write_csv(raw / "train.csv", [
        {"PetID": listing_id.removeprefix("pf:"), "Name": "Rocky", "Type": "1", "Quantity": "1", "Color1": "2",
         "Breed1": "1", "MaturitySize": "2", "Age": "3", "Description": "friendly"} for listing_id in (held, kept)])
    monkeypatch.setattr(ingest, "PETFINDER_DIR", raw)
    monkeypatch.setattr(config, "CHROMA_LISTINGS_DIR", tmp_path / "chroma")
    collection = ingest.get_collection(tmp_path / "chroma", ingest.LISTINGS)
    collection.upsert(ids=[held], documents=["old"], metadatas=[{"name": "Rocky"}], embeddings=[[1.0, 0.0]])

    ingest.ingest_listings(FakeEmbedder())

    assert collection.get()["ids"] == [kept]


def test_no_held_out_listing_is_in_the_listings_collection():
    chromadb = pytest.importorskip("chromadb")
    if not (config.CHROMA_LISTINGS_DIR / "chroma.sqlite3").exists():
        pytest.skip(f"no listings database in {config.CHROMA_LISTINGS_DIR}: run scripts/ingest.py --all")
    collection = chromadb.PersistentClient(path=str(config.CHROMA_LISTINGS_DIR)).get_collection("listings")
    assert collection.count() > 10_000
    assert collection.get(ids=holdout())["ids"] == []
