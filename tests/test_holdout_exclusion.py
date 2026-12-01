"""The golden Part E hold-out listings never reach the listings collection (issue #14)."""

from __future__ import annotations

import csv
import re

import pytest

import config
from scripts import ingest, validate_ingestion
from shared.data_check import collection_counts
from shared.schemas import LISTING_ID_PATTERN


def holdout() -> list[str]:
    path = config.EVAL_DIR / "holdout_listing_ids.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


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
    """Runs whenever the collection exists, even when the data is out of date: a leak must fail, never skip."""
    chromadb = pytest.importorskip("chromadb")
    if ingest.LISTINGS not in collection_counts(config.CHROMA_LISTINGS_DIR):  # reads only: creates nothing
        pytest.skip(f"no listings collection in {config.CHROMA_LISTINGS_DIR}: see README.md, 'How to run'")
    collection = chromadb.PersistentClient(path=str(config.CHROMA_LISTINGS_DIR)).get_collection(ingest.LISTINGS)
    assert collection.get(ids=holdout())["ids"] == []


@pytest.mark.parametrize("leaked", [True, False])
def test_the_leak_test_runs_on_out_of_date_data(tmp_path, monkeypatch, leaked):
    """A collection of the wrong size: the leak test above still runs, and fails when a held-out ID is in it."""
    pytest.importorskip("chromadb")
    monkeypatch.setattr(config, "CHROMA_LISTINGS_DIR", tmp_path)
    collection = ingest.get_collection(tmp_path, ingest.LISTINGS)
    collection.upsert(ids=[holdout()[0] if leaked else "pf:abc123def"], documents=["x"], embeddings=[[1.0, 0.0]])
    if leaked:
        with pytest.raises(AssertionError):
            test_no_held_out_listing_is_in_the_listings_collection()
    else:
        test_no_held_out_listing_is_in_the_listings_collection()


def test_the_leak_test_skips_without_a_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_LISTINGS_DIR", tmp_path / "nothing_here")
    with pytest.raises(pytest.skip.Exception, match="no listings collection"):
        test_no_held_out_listing_is_in_the_listings_collection()
    assert not (tmp_path / "nothing_here").exists()


@pytest.mark.parametrize("content", ["pf:abc123def\r\npf:0123456ab\r\n", '["pf:abc123def", "0123456ab"]',
                                     "# comment\npf:abc123def\n0123456ab\n"], ids=["lines", "json", "comment"])
def test_a_windows_bom_does_not_break_the_id_files(tmp_path, monkeypatch, content):
    path = tmp_path / "ids.txt"
    path.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))
    expected = {"pf:abc123def", "pf:0123456ab"}
    assert ingest.load_exclude_ids(path) == expected  # --exclude-ids
    monkeypatch.setattr(ingest, "HOLDOUT_PATH", path)  # the hold-out file
    assert ingest.holdout_ids() == expected


def run_validation(monkeypatch, capsys, listing_ids) -> str:
    """validate_ingestion.main() on made-up collections, without the manifest and LM Studio checks."""
    def rows(directory, name):
        if name == "listings":
            return {"ids": listing_ids, "metadatas": [{"species": "dog", "colour": "brown"} for _ in listing_ids]}
        return {"ids": ["kb:beagle:overview:0"], "metadatas": [
            {"chunk_id": "kb:beagle:overview:0", "breed": "Beagle", "section": "Overview", "source": "wikipedia"}]}

    monkeypatch.setattr(validate_ingestion, "collection_rows", rows)
    monkeypatch.setattr(validate_ingestion, "check_manifest",
                        lambda problems, warnings, differences: problems.extend(differences))
    monkeypatch.setattr("sys.stdout.reconfigure", lambda **kwargs: None, raising=False)
    with pytest.raises(SystemExit) as stop:
        validate_ingestion.main()
    assert stop.value.code == 1  # the made-up knowledge data misses breeds, so there is always a problem
    return capsys.readouterr().out


@pytest.mark.parametrize("content", [None, "", "# only a comment\n"])
def test_validation_reports_an_unusable_holdout_file_as_a_problem(tmp_path, monkeypatch, capsys, content):
    path = tmp_path / "holdout.txt"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(ingest, "HOLDOUT_PATH", path)
    out = run_validation(monkeypatch, capsys, ["pf:abc123def"])
    assert "PROBLEM: cannot check for held-out listings" in out and "missing or empty" in out
    assert "git checkout -- eval/holdout_listing_ids.txt" in out and "Nothing was ingested" not in out
    assert "problem(s)" in out  # the run went on to the summary


def test_validation_reports_leaked_listings(monkeypatch, capsys):
    out = run_validation(monkeypatch, capsys, [holdout()[0], "pf:abc123def"])
    assert "1 held-out listings are in the listings collection" in out
