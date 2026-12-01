"""Tests for shared/data_check.py: the cheap local-data check used at server start, by tests and by validation."""

from __future__ import annotations

import json
import logging

import pytest

import config
from shared import data_check
from tests.data_guard import require_current_data

MANIFEST = {"source_commit": {"commit": "abcdef0123456789"},
            "chunk_counts": {"knowledge": 2, "knowledge_90w": 1, "listings": 3}}


@pytest.fixture
def local_data(tmp_path, monkeypatch):
    """Small real Chroma databases that match MANIFEST."""
    chromadb = pytest.importorskip("chromadb")
    manifest = tmp_path / "ingestion_manifest.json"
    manifest.write_text(json.dumps(MANIFEST), encoding="utf-8")
    monkeypatch.setattr(data_check, "MANIFEST_PATH", manifest)
    collections = {}
    for name, setting in data_check.COLLECTIONS.items():
        directory = tmp_path / setting.lower()
        monkeypatch.setattr(config, setting, directory)
        collection = chromadb.PersistentClient(path=str(directory)).get_or_create_collection(name)
        ids = [f"{name}-{i}" for i in range(MANIFEST["chunk_counts"][name])]
        collection.upsert(ids=ids, documents=ids, embeddings=[[1.0, 0.0] for _ in ids])
        collections[name] = collection
    return collections


def test_matching_data_gives_no_message(local_data):
    assert data_check.data_mismatch() is None
    require_current_data("knowledge", "listings")  # does not skip


def test_out_of_date_data_names_the_zip_and_the_readme(local_data):
    local_data["listings"].delete(ids=["listings-0"])
    message = data_check.data_mismatch()
    assert message.startswith("MISMATCH")
    assert "listings: 2 chunks, the manifest has 3" in message and "knowledge:" not in message
    assert "data_abcdef0.zip" in message and "README.md, 'Updating to a new data zip'" in message
    assert data_check.data_mismatch(["knowledge"]) is None  # only the collections a test needs
    with pytest.raises(pytest.skip.Exception, match="data_abcdef0.zip"):
        require_current_data("listings")


def test_a_missing_database_is_a_mismatch_and_is_not_created(local_data, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_LISTINGS_DIR", tmp_path / "nothing_here")
    assert "listings: missing" in data_check.data_mismatch()
    assert not (tmp_path / "nothing_here").exists()


def test_server_warning_is_logged(local_data, caplog):
    local_data["knowledge"].delete(ids=["knowledge-0"])
    with caplog.at_level(logging.WARNING, logger="shared.data_check"):
        data_check.warn_if_out_of_date()
    assert "data_abcdef0.zip" in caplog.text


@pytest.mark.parametrize("broken", ["no manifest", "bad manifest", "bad database"])
def test_a_check_that_cannot_run_never_raises(local_data, tmp_path, monkeypatch, caplog, broken):
    if broken == "no manifest":
        monkeypatch.setattr(data_check, "MANIFEST_PATH", tmp_path / "none.json")
    elif broken == "bad manifest":
        data_check.MANIFEST_PATH.write_text("{}", encoding="utf-8")
    else:
        directory = tmp_path / "broken"
        directory.mkdir()
        (directory / "chroma.sqlite3").write_text("not a database", encoding="utf-8")
        monkeypatch.setattr(config, "CHROMA_LISTINGS_DIR", directory)
    data_check.warn_if_out_of_date()
    assert "could not compare" in caplog.text


@pytest.mark.parametrize("unreadable", ["CHROMA_KNOWLEDGE_DIR", "CHROMA_LISTINGS_DIR"])
def test_an_unreadable_database_does_not_hide_other_mismatches(local_data, tmp_path, monkeypatch, caplog, unreadable):
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / "chroma.sqlite3").write_text("not a database", encoding="utf-8")
    monkeypatch.setattr(config, unreadable, directory)
    other = "listings" if unreadable == "CHROMA_KNOWLEDGE_DIR" else "knowledge"
    local_data[other].delete(ids=[f"{other}-0"])
    message = data_check.data_mismatch()
    assert message and f"{other}:" in message and "data_abcdef0.zip" in message
    assert "could not compare the collection" in caplog.text


STEPS = ["git pull", "delete", "team chat", "unzip it into data/", "validate_ingestion.py"]


def test_the_message_gives_the_update_steps_in_order():
    message = data_check.mismatch_message(MANIFEST, ["listings: missing"])
    steps = message[message.index("(1)"):]
    assert [steps.index(text) for text in STEPS] == sorted(steps.index(text) for text in STEPS)
    assert "data/chroma_knowledge/" in steps and "data/chroma_listings/" in steps
    assert "data_abcdef0.zip from Gabi (Part A)" in steps and "must say OK" in steps


def test_the_readme_has_the_same_steps():
    readme = (config.ROOT / "README.md").read_text(encoding="utf-8")
    section = readme.split("#### Updating to a new data zip", 1)[1].split("### Rebuild path", 1)[0]
    positions = [section.index(text) for text in ["git pull", "Delete", "team chat", "Unzip it into `data/`",
                                                  "validate_ingestion.py"]]
    assert positions == sorted(positions)
    assert "data/chroma_knowledge/" in section and "data/chroma_listings/" in section


def test_no_download_link_in_the_message_or_the_readme():
    """The data may not be redistributed: its Drive link stays in the team chat."""
    message = data_check.mismatch_message(MANIFEST, ["listings: missing"])
    assert "http" not in message
    readme = (config.ROOT / "README.md").read_text(encoding="utf-8").casefold()
    assert "drive.google" not in readme and "docs.google" not in readme


def test_the_committed_manifest_gives_a_zip_name():
    manifest = data_check.load_manifest()
    assert data_check.expected_zip(manifest) == f"data_{manifest['source_commit']['commit'][:7]}.zip"
