"""Tests for mcp_server/tools/names.py and shared/names.py (issue #14).

Two layers:
    - offline tests on a small temporary Chroma collection with made-up 2-D vectors (no LM Studio, no data);
    - live tests on the real listings collection and LM Studio: skipped, with the reason, when either is missing.
"""

from __future__ import annotations

import csv

import pytest
from pydantic import ValidationError

import config
from mcp_server.tools import knowledge, names, stubs
from shared import names as shared_names
from shared.breeds import aliases, load_breeds_map
from shared.names import clean_name, name_suggestions
from shared.schemas import SuggestNamesOutput

REAL_BREED_LABELS = shared_names.BREED_LABELS_PATH  # before the fixture below points the module elsewhere


LABELS = ["Schnauzer", "Persian", "Domestic Short Hair", "Australian Cattle Dog/Blue Heeler",
          "Sphynx (hairless cat)", "Mixed Breed"]


@pytest.fixture(autouse=True)
def breed_labels(tmp_path_factory, monkeypatch):
    """A small stand-in for PetFinder's breed_labels.csv, so the tests do not depend on the raw data."""
    path = tmp_path_factory.mktemp("petfinder") / "breed_labels.csv"
    path.write_text("BreedID,Type,BreedName\n" + "".join(f'{i},1,"{name}"\n' for i, name in enumerate(LABELS, 1)),
                    encoding="utf-8")
    monkeypatch.setattr(shared_names, "BREED_LABELS_PATH", path)
    return path


# --- Name cleaning ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw, shown", [
    ("BLUE", "Blue"),
    ("blue", "Blue"),
    ("bLUE", "Blue"),
    ("  mr   fluffy ", "Mr Fluffy"),
    ("Max.", "Max"),
    ("McKenzie", "McKenzie"),
    ("T-REX", "T-Rex"),
    ("o'malley", "O'malley"),
    ("Mr. Bean", "Mr. Bean"),
    ("Andy", "Andy"),  # "and" is only rejected as a whole word
    ("Zoë", "Zoë"),
    ("ZOË", "Zoë"),
    ("zoe\u0308", "Zoë"),  # the accent typed as a separate character
    ("André", "André"),
    ("Chloé Bean", "Chloé Bean"),
    ("Baby", "Baby"),
    ("Brownie", "Brownie"),
    ("Goldie", "Goldie"),
    ("Black Beauty", "Black Beauty"),
    ("Coco Dog", "Coco Dog"),
    ("Kitty", "Kitty"),
    ("Baby Girl", "Baby Girl"),
    ("BLACK", "Black"),
    ("grey", "Grey"),
    ("Gray", "Gray"),
    ("Golden", "Golden"),
    ("Black White", "Black White"),
    ("Friendly Max", "Friendly Max"),
    ("Ginger Boy", "Ginger Boy"),
])
def test_clean_name_uses_normal_capitalisation(raw, shown):
    assert clean_name(raw) == shown


@pytest.mark.parametrize("raw", [
    "BLUE / POPO",
    "Baby/Bubbles",
    "Tom & Jerry",
    "Polo And Vincci",
    "polo and vincci",
    "Rocky+Bella",
    "Rocky, Bella",
    "Jessy (Golden Retriever)",
    "Coco [reserved]",
    "Amber （単眼）",
    "Female - Unique Eye Colour",
    "Lemon - Toilet Trained",
    "Puppy 2",
    "D133",
    "Puppy For Adoption..URGENT!!",
    "Urgent Adoption",
    "Looking For Good Home",
    "Big George: Good Watchdog",
    "$ To Be Named $",
    "♥ Emma ♥",
    "Brownie ãƒ–ãƒ©",
    "æœ",  # wrongly encoded text made of letters only
    "Zo×",
    "Schnauzer",
    "PERSIAN",
    "Persian Kitten",
    "Black Persian",
    "Domestic Short Hair",
    "Blue Heeler",
    "Sphynx",
    "Calm",
    "Healthy",
    "HANDSOME",
    "Cute",
    "Friendly",
    "Mixed Breed",
    "Mixed Breed Pup",
    "Handsome Boy",
    "Cute Puppy",
    "Calm Friendly",
    "Cute White Kitten",
    "Healthy Beagle",
    "Puppy",
    "kittens",
    "Dog",
    "CAT",
    "Male",
    "Female",
    "Male Puppy",
    "Black Puppy",
    "Grey Cat",
    "Boy",
    "Girl Girl",
    "Brown Boy",
    "german shepherd",
    "Golden Retriever",
    "Löwchen",
    "Beagle Puppy",
    "Female Poodle",
    "?",
    "X",
    "",
])
def test_clean_name_rejects_lists_notes_descriptions_and_broken_text(raw):
    assert clean_name(raw) is None


def test_every_breeds_map_spelling_is_rejected():
    spellings = [name for display, entry in load_breeds_map().items() for name in (display, *aliases(entry))]
    assert [name for name in spellings if clean_name(name) is not None] == []


def test_every_petfinder_colour_is_a_name():
    assert [colour for colour in [*config.PET_COLOURS, "grey"] if clean_name(colour) is None] == []


def test_without_breed_labels_breeds_map_still_applies_and_a_warning_is_logged(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(shared_names, "BREED_LABELS_PATH", tmp_path / "missing.csv")
    assert clean_name("Beagle") is None
    assert clean_name("Persian") == "Persian"
    assert "missing.csv is missing" in caplog.text


def test_every_breed_in_the_real_breed_labels_is_rejected(monkeypatch):
    if not REAL_BREED_LABELS.exists():
        pytest.skip(f"{REAL_BREED_LABELS} is missing: run scripts/download_petfinder.py")
    monkeypatch.setattr(shared_names, "BREED_LABELS_PATH", REAL_BREED_LABELS)
    with REAL_BREED_LABELS.open(encoding="utf-8", newline="") as file:
        labels = [row["BreedName"] for row in csv.DictReader(file)]
    assert len(labels) > 300
    assert [name for name in [*labels, "Schnauzer", "Persian"] if clean_name(name) is not None] == []


# --- Counting ---------------------------------------------------------------------------------------------
NEIGHBOURS = [("Luna", "pf:1"), ("BLUE", "pf:2"), ("Tom & Jerry", "pf:3"), ("blue", "pf:4"), ("Max", "pf:5"),
              ("max ", "pf:6"), ("Blue.", "pf:7"), ("Blue (male)", "pf:8"), ("Blue", "pf:9")]


def test_spellings_of_one_name_are_counted_together_and_ties_keep_similarity_order():
    result = name_suggestions(NEIGHBOURS)
    assert [(n.name, n.count) for n in result] == [("Blue", 4), ("Max", 2), ("Luna", 1)]
    assert result[0].example_listing_ids == ["pf:2", "pf:4", "pf:7"]  # 3 examples, most similar first
    assert [n.name for n in name_suggestions([("Zed", "pf:1"), ("Abby", "pf:2")])] == ["Zed", "Abby"]


@pytest.mark.parametrize("excluded", ["Blue", "BLUE", " blue. "])
def test_exclude_names_in_any_spelling(excluded):
    assert [n.name for n in name_suggestions(NEIGHBOURS, [excluded])] == ["Max", "Luna"]


def test_at_most_ten_names():
    many = [(f"Name{chr(65 + i)}", f"pf:{i}") for i in range(15)]
    assert len(name_suggestions(many)) == 10


# --- Offline: the real tool and the stub ------------------------------------------------------------------
LISTINGS = [  # id, name, species, colour, vector (distance to the query vector [1, 0] grows down the list)
    ("pf:a1", "ROCKY", "dog", "brown", [1.0, 0.0]),
    ("pf:a2", "Bella", "dog", "brown", [0.99, 0.14]),
    ("pf:a3", "bella", "dog", "brown", [0.98, 0.2]),
    ("pf:a4", "Max & Ruby", "dog", "brown", [0.95, 0.31]),
    ("pf:a5", "Shadow", "dog", "black", [0.9, 0.44]),
    ("pf:a6", "Mimi", "cat", "brown", [0.8, 0.6]),
]


@pytest.fixture
def small_db(tmp_path, monkeypatch):
    chromadb = pytest.importorskip("chromadb")
    collection = chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection(
        "listings", metadata={"hnsw:space": "cosine"})
    collection.upsert(ids=[row[0] for row in LISTINGS], documents=[f"listing {row[0]}" for row in LISTINGS],
                      metadatas=[{"listing_id": row[0], "name": row[1], "species": row[2], "colour": row[3]}
                                 for row in LISTINGS],
                      embeddings=[row[4] for row in LISTINGS])
    monkeypatch.setattr(names, "_collection", lambda: collection)
    monkeypatch.setattr(knowledge, "_embed", lambda text: [1.0, 0.0])
    return collection


def shown(output: SuggestNamesOutput) -> list[tuple[str, int]]:
    return [(item.name, item.count) for item in output.names]


def test_species_and_colour_filter_with_cleaned_names(small_db):
    out = names.suggest_names("dog", "brown", "calm dog")
    assert shown(out) == [("Bella", 2), ("Rocky", 1)]
    assert out.names[0].example_listing_ids == ["pf:a2", "pf:a3"]
    assert small_db.get(ids=["pf:a1"])["metadatas"][0]["name"] == "ROCKY"  # the stored data is not changed


def test_no_colour_means_every_colour_of_the_species(small_db):
    assert shown(names.suggest_names("dog", None, "calm dog")) == [("Bella", 2), ("Rocky", 1), ("Shadow", 1)]
    assert shown(names.suggest_names("cat", None, "calm cat")) == [("Mimi", 1)]


def test_only_the_closest_listings_are_counted(small_db, monkeypatch):
    monkeypatch.setattr(config, "NAME_NEIGHBOURS_K", 1)
    assert shown(names.suggest_names("dog", None, "calm dog")) == [("Rocky", 1)]


def test_real_tool_excludes_names(small_db):
    assert shown(names.suggest_names("dog", "brown", "calm dog", exclude_names=["BELLA"])) == [("Rocky", 1)]


def test_a_filter_that_matches_nothing_returns_no_names(small_db):
    assert names.suggest_names("cat", "white", "calm cat").names == []


def test_stub_applies_the_same_name_rules(monkeypatch):
    monkeypatch.setitem(stubs._NEIGHBOURS, "dog", [(row[1], row[0]) for row in LISTINGS])
    out = stubs.suggest_names("dog", None, "calm dog", exclude_names=["shadow"])
    assert shown(out) == [("Bella", 2), ("Rocky", 1), ("Mimi", 1)]


@pytest.mark.parametrize("tool", ["real", "stub"])
def test_stub_and_real_tool_skip_descriptions_and_keep_accented_names(tool, small_db, monkeypatch):
    listed = ["Black Puppy", "Male Puppy", "Beagle", "ZOË", "Persian", "Baby", "zoë", "Cute", "Grey"]
    rows = [(f"pf:b{i}", name) for i, name in enumerate(listed)]
    if tool == "stub":
        monkeypatch.setitem(stubs._NEIGHBOURS, "dog", [(name, listing_id) for listing_id, name in rows])
        output = stubs.suggest_names("dog", None, "x")
    else:
        small_db.delete(ids=[row[0] for row in LISTINGS])
        small_db.upsert(ids=[row[0] for row in rows], documents=[row[1] for row in rows],
                        metadatas=[{"listing_id": i, "name": n, "species": "dog", "colour": "brown"} for i, n in rows],
                        embeddings=[[1.0, index / 10] for index in range(len(rows))])
        output = names.suggest_names("dog", None, "x")
    assert shown(output) == [("Zoë", 2), ("Baby", 1), ("Grey", 1)]


@pytest.mark.parametrize("tool", [names.suggest_names, stubs.suggest_names], ids=["real", "stub"])
def test_stub_and_real_tool_behave_the_same(tool, small_db):
    assert tool("dog", None, "x").names
    assert "Bella" not in [n.name for n in tool("dog", None, "x", exclude_names=[" bella "]).names]
    assert tool("dog", "brown", "   ").names == []
    for species, colour in (("hamster", None), ("dog", "purple")):
        with pytest.raises(ValidationError):
            tool(species, colour, "x")
        with pytest.raises(ValidationError):  # invalid arguments raise even with a blank description
            tool(species, colour, "")


def test_missing_database_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_LISTINGS_DIR", tmp_path)
    names.reset_caches()
    try:
        with pytest.raises(RuntimeError, match="ingest.py"):
            names.suggest_names("dog", None, "x")
        assert not list(tmp_path.iterdir())  # no empty database is created
    finally:
        names.reset_caches()


# --- Live: the real collection and LM Studio --------------------------------------------------------------
@pytest.fixture(scope="module")
def live():
    pytest.importorskip("chromadb")
    names.reset_caches()
    try:
        names._collection()
        knowledge._embed("connection check")
    except RuntimeError as error:
        pytest.skip(str(error))


def test_live_brown_dog_gets_names(live):
    out = names.suggest_names(species="dog", colour="brown", description="friendly and calm medium dog")
    assert 1 <= len(out.names) <= 10
    assert all(item.count >= 1 for item in out.names)
    assert all(clean_name(item.name) == item.name for item in out.names)


def test_live_excluded_names_do_not_come_back(live):
    first = names.suggest_names("dog", "brown", "friendly and calm medium dog")
    rejected = first.names[0].name
    again = names.suggest_names("dog", "brown", "friendly and calm medium dog", exclude_names=[rejected])
    assert rejected not in [item.name for item in again.names]
