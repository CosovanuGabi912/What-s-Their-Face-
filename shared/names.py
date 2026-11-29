"""Turning listing names into name suggestions, shared by suggest_names and its stub (issue #14).

PetFinder names are free text typed by whoever posted the listing: "BLUE", "Polo And Vincci",
"Rocky(pomeranian Mix)", "Black Puppy", "Persian". The stored data stays as it is; the names are cleaned
here, when a tool returns them, so users only see something they could call a pet.

Breeds are recognised from data/breeds_map.json (dogs, in git) and PetFinder's breed_labels.csv (dogs and cats).
The second file is part of the raw PetFinder data, which may not be redistributed, so it is not in git: without it
a warning is logged and only the breeds_map spellings are skipped.
"""

from __future__ import annotations

import csv
import logging
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import config
from shared.breeds import normalise, to_display
from shared.schemas import NameSuggestion

log = logging.getLogger(__name__)

BREED_LABELS_PATH = config.DATA_DIR / "raw" / "petfinder" / "breed_labels.csv"

MAX_NAMES = 10       # names in one answer (issue #14)
MAX_NAME_WORDS = 3   # longer "names" are sentences ("Looking For Good Home")
MAX_EXAMPLE_IDS = 3  # listing IDs per name: enough to cite, short enough for the SLM's context

# Latin letters, with or without accents ("Zoë"), optionally joined by spaces, apostrophes, hyphens or periods.
# Everything else means several pets or a note: "/", "&", "+", ",", brackets, digits, "!", ":", "*", emoji.
_ACCENTED = "À-ÖØ-öø-ÿĀ-ſ"  # the gaps leave out the signs "×" and "÷"
_WORD = f"[A-Za-z{_ACCENTED}]+"
_PLAIN_NAME = re.compile(rf"{_WORD}(?:(?:\.\ ?|[ '’\-]){_WORD})*['’]?")
# Text saved with the wrong encoding turns one character into a run such as "æœ"; names rarely have two accented
# letters in a row.
_BROKEN_TEXT = re.compile(f"[{_ACCENTED}]{{2}}")
_NOTE_WORDS = {"and", "or", "adopt", "adoption", "urgent"}
# Words that describe a pet instead of naming it. "Baby" is not here: it is a real name.
# A colour alone is a fine name ("Grey", "Black"); next to one of these words or a breed it is a description.
_COLOUR_WORDS = {*config.PET_COLOURS, "grey", "gray"}
_PET_WORDS = {"puppy", "puppies", "pup", "pups", "kitten", "kittens", "dog", "dogs", "doggy", "cat", "cats",
              "male", "female", "boy", "girl"}
_DESCRIPTION_WORDS = {"calm", "healthy", "handsome", "cute", "friendly"}
_MIXED_BREED = re.compile(r"\bmixed breed\b")


def _capitalise(part: str) -> str:
    if part[:1].isupper() and not part.isupper():  # already written normally, including "McKenzie"
        return part
    return part.capitalize()  # "BLUE", "blue", "bLUE" -> "Blue"


@lru_cache(maxsize=4)
def _petfinder_breeds(path: Path) -> frozenset[str]:
    """Normalised breed names of breed_labels.csv, including each half of "Xoloitzcuintle/Mexican Hairless" and
    of "Sphynx (hairless cat)". Read once per process; empty, with a warning, when the file is missing."""
    try:
        with path.open(encoding="utf-8", newline="") as file:
            labels = [row["BreedName"] for row in csv.DictReader(file)]
    except FileNotFoundError:
        log.warning("%s is missing: cat breeds and PetFinder-only breed names are not filtered from name "
                    "suggestions. Get it from Part A or run scripts/download_petfinder.py.", path)
        return frozenset()
    spellings = [part for label in labels for part in (label, *re.split(r"[/()]", label))]
    return frozenset(filter(None, map(normalise, spellings)))


def _is_breed(text: str) -> bool:
    return bool(to_display(text)) or normalise(text) in _petfinder_breeds(BREED_LABELS_PATH)


def _is_description(text: str) -> bool:
    """True when the text describes a pet instead of naming it: a breed, or only words such as "puppy", "male" or
    "cute", possibly with a colour or a breed ("Black Puppy", "Cute Persian"). "Black", "Black Beauty" and
    "Coco Dog" can name a pet."""
    if _is_breed(text):
        return True
    words = [word for word in re.split(r"[ .\-]+", text.casefold()) if word]
    rest = [word for word in _MIXED_BREED.sub(" ", " ".join(words)).split()
            if word not in _PET_WORDS | _DESCRIPTION_WORDS]
    other = [word for word in rest if word not in _COLOUR_WORDS]
    if not other:  # only colours and describing words: a name only if it is nothing but colours
        return len(rest) < len(words)
    return _is_breed(" ".join(rest)) or _is_breed(" ".join(other))


def clean_name(raw: str) -> Optional[str]:
    """The name in normal capitalisation, or None when the text is not one pet's name."""
    text = " ".join(unicodedata.normalize("NFC", raw or "").split()).strip(" .-_")
    if len(text) < 2 or not _PLAIN_NAME.fullmatch(text) or _BROKEN_TEXT.search(text):
        return None
    words = text.split()
    if len(words) > MAX_NAME_WORDS or any(word.casefold().strip(".") in _NOTE_WORDS for word in words):
        return None
    if _is_description(text):
        return None
    return " ".join("-".join(_capitalise(part) for part in word.split("-")) for word in words)


def _key(name: str) -> str:
    """How two spellings of a name are compared: "BLUE", " blue. " and "Blue" are the same name."""
    return (clean_name(name) or " ".join(name.split())).casefold()


def name_suggestions(neighbours: Iterable[tuple[str, str]],
                     exclude_names: Optional[list[str]] = None) -> list[NameSuggestion]:
    """The most frequent names among (name, listing_id) pairs ordered from the most similar listing on.

    Names that clean_name rejects and names in `exclude_names` are left out. Equal counts keep the order of the
    most similar listing.
    """
    excluded = {_key(name) for name in exclude_names or []}
    found: dict[str, tuple[str, list[str]]] = {}  # key -> (name as shown, listing IDs); insertion = similarity order
    for raw, listing_id in neighbours:
        name = clean_name(raw)
        if name is None or name.casefold() in excluded:
            continue
        found.setdefault(name.casefold(), (name, []))[1].append(listing_id)
    ranked = sorted(found.values(), key=lambda item: -len(item[1]))  # stable: ties stay in similarity order
    return [NameSuggestion(name=name, count=len(ids), example_listing_ids=ids[:MAX_EXAMPLE_IDS])
            for name, ids in ranked[:MAX_NAMES]]
