"""Turning listing names into name suggestions, shared by suggest_names and its stub (issue #14).

PetFinder names are free text typed by whoever posted the listing: "BLUE", "Polo And Vincci",
"Rocky(pomeranian Mix)", "Black Puppy", "Beagle". The stored data stays as it is; the names are cleaned
here, when a tool returns them, so users only see something they could call a pet.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Optional

import config
from shared.breeds import to_display
from shared.schemas import NameSuggestion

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
_COLOUR_WORDS = {*config.PET_COLOURS, "grey", "gray"}
_PET_WORDS = {"puppy", "puppies", "pup", "pups", "kitten", "kittens", "dog", "dogs", "doggy", "cat", "cats",
              "male", "female", "boy", "girl"}


def _capitalise(part: str) -> str:
    if part[:1].isupper() and not part.isupper():  # already written normally, including "McKenzie"
        return part
    return part.capitalize()  # "BLUE", "blue", "bLUE" -> "Blue"


def _is_description(text: str) -> bool:
    """True when the whole text is a colour, a breed or words such as "puppy" and "male", alone or together
    ("Black Puppy", "Beagle", "Female Poodle"). "Black Beauty" or "Coco Dog" still name a pet."""
    if to_display(text):  # any breeds_map display name or alias
        return True
    rest = [word for word in re.split(r"[ .\-]+", text.casefold()) if word and word not in _PET_WORDS]
    return all(word in _COLOUR_WORDS for word in rest) or to_display(" ".join(rest)) is not None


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
