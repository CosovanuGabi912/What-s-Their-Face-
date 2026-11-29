"""Turning listing names into name suggestions, shared by suggest_names and its stub (issue #14).

PetFinder names are free text typed by whoever posted the listing: "BLUE", "Polo And Vincci",
"Rocky(pomeranian Mix)", "Black Puppy", "Persian". The stored data stays as it is; the names are cleaned
here, when a tool returns them, so users only see something they could call a pet.

Dog breeds are recognised from data/breeds_map.json; cat breeds and a few bare dog words from the lists below, so
the tool behaves the same on every machine.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Optional

import config
from shared.breeds import normalise, to_display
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
# A colour alone is a fine name ("Grey", "Black"); next to one of these words or a breed it is a description.
_COLOUR_WORDS = {*config.PET_COLOURS, "grey", "gray"}
_PET_WORDS = {"puppy", "puppies", "pup", "pups", "kitten", "kittens", "dog", "dogs", "doggy", "cat", "cats",
              "male", "female", "boy", "girl"}
_DESCRIPTION_WORDS = {"calm", "healthy", "handsome", "cute", "friendly"}
_MIXED_BREED = re.compile(r"\bmixed breed\b")
# PetFinder's cat breeds and coat patterns. "Tiger", "Silver" and "Munchkin" are left out: common pet names.
_CAT_BREEDS = (
    "Abyssinian", "American Curl", "American Shorthair", "American Wirehair", "Applehead Siamese", "Balinese",
    "Bengal", "Birman", "Bobtail", "Bombay", "British Shorthair", "Burmese", "Burmilla", "Calico",
    "Canadian Hairless", "Chartreux", "Chausie", "Chinchilla", "Cornish Rex", "Cymric", "Devon Rex",
    "Dilute Calico", "Dilute Tortoiseshell", "Domestic Long Hair", "Domestic Medium Hair", "Domestic Short Hair",
    "Egyptian Mau", "Exotic Shorthair", "Extra-Toes Cat", "Havana", "Hemingway Polydactyl", "Himalayan",
    "Japanese Bobtail", "Javanese", "Korat", "LaPerm", "Maine Coon", "Manx", "Nebelung", "Norwegian Forest Cat",
    "Ocicat", "Oriental Long Hair", "Oriental Short Hair", "Oriental Tabby", "Persian", "Pixie-Bob", "Ragamuffin",
    "Ragdoll", "Russian Blue", "Scottish Fold", "Selkirk Rex", "Siamese", "Siberian", "Singapura", "Snowshoe",
    "Somali", "Sphynx", "Tabby", "Tonkinese", "Torbie", "Tortoiseshell", "Turkish Angora", "Turkish Van", "Tuxedo",
)
# Bare dog breed words that breeds_map only knows with a qualifier ("Miniature Schnauzer") or not at all
_DOG_BREED_WORDS = ("Cockapoo", "Coonhound", "Corgi", "Foxhound", "Hound", "Retriever", "Schnauzer", "Setter",
                    "Sheepdog", "Shepherd", "Spaniel", "Spitz", "Terrier")
_LISTED_BREEDS = frozenset(map(normalise, _CAT_BREEDS + _DOG_BREED_WORDS))


def _capitalise(part: str) -> str:
    if part[:1].isupper() and not part.isupper():  # already written normally, including "McKenzie"
        return part
    return part.capitalize()  # "BLUE", "blue", "bLUE" -> "Blue"


def _is_breed(text: str) -> bool:
    return bool(to_display(text)) or normalise(text) in _LISTED_BREEDS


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
