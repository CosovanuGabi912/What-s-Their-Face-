"""identify_breed (issue #10) and describe_pet (issue #15).

identify_breed uses the fine-tuned ConvNeXt-Tiny from issue #6 with temperature scaling.
Files read from models/breed_classifier/:
    convnext_tiny_stanford120.pt   weights + class names (issue #6, not in git: scripts/download_classifier.py)
    temperature.json               {"temperature": T}, from scripts/calibrate_classifier.py
    threshold.json                 confidence thresholds, read by config.py (CONFIDENCE_HIGH / LOW)

Calibrated probabilities are softmax(logits / T). shared.schemas.breed_decision() turns them into
"confident" (name the breed), "top2" (show the two most likely) or "retry" (ask for a new photo).

describe_pet sends the photo to Qwen2.5-VL-3B in LM Studio (docs/setup.md) and expects one JSON object.
If the model is unavailable or its reply is unusable it returns FALLBACK_DESCRIPTION and never raises.
species is None there and only there, so the agent can recognise it and ask the user. A colour or size
the model words differently is mapped ("grey", "extra large", "puppy"); one we cannot map becomes None.
A bad image_id or a missing file still raises, as in identify_breed.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

import torch
from openai import OpenAI, OpenAIError
from PIL import Image, ImageOps
from pydantic import ValidationError
from torch import nn
from torchvision import models, transforms

import config
from shared import images
from shared.breeds import load_breeds_map, to_display
from shared.schemas import DescribePetOutput, IdentifyBreedOutput, breed_decision
from utils.device import get_device

logger = logging.getLogger(__name__)  # stderr only: stdout carries the MCP protocol

MODEL_DIR = config.BREED_CLASSIFIER_DIR
CHECKPOINT_PATH = MODEL_DIR / "convnext_tiny_stanford120.pt"
TEMPERATURE_PATH = MODEL_DIR / "temperature.json"
THRESHOLD_PATH = MODEL_DIR / "threshold.json"
IMAGE_UPLOAD_DIR = config.IMAGE_UPLOAD_DIR  # module-level so tests can point it elsewhere

PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_classifier(device: torch.device) -> tuple[nn.Module, list[str]]:
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"{CHECKPOINT_PATH} is missing: run python scripts/download_classifier.py")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    model = models.convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(768, checkpoint["num_classes"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["class_names"]


def read_temperature() -> float:
    if not TEMPERATURE_PATH.exists():
        return 1.0
    return float(json.loads(TEMPERATURE_PATH.read_text(encoding="utf-8"))["temperature"])


@lru_cache(maxsize=1)
def _classifier() -> tuple[nn.Module, list[str], torch.device, float]:
    """Load the model once per process; the MCP server calls identify_breed many times."""
    device = get_device()
    model, class_names = load_classifier(device)
    return model, class_names, device, read_temperature()


def image_path(image_id: str) -> Path:
    """Same image_id rules as the rest of the project (shared/images.py)."""
    return images.image_path(image_id, IMAGE_UPLOAD_DIR)


@torch.no_grad()
def identify_file(path: Path) -> IdentifyBreedOutput:
    """identify_breed for a photo file (also used by Experiment 5, #20)."""
    model, class_names, device, temperature = _classifier()
    with Image.open(path) as image:
        # Phone photos store their rotation as an EXIF tag; without this they reach the model sideways
        upright = ImageOps.exif_transpose(image)
        batch = PREPROCESS(upright.convert("RGB")).unsqueeze(0).to(device)
    probabilities = torch.softmax(model(batch).float() / temperature, dim=1)[0]
    values, indices = probabilities.topk(3)
    top3 = [{"breed": to_display(class_names[i]), "confidence": round(v, 4)}
            for v, i in zip(values.tolist(), indices.tolist())]
    decision = breed_decision(top3[0]["confidence"])
    return IdentifyBreedOutput.model_validate({
        "top3": top3,
        "decision": decision,
        "is_confident": decision == "confident",
        "kind": load_breeds_map()[top3[0]["breed"]]["kind"],
    })


def identify_breed(image_id: str) -> IdentifyBreedOutput:
    """Identify the dog breed in an uploaded photo.

    Returns the 3 most likely breeds with calibrated confidence, the decision
    (confident / top2 / retry) and whether the top breed is a real breed or a wild canid.
    Example: identify_breed(image_id="abc123.jpg")
    """
    return identify_file(image_path(image_id))  # a bad image_id is rejected before the slow model load


# --- describe_pet (issue #15) --------------------------------------------------------------
_COLOUR_CHOICES = ", ".join(f'"{colour}"' for colour in config.PET_COLOURS)
VISION_PROMPT = (
    "Describe this pet in JSON with exactly these fields:\n"
    f'{{"species": "dog" or "cat", "main_colour": one of {_COLOUR_CHOICES}, '
    '"size": "small" or "medium" or "large", "description": "one sentence max 20 words"}\n'
    "Reply with only the JSON object."
)
# Nothing is guessed: None marks "unknown", so a cat photo is never turned into a medium-sized dog
FALLBACK_DESCRIPTION = DescribePetOutput(species=None, main_colour=None, size=None,
                                         description="Unable to describe pet from photo.")
VISION_MAX_SIDE = 768             # pixels; enough for colour and size, and much faster on a laptop
VISION_MAX_TOKENS = 120
VISION_TIMEOUT_SECONDS = 120      # LM Studio may have to load the model on the first call
MAX_DESCRIPTION_WORDS = 20
_COLOUR_SPELLINGS = {"grey": "gray", "gold": "golden"}
_PROMPT_PLACEHOLDER = "one sentence max 20 words"   # copied by weak models instead of a description (SmolVLM, #20)
# Words the model may use for a species or a size; other words ("extra", "sized") are ignored
_SPECIES_WORDS = {**dict.fromkeys(("dog", "dogs", "puppy", "puppies", "pup", "doggy", "canine"), "dog"),
                  **dict.fromkeys(("cat", "cats", "kitten", "kittens", "kitty", "feline"), "cat")}
_SIZE_WORDS = {**dict.fromkeys(("small", "tiny", "little", "toy", "mini", "miniature"), "small"),
               **dict.fromkeys(("medium", "mid", "average", "moderate"), "medium"),
               **dict.fromkeys(("large", "big", "huge", "giant", "xl"), "large")}
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<!St\.)\s")   # "St. Bernard" is not a sentence end


@lru_cache(maxsize=1)
def _vision_client() -> OpenAI:
    return OpenAI(base_url=config.LM_STUDIO_BASE_URL, api_key=config.LM_STUDIO_API_KEY,
                  timeout=VISION_TIMEOUT_SECONDS, max_retries=0)


def _photo_as_base64(path: Path) -> str:
    """Upright RGB JPEG, longest side at most VISION_MAX_SIDE, as base64."""
    with Image.open(path) as image:
        photo = ImageOps.exif_transpose(image).convert("RGB")
    photo.thumbnail((VISION_MAX_SIDE, VISION_MAX_SIDE))
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _one_short_sentence(text: object) -> str:
    words = " ".join(str(text or "").split())
    return " ".join(_SENTENCE_END.split(words, maxsplit=1)[0].split()[:MAX_DESCRIPTION_WORDS])


def _one_word(value: object, words: dict[str, str]) -> str | None:
    """'Medium-sized' -> 'medium', 'extra large' -> 'large'; None when no word or two different ones match."""
    found = {words[word] for word in re.findall(r"[a-z]+", str(value or "").casefold()) if word in words}
    return found.pop() if len(found) == 1 else None


def _reply_text(content: object) -> str | None:
    """The reply as text: a string, or the text parts some OpenAI-compatible servers send as a list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [part.get("text") if isinstance(part, dict) else getattr(part, "text", None) for part in content]
        return "\n".join(part for part in parts if isinstance(part, str)) or None
    return None


def _first_json_object(text: str) -> dict | None:
    """The first JSON object in the text, even with more text or braces after it."""
    decoder = json.JSONDecoder()
    for start in (index for index, char in enumerate(text) if char == "{"):
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_description(reply: str | None) -> DescribePetOutput | None:
    """The VLM's reply as DescribePetOutput, or None when it is not usable.

    Tolerates code fences and text around the JSON. Species and size words are mapped (puppy -> dog,
    extra large -> large). An unknown colour or size becomes None and the rest is kept; without a clear
    species the reply is unusable, because a missing species is what marks the fallback.
    """
    if not isinstance(reply, str):
        return None
    data = _first_json_object(_THINK_BLOCK.sub("", reply))
    if data is None:
        return None
    species = _one_word(data.get("species"), _SPECIES_WORDS)
    description = _one_short_sentence(data.get("description"))
    if species is None or description.strip(" .\"'").casefold() == _PROMPT_PLACEHOLDER:
        return None
    colour = str(data.get("main_colour") or data.get("main_color") or "").strip().casefold()
    colour = _COLOUR_SPELLINGS.get(colour, colour)
    try:
        return DescribePetOutput(
            species=species,
            main_colour=colour if colour in config.PET_COLOURS else None,
            size=_one_word(data.get("size"), _SIZE_WORDS),
            description=description,
        )
    except ValidationError:
        return None


def describe_photo(path: Path, model_id: str = config.VISION_MODEL_ID) -> DescribePetOutput:
    """Describe the pet in a photo file with one LM Studio vision model. Experiment 5 (#20) swaps model_id."""
    try:
        photo = _photo_as_base64(path)
        response = _vision_client().chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{photo}"}},
                {"type": "text", "text": VISION_PROMPT},
            ]}],
            temperature=0,
            max_tokens=VISION_MAX_TOKENS,
        )
        choices = getattr(response, "choices", None)   # null while LM Studio is still loading the model
        reply = _reply_text(choices[0].message.content) if choices else None
    except (OpenAIError, OSError, ValueError, TypeError, IndexError, AttributeError,
            Image.DecompressionBombError) as error:   # a decompression bomb is not an OSError
        logger.warning("describe_pet: vision model failed for %s: %s", path.name, error)
        return FALLBACK_DESCRIPTION
    described = parse_description(reply)
    if described is None:
        logger.warning("describe_pet: unusable vision reply for %s: %r", path.name, (reply or "")[:200])
        return FALLBACK_DESCRIPTION
    return described


def describe_pet(image_id: str) -> DescribePetOutput:
    """Describe the pet in an uploaded photo: species, main colour, size and one short sentence.

    Example: describe_pet(image_id="abc123.jpg")
    """
    return describe_photo(image_path(image_id))
