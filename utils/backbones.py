"""The breed classifiers compared in Experiment 4 (issue #20).

    convnext_tiny, efficientnet_b0, vit_b_16   fine-tuned on Stanford Dogs by scripts/train_classifier.py
    clip_zero_shot                             CLIP ViT-B/32 (LAION-2B), breed names as text prompts, no training

All of them answer with the same 120 `breeds_map.json` display names, in the order of class_names.json, so they can
be calibrated (scripts/calibrate_classifier.py --model) and scored (eval/experiments/exp_vision.py) by the same code.
convnext_tiny keeps the file names used by identify_breed; the others carry the model name.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

import config

MODEL_DIR = config.BREED_CLASSIFIER_DIR
NUM_CLASSES = 120
TRAINED = ("convnext_tiny", "efficientnet_b0", "vit_b_16")
CLIP = "clip_zero_shot"
ALL_BACKBONES = (*TRAINED, CLIP)

CLIP_ARCHITECTURE, CLIP_WEIGHTS = "ViT-B-32", "laion2b_s34b_b79k"
CLIP_PROMPT = "a photo of a {breed}, a type of dog."

# Same preprocessing as identify_breed (#10), for every fine-tuned model.
PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@dataclass
class Backbone:
    name: str
    class_names: list[str]                              # display names, in model output order
    preprocess: Callable[[Image.Image], torch.Tensor]
    logits: Callable[[torch.Tensor], torch.Tensor]      # a batch on the device -> logits (float, on the CPU)
    device: torch.device

    def load_image(self, path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            return self.preprocess(ImageOps.exif_transpose(image).convert("RGB"))


def checkpoint_path(name: str) -> Path:
    return MODEL_DIR / f"{name}_stanford120.pt"


def _named(stem: str, name: str) -> Path:
    return MODEL_DIR / (f"{stem}.json" if name == "convnext_tiny" else f"{stem}_{name}.json")


def metrics_path(name: str) -> Path:
    return _named("metrics", name)


def temperature_path(name: str) -> Path:
    return _named("temperature", name)


def threshold_path(name: str) -> Path:
    return _named("threshold", name)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """The torchvision model with its head replaced by a 120-class linear layer."""
    weights = "DEFAULT" if pretrained else None
    if name == "convnext_tiny":
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    elif name == "vit_b_16":
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)
    else:
        raise ValueError(f"Unknown model {name!r}; choose one of {', '.join(TRAINED)}")
    return model


def class_names() -> list[str]:
    return json.loads((MODEL_DIR / "class_names.json").read_text(encoding="utf-8"))


def clip_prompt(breed: str) -> str:
    """'Poodle (Toy)' -> 'a photo of a Toy Poodle, a type of dog.'"""
    return CLIP_PROMPT.format(breed=re.sub(r"^(.+) \((.+)\)$", r"\2 \1", breed))


def _load_trained(name: str, device: torch.device) -> Backbone:
    path = checkpoint_path(name)
    if not path.exists():
        hint = ("scripts/download_classifier.py" if name == "convnext_tiny"
                else f"scripts/train_classifier.py --model {name}")
        raise FileNotFoundError(f"{path} is missing: run python {hint}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(name, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    @torch.no_grad()
    def logits(batch: torch.Tensor) -> torch.Tensor:
        return model(batch.to(device)).float().cpu()

    return Backbone(name, checkpoint["class_names"], PREPROCESS, logits, device)


def _load_clip(device: torch.device) -> Backbone:
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ARCHITECTURE, pretrained=CLIP_WEIGHTS)
    model.to(device).eval()
    names = class_names()
    tokens = open_clip.get_tokenizer(CLIP_ARCHITECTURE)([clip_prompt(name) for name in names]).to(device)
    with torch.no_grad():
        text = model.encode_text(tokens)
        text = text / text.norm(dim=-1, keepdim=True)
        scale = model.logit_scale.exp()

    @torch.no_grad()
    def logits(batch: torch.Tensor) -> torch.Tensor:
        image = model.encode_image(batch.to(device))
        image = image / image.norm(dim=-1, keepdim=True)
        return (scale * image @ text.T).float().cpu()

    return Backbone(CLIP, names, preprocess, logits, device)


def load_backbone(name: str, device: torch.device) -> Backbone:
    if name not in ALL_BACKBONES:
        raise ValueError(f"Unknown model {name!r}; choose one of {', '.join(ALL_BACKBONES)}")
    return _load_clip(device) if name == CLIP else _load_trained(name, device)
