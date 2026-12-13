"""Colour heuristic for pet photos (issue #20, Experiment 5 baseline without a vision model).

k-means on the RGB pixels of the middle of the photo. Clusters that look like grass, sky or fabric (saturated green,
blue or purple) are ignored, the largest cluster left is taken as the coat, and its colour is mapped to the closest
of config.PET_COLOURS in CIELAB, where distances are close to what people see.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import KMeans

CLUSTERS = 5
CENTRE_SHARE = 0.6        # the dog is usually in the middle of the photo
WORK_SIZE = 120           # pixels, longest side: enough for k-means and fast
# Typical coat colours for config.PET_COLOURS (RGB)
REFERENCE_RGB = {
    "black": (30, 28, 28), "brown": (101, 70, 48), "golden": (184, 134, 80), "yellow": (214, 186, 120),
    "cream": (226, 211, 184), "gray": (128, 128, 128), "white": (240, 240, 238),
}


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255) -> CIELAB, D65."""
    value = np.asarray(rgb, dtype=float) / 255
    linear = np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124564, 0.2126729, 0.0193339],
                             [0.3575761, 0.7151522, 0.1191920],
                             [0.1804375, 0.0721750, 0.9503041]]) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def _is_background(rgb: np.ndarray) -> bool:
    """Saturated green, blue or purple: no dog has that coat."""
    red, green, blue = (float(channel) for channel in rgb)
    highest, lowest = max(red, green, blue), min(red, green, blue)
    if highest < 40 or (highest - lowest) / highest < 0.2:
        return False
    return not (red >= green >= blue or (red >= blue >= green and red - blue > 40))


def nearest_pet_colour(rgb: np.ndarray | tuple[float, float, float]) -> str:
    names = list(REFERENCE_RGB)
    distances = np.linalg.norm(_to_lab(np.array(list(REFERENCE_RGB.values()))) - _to_lab(np.array(rgb)), axis=-1)
    return names[int(distances.argmin())]


def colour_heuristic(image_path: str) -> str:
    """Returns dominant colour name using PIL + k-means on pixel RGB values."""
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((WORK_SIZE, WORK_SIZE))
    width, height = image.size
    left, top = int(width * (1 - CENTRE_SHARE) / 2), int(height * (1 - CENTRE_SHARE) / 2)
    pixels = np.asarray(image, dtype=float)[top:height - top, left:width - left].reshape(-1, 3)

    clusters = min(CLUSTERS, len(np.unique(pixels, axis=0)))
    model = KMeans(n_clusters=clusters, n_init=4, random_state=0).fit(pixels)
    sizes = np.bincount(model.labels_, minlength=clusters)
    coat = [index for index in range(clusters) if not _is_background(model.cluster_centers_[index])]
    best = max(coat or range(clusters), key=lambda index: sizes[index])
    return nearest_pet_colour(model.cluster_centers_[best])
