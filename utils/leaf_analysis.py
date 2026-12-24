"""Leaf colour check: measures yellow, brown, rust-orange and white areas.

This is image processing, not a trained disease model. It reports what is
visible and what could cause it. The same photo always gives the same result.
"""

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

MAX_SIDE = 640
MIN_LEAF_SHARE = 0.08
COLORS = {"yellow": (255, 214, 0), "brown": (230, 60, 60), "rust": (255, 120, 0), "white": (120, 190, 255)}

SYMPTOMS = {
    "healthy": dict(
        title="Mostly green, no strong symptoms seen", causes=[],
        action="Keep watching the crop. Check the underside of leaves for insects and mould."),
    "yellow": dict(
        title="Yellowing",
        causes=["Nitrogen or iron deficiency", "Too much or too little water", "Mosaic virus, if the yellow is patchy", "Leaf mould"],
        action="Check soil moisture first. If older leaves are yellow, test soil nitrogen. Look for whiteflies and aphids."),
    "brown": dict(
        title="Brown or dead patches",
        causes=["Early blight, if there are ring marks", "Late blight, if patches look wet and spread fast", "Bacterial spot", "Sun or fertilizer burn"],
        action="Remove badly affected leaves, keep the leaves dry when watering, and show a sample to an agriculture officer before spraying."),
    "rust": dict(
        title="Orange, rust-like marks",
        causes=["Rust fungus, if orange powder rubs off on a finger", "Natural ageing of old leaves"],
        action="Rub a spot with a white cloth. If orange powder comes off, ask an agriculture officer about a fungicide."),
    "white": dict(
        title="White patches",
        causes=["Powdery mildew, if it wipes off like flour", "Glare from strong light", "Spray residue"],
        action="Wipe a patch. If it is powdery, improve air flow and ask about a sulphur-based treatment."),
}


class LeafImageError(ValueError):
    """The photo cannot be used for a leaf check."""


def analyze_leaf(image: Image.Image) -> dict:
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    image = image.convert("RGB")
    if min(image.size) < 64:
        raise LeafImageError("The photo is too small. Use one at least 64 pixels wide.")
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    rgb = np.asarray(image)
    hsv = np.asarray(image.convert("HSV")).astype(float)
    hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255

    colored = (sat > 0.18) & (val > 0.12)
    green = colored & (hue >= 66) & (hue <= 170)
    yellow = colored & (hue >= 44) & (hue < 66) & (val > 0.45)
    warm = colored & ((hue < 44) | (hue > 345))
    rust = warm & (hue >= 12) & (sat > 0.6) & (val > 0.6)
    plant = green | yellow

    if green.mean() + yellow.mean() < MIN_LEAF_SHARE or green.mean() < 0.02:
        raise LeafImageError("No leaf found in this photo. Use a clear, close photo of one leaf in daylight.")

    # The leaf is the largest green/yellow region with its holes filled. Brown
    # or white areas count only when they lie inside that region.
    size = max(3, round(max(rgb.shape[:2]) / 80))
    closed = ndimage.binary_closing(np.pad(plant, size), iterations=size)[size:-size, size:-size]
    labels, count = ndimage.label(closed)
    sizes = ndimage.sum_labels(closed, labels, range(1, count + 1))
    leaf = ndimage.binary_fill_holes(labels == int(np.argmax(sizes)) + 1)
    if leaf.mean() < MIN_LEAF_SHARE:
        raise LeafImageError("The leaf is too small in this photo. Move closer to one leaf.")

    masks = {
        "yellow": yellow & leaf,
        "rust": rust & leaf,
        "brown": ((warm & ~rust) | ((val <= 0.25) & (sat <= 0.5))) & leaf,
        "white": (sat < 0.15) & (val > 0.65) & leaf,
    }
    area = leaf.sum()
    shares = {k: round(100 * float(m.sum() / area), 1) for k, m in masks.items()}
    affected = round(sum(shares.values()), 1)
    # Minimum share before a colour is worth reporting.
    limits = {"yellow": 12, "brown": 3, "rust": 3, "white": 4}
    found = sorted((k for k in shares if shares[k] >= limits[k]), key=lambda k: -shares[k] / limits[k])

    overlay = rgb.astype(float) * np.where(leaf, 1.0, 0.35)[..., None]
    for k, m in masks.items():
        overlay[m] = 0.35 * overlay[m] + 0.65 * np.array(COLORS[k])
    return {"shares": shares, "affected": affected, "green": round(max(0.0, 100 - affected), 1),
            "leaf_share": round(100 * float(leaf.mean()), 1),
            "findings": found or ["healthy"], "overlay": Image.fromarray(overlay.clip(0, 255).astype("uint8"))}
