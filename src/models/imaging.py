"""Turns a drawing or a photo into an image like those the network was trained on."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.models.data_pipeline import SIDE

MAX_SIDE = 6_000


class UnusableImage(Exception):
    """The image cannot be read or has nothing on it."""


def prepare_image(data: bytes, dataset: str) -> np.ndarray:
    """A 28 x 28 image of bytes, light on dark.

    The MNIST digits were scaled to fit 20 x 20 pixels and then placed with their centre of mass in
    the middle. A drawing that skips this is off-centre and has the wrong size, and the network has
    never seen such a thing. Fashion-MNIST items fill the whole width or height.
    """
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if max(opened.size) > MAX_SIDE:
                raise UnusableImage(f"The image is larger than {MAX_SIDE} pixels.")
            # Anything transparent counts as white paper.
            rgba = opened.convert("RGBA")
            grey = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise UnusableImage("This file is not an image that can be read.") from exc

    pixels = np.asarray(grey, dtype=np.float32)
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    background = float(np.median(border))
    if background > 127:
        pixels, background = 255.0 - pixels, 255.0 - background
    pixels = np.clip(pixels - background, 0, None)
    if pixels.max() < 25:
        raise UnusableImage("The image is empty. Draw or choose something with more contrast.")
    pixels *= 255.0 / pixels.max()

    rows, columns = np.where(pixels > 40)
    cut = pixels[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    target = 20 if dataset == "mnist" else SIDE
    scale = target / max(cut.shape)
    size = (max(1, round(cut.shape[1] * scale)), max(1, round(cut.shape[0] * scale)))
    small = np.asarray(Image.fromarray(cut.astype(np.uint8)).resize(size, Image.Resampling.LANCZOS), dtype=np.float32)

    height, width = small.shape
    top, left = (SIDE - height) / 2, (SIDE - width) / 2
    if dataset == "mnist":
        weight = small.sum()
        top = SIDE / 2 - ((np.arange(height) + 0.5) @ small.sum(axis=1)) / weight
        left = SIDE / 2 - ((np.arange(width) + 0.5) @ small.sum(axis=0)) / weight
    y = int(np.clip(round(top), 0, SIDE - height))
    x = int(np.clip(round(left), 0, SIDE - width))
    out = np.zeros((SIDE, SIDE), dtype=np.uint8)
    out[y : y + height, x : x + width] = small.clip(0, 255).astype(np.uint8)
    return out
