"""A few test images that come with the project, so that it works before anything is downloaded."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from src.config import PROJECT_ROOT
from src.models.data_pipeline import N_CLASSES, Split

FOLDER = PROJECT_ROOT / "experiments" / "pretrained"


def choose(test: Split, each: int = 12) -> Split:
    """The first images of every class, sorted by class."""
    order = np.concatenate([np.flatnonzero(test.labels == c)[:each] for c in range(N_CLASSES)])
    return Split(test.images[order], test.labels[order])


def save_examples(test: Split, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen = choose(test)
    np.savez_compressed(path, images=chosen.images, labels=chosen.labels)


@lru_cache(maxsize=2)
def get_examples(dataset: str) -> Split:
    with np.load(FOLDER / f"examples-{dataset}.npz") as saved:
        return Split(saved["images"], saved["labels"])
