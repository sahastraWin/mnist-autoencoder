"""Finished runs on disk: one folder with result.json and weights.npz.

Runs come from two places. `experiments/pretrained` is part of the project, so that there is
something to look at before anything has been trained. New runs go to `var/runs`.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ValidationError

from src.config import PROJECT_ROOT, ExperimentConfig, get_settings
from src.logger import get_logger
from src.models.autoencoder.autoencoder import Autoencoder
from src.models.factory import build_model
from src.models.latent import LatentReport
from src.models.metrics import Quality
from src.models.trainer import EpochRecord, Terms

logger = get_logger(__name__)

PRETRAINED = PROJECT_ROOT / "experiments" / "pretrained"
RUN_ID = re.compile(r"[a-z0-9_]+(-[a-z0-9_]+)*")


class RunNotFound(Exception):
    """There is no run with this id."""


class NoiseResult(BaseModel):
    """PSNR against the clean image, before and after the model."""

    level: float
    before: float
    after: float


class Generation(BaseModel):
    # The share of new images that the judge assigns to one class with at least 90% certainty.
    recognised: float
    # How far the new images are from the test images, in the judge's features. Lower is better.
    distance: float


class RunResult(BaseModel):
    id: str
    created_at: datetime
    config: ExperimentConfig
    epochs: list[EpochRecord]
    best_epoch: int
    early_stopped: bool
    cancelled: bool
    seconds: float
    images_per_second: float
    parameters: int
    # Both on the test images.
    test: Terms
    quality: Quality
    # Structural similarity at each of the 784 pixels, as a mean over the test images.
    ssim_map: list[float]
    noise: list[NoiseResult]
    latent: LatentReport
    generation: Generation
    warning: str | None


def _folders() -> Iterator[Path]:
    for root in (get_settings().runs, PRETRAINED):
        if root.exists():
            yield from (f for f in root.iterdir() if (f / "result.json").exists())


def _folder(run_id: str) -> Path:
    # The id comes from a web address, so it must not be able to point anywhere else.
    if RUN_ID.fullmatch(run_id):
        for root in (get_settings().runs, PRETRAINED):
            if (root / run_id / "result.json").exists():
                return root / run_id
    raise RunNotFound(f"There is no run {run_id!r}.")


def is_pretrained(run_id: str) -> bool:
    return _folder(run_id).parent == PRETRAINED


def save(result: RunResult, model: Autoencoder, root: Path | None = None) -> Path:
    folder = (root or get_settings().runs) / result.id
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "weights.npz", *(p.numpy() for p in model.parameters))
    # Written last and in one move: a folder with a result is always complete.
    partial = folder / "result.part"
    partial.write_text(result.model_dump_json(), encoding="utf-8")
    os.replace(partial, folder / "result.json")
    return folder


def load(run_id: str) -> RunResult:
    try:
        return RunResult.model_validate_json((_folder(run_id) / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise RunNotFound(f"The run {run_id!r} cannot be read.") from exc


def load_model(run_id: str) -> Autoencoder:
    """The model with the weights that were trained."""
    model = build_model(load(run_id).config)
    with np.load(_folder(run_id) / "weights.npz") as saved:
        for i, parameter in enumerate(model.parameters):
            parameter.assign(saved[f"arr_{i}"])
    return model


def list_runs() -> list[RunResult]:
    """Newest first."""
    runs = []
    for folder in _folders():
        try:
            runs.append(load(folder.name))
        except RunNotFound:
            logger.warning("unreadable_run", folder=str(folder))
    return sorted(runs, key=lambda r: r.created_at, reverse=True)


def delete(run_id: str) -> None:
    shutil.rmtree(_folder(run_id))
