"""Runs one experiment from a config to a saved result."""

from __future__ import annotations

import secrets
from collections.abc import Callable
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import tensorflow as tf

from experiments.store import Generation, NoiseResult, RunResult, save
from src.config import ExperimentConfig, get_settings
from src.logger import get_logger
from src.models.autoencoder.autoencoder import Autoencoder
from src.models.data_pipeline import Dataset, build_pipeline, flatten, load_dataset
from src.models.denoising.noise import gaussian
from src.models.factory import build_model
from src.models.judge import Judge, get_judge
from src.models.latent import ACTIVE_KL, LatentReport, code_source, draw_codes, fit_plane, kl_by_dimension
from src.models.metrics import knn_accuracy, psnr, quality, ssim_map
from src.models.trainer import EpochRecord, Trainer

logger = get_logger(__name__)

NOISE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5)
N_POINTS = 2_000
N_MADE = 5_000
SURE = 0.9


class Cancelled(Exception):
    """Stopped before the first epoch was finished, so there is nothing to save."""


@lru_cache(maxsize=2)
def get_dataset(name: str) -> Dataset:
    return load_dataset(name, get_settings().datasets)


def _run_id(config: ExperimentConfig, now: datetime) -> str:
    name = "".join(c if c.isascii() and c.isalnum() else "_" for c in config.name.lower()).strip("_") or "run"
    return f"{name}-{config.dataset}-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def describe_codes(model: Autoencoder, data: Dataset, x_test: tf.Tensor) -> LatentReport:
    known = data.train.take(10_000)
    known_codes, codes = model.encode(tf.constant(flatten(known.images))).numpy(), model.encode(x_test).numpy()
    plane, at = fit_plane(codes)
    per_dimension = kl_by_dimension(model, x_test)
    return LatentReport(
        plane=plane,
        points=[(round(float(a), 3), round(float(b), 3)) for a, b in at[:N_POINTS]],
        labels=data.test.labels[:N_POINTS].tolist(),
        knn_accuracy=knn_accuracy(known_codes, known.labels, codes, data.test.labels),
        kl_per_dimension=per_dimension,
        active_dimensions=None if per_dimension is None else sum(v > ACTIVE_KL for v in per_dimension),
        source=code_source(model, known_codes),
    )


def measure_generation(model: Autoencoder, latent: LatentReport, judge: Judge, real: tf.Tensor) -> Generation:
    made = model.decode(draw_codes(latent.source, N_MADE, seed=0))
    sure = judge.probabilities(made).max(axis=1)
    return Generation(recognised=float((sure >= SURE).mean()), distance=judge.distance(made, real))


def measure_noise(model: Autoencoder, x: tf.Tensor) -> list[NoiseResult]:
    """Damaged images go in. What comes out is compared with the clean ones."""
    results = []
    for i, level in enumerate(NOISE_LEVELS):
        damaged = gaussian(x, level, seed=(i, 0))
        before, after = psnr(x, damaged), psnr(x, model.reconstruct(damaged))
        results.append(NoiseResult(level=level, before=float(tf.reduce_mean(before)), after=float(tf.reduce_mean(after))))
    return results


def _find_problem(result_reconstruction: float, mean_image: float, latent: LatentReport) -> str | None:
    if latent.active_dimensions == 0:
        return "The codes carry no information: the KL term won completely. Try a lower beta."
    if result_reconstruction > 0.97 * mean_image:
        return "The model does hardly better than showing the average image every time. Try another learning rate."
    return None


def run_experiment(
    config: ExperimentConfig,
    on_epoch: Callable[[EpochRecord], None] = lambda record: None,
    should_stop: Callable[[], bool] = lambda: False,
    on_stage: Callable[[str], None] = lambda stage: None,
    root: Path | None = None,
    keep: bool = True,
) -> RunResult:
    """Train, test, and look inside. With `keep`, the result and the weights are saved."""
    on_stage("loading")
    data = get_dataset(config.dataset)
    tf.random.set_seed(config.seed)
    model = build_model(config)
    trainer = Trainer(
        model, config.learning_rate, config.loss, config.beta, config.clip_norm, patience=config.early_stopping_patience
    )
    on_stage("training")
    history = trainer.fit(
        build_pipeline(data.train, config.batch_size, config.seed),
        tf.constant(flatten(data.train.images[:10_000])),
        tf.constant(flatten(data.val.images)),
        config.epochs,
        on_epoch,
        should_stop,
    )
    if not history.epochs:
        raise Cancelled("The run was stopped before the first epoch was finished.")

    on_stage("measuring")
    x = tf.constant(flatten(data.test.images))
    copies = model.reconstruct(x)
    measured = quality(x, copies)
    test = trainer.evaluate(x)
    latent = describe_codes(model, data, x)
    # The loss of the model that ignores its input and always shows the average image.
    average = flatten(data.train.images).mean(axis=0, keepdims=True).clip(1e-6, 1 - 1e-6)
    if config.loss == "bce":
        shown = x.numpy()
        mean_image = float(-(shown * np.log(average) + (1 - shown) * np.log(1 - average)).sum(axis=1).mean())
    else:
        mean_image = float(((x.numpy() - average) ** 2).sum(axis=1).mean())
    now = datetime.now(timezone.utc)
    result = RunResult(
        id=_run_id(config, now),
        created_at=now,
        config=config,
        epochs=history.epochs,
        best_epoch=history.best_epoch,
        early_stopped=history.early_stopped,
        cancelled=history.cancelled,
        seconds=history.seconds,
        images_per_second=history.images_per_second,
        parameters=model.size,
        test=test,
        quality=measured,
        ssim_map=[round(float(v), 4) for v in tf.reduce_mean(ssim_map(x, copies), axis=0).numpy().ravel()],
        noise=measure_noise(model, x),
        latent=latent,
        generation=measure_generation(model, latent, get_judge(config.dataset), x),
        warning=_find_problem(test.reconstruction, mean_image, latent),
    )
    if keep:
        save(result, model, root)
    logger.info("run_done", id=result.id, psnr=measured.psnr, ssim=measured.ssim, epochs=len(result.epochs))
    return result
