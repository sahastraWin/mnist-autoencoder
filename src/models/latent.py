"""What a trained model does with its codes: a flat map of them, and how to draw new ones."""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from pydantic import BaseModel

from src.models.autoencoder.autoencoder import Autoencoder
from src.models.losses import kl_per_dimension
from src.models.vae.vae import VAE

# A number of the code with less than this carries next to nothing (in nats).
ACTIVE_KL = 0.01


class Plane(BaseModel):
    """A point (a, b) on the map is the code origin + a * right + b * up."""

    origin: list[float]
    right: list[float]
    up: list[float]
    # Left, right, bottom, top
    extent: tuple[float, float, float, float]
    # The share of the spread of all codes that lies in this plane.
    explained: float


class CodeSource(BaseModel):
    """New codes are mean + spread @ eps, with eps ~ N(0, 1)."""

    mean: list[float]
    spread: list[list[float]]
    # False for a VAE: its source is N(0, 1), fixed before training.
    fitted: bool


class LatentReport(BaseModel):
    plane: Plane
    # Where test images are on the map, with their classes.
    points: list[tuple[float, float]]
    labels: list[int]
    knn_accuracy: float
    # Only for a VAE: the information in each number of the code, most first.
    kl_per_dimension: list[float] | None
    active_dimensions: int | None
    source: CodeSource


def fit_plane(codes: np.ndarray) -> tuple[Plane, np.ndarray]:
    """The map and the position of every code on it. Two-dimensional codes are shown as they are."""
    if codes.shape[1] == 2:
        origin, right, up = np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0])
        explained = 1.0
    else:
        origin = codes.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov(codes, rowvar=False))
        right, up = vectors[:, -1], vectors[:, -2]
        total = float(values.clip(0).sum())
        explained = float(values[-2:].sum()) / total if total > 0 else 1.0
    at = np.stack([(codes - origin) @ right, (codes - origin) @ up], axis=1)
    # A few extreme codes would leave most of the map empty.
    low, high = np.quantile(at, 0.003, axis=0), np.quantile(at, 0.997, axis=0)
    middle, half = (low + high) / 2, max(float((high - low).max()) / 2 * 1.06, 1e-3)
    extent = (middle[0] - half, middle[0] + half, middle[1] - half, middle[1] + half)
    plane = Plane(
        origin=origin.tolist(),
        right=right.tolist(),
        up=up.tolist(),
        extent=tuple(float(e) for e in extent),
        explained=min(explained, 1.0),
    )
    return plane, at


def code_source(model: Autoencoder, codes: np.ndarray) -> CodeSource:
    """Where to draw new codes from.

    A VAE is trained so that its codes fill N(0, 1). Other autoencoders promise nothing, so the
    fairest thing to do is to measure where their codes are, and draw from a normal distribution
    with the same mean and covariance.
    """
    n = codes.shape[1]
    if isinstance(model, VAE):
        return CodeSource(mean=[0.0] * n, spread=np.eye(n).tolist(), fitted=False)
    values, vectors = np.linalg.eigh(np.cov(codes, rowvar=False))
    spread = vectors * np.sqrt(values.clip(0))
    return CodeSource(mean=codes.mean(axis=0).tolist(), spread=spread.tolist(), fitted=True)


def draw_codes(source: CodeSource, n: int, seed: int) -> tf.Tensor:
    mean, spread = np.array(source.mean), np.array(source.spread)
    eps = np.random.default_rng(seed).normal(size=(n, len(mean)))
    return tf.constant((mean + eps @ spread.T).astype(np.float32))


def kl_by_dimension(model: Autoencoder, x: tf.Tensor) -> list[float] | None:
    if not isinstance(model, VAE):
        return None
    each = tf.reduce_mean(kl_per_dimension(*model.distribution(x)), axis=0).numpy()
    return sorted((float(v) for v in each), reverse=True)
