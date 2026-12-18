"""How close a reconstruction is, and how well codes separate the classes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf

from src.models.data_pipeline import N_CLASSES, SIDE

# A perfect copy has an infinite PSNR. That would not fit into JSON or a mean.
PSNR_CAP = 100.0


@dataclass(frozen=True)
class Quality:
    mse: float
    psnr: float
    ssim: float


def mse(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
    """One number per image."""
    return tf.reduce_mean(tf.square(x - y), axis=-1)


def psnr(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
    """10 log10(1 / MSE) in decibels, for each image on its own."""
    error = mse(x, y)
    value = -10.0 * tf.math.log(tf.maximum(error, 1e-12)) / tf.math.log(10.0)
    return tf.where(error > 0, tf.minimum(value, PSNR_CAP), PSNR_CAP)


def ssim_map(x: tf.Tensor, y: tf.Tensor, window: int = 7) -> tf.Tensor:
    """Structural similarity around every pixel, [n, 28, 28].

    Brightness, contrast and pattern are compared inside a small window that moves over the
    image. One calculation over the whole image would not notice where the strokes are.
    """
    c1, c2 = 0.01**2, 0.03**2

    def local(t: tf.Tensor) -> tf.Tensor:
        return tf.nn.avg_pool2d(tf.reshape(t, [-1, SIDE, SIDE, 1]), window, 1, "SAME")[..., 0]

    mx, my = local(x), local(y)
    vx = tf.maximum(local(x * x) - mx * mx, 0.0)
    vy = tf.maximum(local(y * y) - my * my, 0.0)
    cov = local(x * y) - mx * my
    return (2 * mx * my + c1) * (2 * cov + c2) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def ssim(x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
    return tf.reduce_mean(ssim_map(x, y), axis=[1, 2])


def quality(x: tf.Tensor, y: tf.Tensor) -> Quality:
    """Means over the images. PSNR is not linear, so it is averaged and not the MSE inside it."""
    return Quality(*(float(tf.reduce_mean(f(x, y))) for f in (mse, psnr, ssim)))


def knn_accuracy(
    known: np.ndarray, known_labels: np.ndarray, codes: np.ndarray, labels: np.ndarray, k: int = 5, chunk: int = 500
) -> float:
    """How often the five nearest codes agree on the right class. The model never saw a label."""
    squares = (known**2).sum(axis=1)
    right = 0
    for i in range(0, len(codes), chunk):
        part = codes[i : i + chunk]
        # The squared length of `part` is the same for a whole row, so it does not change the order.
        distance = squares - 2 * part @ known.T
        nearest = np.argpartition(distance, k - 1, axis=1)[:, :k]
        votes = np.eye(N_CLASSES)[known_labels[nearest]].sum(axis=1)
        right += int((votes.argmax(axis=1) == labels[i : i + chunk]).sum())
    return right / len(codes)


def frechet_distance(a: np.ndarray, b: np.ndarray) -> float:
    """How far apart two clouds of points are, if each is described by its mean and covariance.

    |mean_a - mean_b|^2 + trace(A + B - 2 sqrt(A B)). The trace of the square root is the sum of
    the square roots of the eigenvalues of sqrt(A) B sqrt(A), which is symmetric.
    """
    cov_a, cov_b = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    values, vectors = np.linalg.eigh(cov_a)
    root = vectors * np.sqrt(values.clip(0)) @ vectors.T
    shared = np.sqrt(np.linalg.eigvalsh(root @ cov_b @ root).clip(0)).sum()
    gap = a.mean(axis=0) - b.mean(axis=0)
    return float(max(gap @ gap + np.trace(cov_a) + np.trace(cov_b) - 2 * shared, 0.0))
