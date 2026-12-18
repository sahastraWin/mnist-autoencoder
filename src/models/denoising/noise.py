"""Three ways to damage an image. The result always stays between 0 and 1."""

from __future__ import annotations

from collections.abc import Callable

import tensorflow as tf

from src.models.autoencoder.autoencoder import Seed

Noise = Callable[[tf.Tensor, float, Seed], tf.Tensor]


def normal(shape: tf.Tensor, seed: Seed) -> tf.Tensor:
    return tf.random.normal(shape) if seed is None else tf.random.stateless_normal(shape, seed)


def uniform(shape: tf.Tensor, seed: Seed) -> tf.Tensor:
    return tf.random.uniform(shape) if seed is None else tf.random.stateless_uniform(shape, seed)


def gaussian(x: tf.Tensor, level: float = 0.2, seed: Seed = None) -> tf.Tensor:
    """Every pixel becomes a little lighter or darker. `level` is the standard deviation."""
    return tf.clip_by_value(x + level * normal(tf.shape(x), seed), 0.0, 1.0)


def salt_and_pepper(x: tf.Tensor, level: float = 0.1, seed: Seed = None) -> tf.Tensor:
    """A share `level` of the pixels is replaced, one half by white and the other by black."""
    u = uniform(tf.shape(x), seed)
    return tf.where(u < level / 2, 1.0, tf.where(u > 1 - level / 2, 0.0, x))


def masking(x: tf.Tensor, level: float = 0.3, seed: Seed = None) -> tf.Tensor:
    """A share `level` of the pixels is lost. What was there has to be guessed from the rest."""
    return tf.where(uniform(tf.shape(x), seed) < level, 0.0, x)


NOISE: dict[str, Noise] = {"gaussian": gaussian, "salt_pepper": salt_and_pepper, "masking": masking}
