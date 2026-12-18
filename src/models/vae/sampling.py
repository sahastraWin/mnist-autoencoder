"""The reparameterization trick."""

from __future__ import annotations

import tensorflow as tf

from src.models.autoencoder.autoencoder import Seed
from src.models.denoising.noise import normal


def reparameterize(mu: tf.Tensor, log_var: tf.Tensor, seed: Seed = None) -> tf.Tensor:
    """A sample from N(mu, sigma^2) that a gradient can pass through.

    "Draw a number from N(mu, sigma^2)" has no derivative, so the encoder would learn nothing.
    Instead, the chance comes from eps ~ N(0, 1), which depends on no parameter, and

        z = mu + sigma * eps        dz/dmu = 1        dz/dsigma = eps

    It is the same distribution: the mean is mu + sigma * 0, the variance is sigma^2 * 1, and a
    normal distribution that is moved and stretched stays normal.
    """
    return mu + tf.exp(0.5 * log_var) * normal(tf.shape(mu), seed)
