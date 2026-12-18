"""Reconstruction losses and the KL divergence, from their definitions."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import tensorflow as tf

from src.models.autoencoder.autoencoder import Output
from src.models.layers.activations import log_softmax, sigmoid


def bce_per_image(x: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """-(x log p + (1 - x) log(1 - p)) with p = sigmoid(z), added up over the pixels.

    Written out with the sigmoid it becomes max(z, 0) - z x + log(1 + exp(-|z|)), which has no
    log(0). The usual way around log(0), clipping p, has a gradient of zero, so the pixels that
    are most wrong would teach nothing.
    """
    each = tf.maximum(logits, 0.0) - logits * x + tf.math.log1p(tf.exp(-tf.abs(logits)))
    return tf.reduce_sum(each, axis=-1)


def mse_per_image(x: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    return tf.reduce_sum(tf.square(x - sigmoid(logits)), axis=-1)


RECONSTRUCTION: dict[str, Callable[[tf.Tensor, tf.Tensor], tf.Tensor]] = {"bce": bce_per_image, "mse": mse_per_image}


def kl_per_dimension(mu: tf.Tensor, log_var: tf.Tensor) -> tf.Tensor:
    """KL(N(mu, sigma^2) || N(0, 1)) for each image and each number of its code.

    E_q[log q(z) - log p(z)]
        = E_q[-log(sigma) - (z - mu)^2 / (2 sigma^2) + z^2 / 2]     log(2 pi) / 2 cancels
        = -log(sigma) - 1/2 + (sigma^2 + mu^2) / 2                  E[z^2] = sigma^2 + mu^2
        = -(1 + log(sigma^2) - mu^2 - sigma^2) / 2

    It is zero for mu = 0 and sigma = 1, and positive everywhere else.
    """
    return -0.5 * (1.0 + log_var - tf.square(mu) - tf.exp(log_var))


class Loss(NamedTuple):
    total: tf.Tensor
    reconstruction: tf.Tensor
    kl: tf.Tensor


def total_loss(x: tf.Tensor, out: Output, reconstruction: str = "bce", beta: float = 1.0) -> Loss:
    """Reconstruction + beta * KL, as a mean over the images.

    With bce and beta = 1 this is the negative ELBO. Pixels are added up and not averaged: an
    average would make the first term 784 times smaller, and the KL term would drown it.
    """
    recon = tf.reduce_mean(RECONSTRUCTION[reconstruction](x, out.logits))
    if out.mu is None or out.log_var is None:
        return Loss(recon, recon, tf.constant(0.0))
    kl = tf.reduce_mean(tf.reduce_sum(kl_per_dimension(out.mu, out.log_var), axis=-1))
    return Loss(recon + beta * kl, recon, kl)


def cross_entropy(labels: tf.Tensor, logits: tf.Tensor) -> tf.Tensor:
    """For the classifier that judges generated images. `labels` are one-hot."""
    return -tf.reduce_mean(tf.reduce_sum(labels * log_softmax(logits), axis=-1))
