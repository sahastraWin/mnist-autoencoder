"""An encoder that answers with a distribution instead of a point."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import tensorflow as tf

from src.models.autoencoder.encoder import Body
from src.models.layers.dense import DenseLayer


class Distribution(NamedTuple):
    """A normal distribution for each number of the code."""

    mu: tf.Tensor
    log_var: tf.Tensor


class VAEEncoder(tf.Module):
    """One body with two heads: the middle of the distribution, and how wide it is.

    The second head gives log(sigma^2). That may be any number, while sigma has to be positive.
    """

    def __init__(self, latent_dim: int = 2, hidden_units: Sequence[int] = (256, 128), inputs: int = 784) -> None:
        super().__init__(name="vae_encoder")
        self.body = Body([inputs, *hidden_units], "encoder")
        self.mu = DenseLayer(hidden_units[-1], latent_dim, "mu", init_strategy="glorot")
        self.log_var = DenseLayer(hidden_units[-1], latent_dim, "log_var", init_strategy="glorot")

    def __call__(self, x: tf.Tensor) -> Distribution:
        h = self.body(x)
        return Distribution(self.mu(h), self.log_var(h))
