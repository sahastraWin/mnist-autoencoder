"""The plain autoencoder, and what all three models have in common."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, Optional

import numpy as np
import tensorflow as tf

from src.models.autoencoder.decoder import Decoder
from src.models.autoencoder.encoder import Encoder
from src.models.layers.activations import sigmoid

# Two whole numbers that fix the random numbers of one call. None draws new ones every time.
Seed = Optional[tuple[int, int]]


class Output(NamedTuple):
    logits: tf.Tensor
    latent: tf.Tensor
    # The image that went into the encoder. Only the denoising autoencoder changes it.
    seen: tf.Tensor
    # Only the variational autoencoder has these two.
    mu: tf.Tensor | None = None
    log_var: tf.Tensor | None = None

    @property
    def reconstruction(self) -> tf.Tensor:
        return sigmoid(self.logits)


class Autoencoder(tf.Module):
    """Learns to copy its input through a code that is much too short to simply pass it on."""

    encoder: tf.Module

    def __init__(self, latent_dim: int = 32, hidden_units: Sequence[int] = (256, 128), name: str = "autoencoder") -> None:
        super().__init__(name=name)
        self.latent_dim = latent_dim
        self.encoder = self._build_encoder(latent_dim, hidden_units)
        self.decoder = Decoder(latent_dim, hidden_units)

    def _build_encoder(self, latent_dim: int, hidden_units: Sequence[int]) -> tf.Module:
        return Encoder(latent_dim, hidden_units)

    def __call__(self, x: tf.Tensor, seed: Seed = None) -> Output:
        """The pass that is trained."""
        z = self.encoder(x)
        return Output(self.decoder.logits(z), z, x)

    def encode(self, x: tf.Tensor) -> tf.Tensor:
        """The code of an image, without any chance involved."""
        return self.encoder(x)

    def decode(self, z: tf.Tensor) -> tf.Tensor:
        return self.decoder(z)

    def reconstruct(self, x: tf.Tensor) -> tf.Tensor:
        return self.decode(self.encode(x))

    def interpolate(self, x1: tf.Tensor, x2: tf.Tensor, steps: int = 10) -> tf.Tensor:
        """Pictures on the straight line between two codes: [steps, images, 784]."""
        z1, z2 = self.encode(x1), self.encode(x2)
        return tf.stack([self.decode((1 - a) * z1 + a * z2) for a in np.linspace(0, 1, steps, dtype=np.float32)])

    @property
    def parameters(self) -> list[tf.Variable]:
        return list(self.trainable_variables)

    @property
    def size(self) -> int:
        return sum(int(np.prod(p.shape)) for p in self.parameters)
