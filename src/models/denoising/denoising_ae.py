"""The denoising autoencoder."""

from __future__ import annotations

from collections.abc import Sequence

import tensorflow as tf

from src.models.autoencoder.autoencoder import Autoencoder, Output, Seed
from src.models.denoising.noise import NOISE


class DenoisingAutoencoder(Autoencoder):
    """Sees a damaged image and is scored against the clean one.

    Copying pixels is no longer a good answer. The network has to know what digits look like.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_units: Sequence[int] = (256, 128),
        noise: str = "gaussian",
        noise_level: float = 0.2,
    ) -> None:
        super().__init__(latent_dim, hidden_units, name="denoising_autoencoder")
        self.damage, self.noise_level = NOISE[noise], noise_level

    def __call__(self, x: tf.Tensor, seed: Seed = None) -> Output:
        damaged = self.damage(x, self.noise_level, seed)
        z = self.encoder(damaged)
        return Output(self.decoder.logits(z), z, damaged)
