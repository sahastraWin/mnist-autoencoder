"""The variational autoencoder."""

from __future__ import annotations

from collections.abc import Sequence

import tensorflow as tf

from src.models.autoencoder.autoencoder import Autoencoder, Output, Seed
from src.models.denoising.noise import normal
from src.models.vae.sampling import reparameterize
from src.models.vae.vae_encoder import Distribution, VAEEncoder


class VAE(Autoencoder):
    """An autoencoder whose codes are kept close to N(0, 1), so that new ones can be drawn from it."""

    def __init__(self, latent_dim: int = 2, hidden_units: Sequence[int] = (256, 128)) -> None:
        super().__init__(latent_dim, hidden_units, name="vae")

    def _build_encoder(self, latent_dim: int, hidden_units: Sequence[int]) -> tf.Module:
        return VAEEncoder(latent_dim, hidden_units)

    def __call__(self, x: tf.Tensor, seed: Seed = None) -> Output:
        mu, log_var = self.encoder(x)
        z = reparameterize(mu, log_var, seed)
        return Output(self.decoder.logits(z), z, x, mu, log_var)

    def distribution(self, x: tf.Tensor) -> Distribution:
        return self.encoder(x)

    def encode(self, x: tf.Tensor) -> tf.Tensor:
        """The middle of the distribution."""
        return self.encoder(x).mu

    def sample(self, n: int = 64, seed: Seed = None) -> tf.Tensor:
        """New images from random codes. The encoder is not involved."""
        return self.decode(normal(tf.constant([n, self.latent_dim]), seed))
