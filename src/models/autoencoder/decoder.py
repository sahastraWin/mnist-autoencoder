"""From a short code back to 784 pixels."""

from __future__ import annotations

from collections.abc import Sequence

import tensorflow as tf

from src.models.autoencoder.encoder import Body
from src.models.layers.activations import sigmoid
from src.models.layers.dense import DenseLayer


class Decoder(tf.Module):
    """The mirror image of the encoder: latent_dim, 128, 256, 784.

    `logits` are the scores before the sigmoid. The loss needs them, because it can be computed
    from them without ever taking the logarithm of zero.
    """

    def __init__(self, latent_dim: int = 32, hidden_units: Sequence[int] = (256, 128), outputs: int = 784) -> None:
        super().__init__(name="decoder")
        wider = list(reversed(hidden_units))
        self.body = Body([latent_dim, *wider], "decoder")
        self.output = DenseLayer(wider[-1], outputs, "output", init_strategy="glorot")

    def logits(self, z: tf.Tensor) -> tf.Tensor:
        return self.output(self.body(z))

    def __call__(self, z: tf.Tensor) -> tf.Tensor:
        """Pixels from 0 to 1, like the images it learns from."""
        return sigmoid(self.logits(z))

    @property
    def dense_layers(self) -> list[DenseLayer]:
        return [*self.body.layers, self.output]
