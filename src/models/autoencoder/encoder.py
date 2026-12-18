"""From 784 pixels down to a short code."""

from __future__ import annotations

from collections.abc import Sequence

import tensorflow as tf

from src.models.layers.activations import relu
from src.models.layers.dense import DenseLayer


class Body(tf.Module):
    """Dense layers with ReLU. Encoders and decoders share it."""

    def __init__(self, sizes: Sequence[int], name: str) -> None:
        super().__init__(name=name)
        self.layers = [DenseLayer(a, b, f"{name}_{i}") for i, (a, b) in enumerate(zip(sizes, sizes[1:], strict=False))]

    def __call__(self, x: tf.Tensor) -> tf.Tensor:
        for layer in self.layers:
            x = relu(layer(x))
        return x


class Encoder(tf.Module):
    """784, 256, 128, latent_dim. Nothing follows the last layer, so a code can be any number.

    ReLU there would cut off every negative value, and a sigmoid would press all codes into a box.
    """

    def __init__(self, latent_dim: int = 32, hidden_units: Sequence[int] = (256, 128), inputs: int = 784) -> None:
        super().__init__(name="encoder")
        self.body = Body([inputs, *hidden_units], "encoder")
        self.bottleneck = DenseLayer(hidden_units[-1], latent_dim, "bottleneck", init_strategy="glorot")

    def __call__(self, x: tf.Tensor) -> tf.Tensor:
        return self.bottleneck(self.body(x))
