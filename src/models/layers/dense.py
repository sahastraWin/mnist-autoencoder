"""A fully connected layer, y = x W + b, on tf.Module."""

from __future__ import annotations

import math
from typing import Literal, Optional

import tensorflow as tf

InitStrategy = Literal["he", "glorot", "lecun"]

# truncated_normal redraws values beyond two standard deviations, which leaves a spread of only
# 0.88 of what was asked for. Dividing by it gives the variance that the formulas mean.
TRUNCATED_STDDEV = 0.87962566103423978


def init_stddev(strategy: InitStrategy, fan_in: int, fan_out: int) -> float:
    """The spread that keeps a signal about as strong after the layer as before it.

    he      2 / fan_in               ReLU removes half of the signal, so the weights make up for it
    glorot  2 / (fan_in + fan_out)   for tanh, sigmoid and the linear output
    lecun   1 / fan_in               keeps only the forward signal
    """
    variance = {"he": 2 / fan_in, "glorot": 2 / (fan_in + fan_out), "lecun": 1 / fan_in}[strategy]
    return math.sqrt(variance)


class DenseLayer(tf.Module):
    def __init__(
        self, in_features: int, out_features: int, name: str, use_bias: bool = True, init_strategy: InitStrategy = "he"
    ) -> None:
        super().__init__(name=name)
        self.in_features, self.out_features = in_features, out_features
        self.init_stddev = init_stddev(init_strategy, in_features, out_features)
        self.W = tf.Variable(
            tf.random.truncated_normal([in_features, out_features], stddev=self.init_stddev / TRUNCATED_STDDEV), name="W"
        )
        self.b: Optional[tf.Variable] = tf.Variable(tf.zeros([out_features]), name="b") if use_bias else None

    def __call__(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        y = tf.matmul(x, self.W)
        return y if self.b is None else y + self.b
