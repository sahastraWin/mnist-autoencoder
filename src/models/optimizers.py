"""Adam, from its update rule.

The state is kept in tf.Variable, so that an update can be compiled with tf.function. A plain
Python number would be read once while compiling and then stay the same for ever.
"""

from __future__ import annotations

from collections.abc import Sequence

import tensorflow as tf


class Optimizer:
    def __init__(self, parameters: Sequence[tf.Variable], lr: float) -> None:
        self.parameters = list(parameters)
        self.lr = tf.Variable(lr, trainable=False, dtype=tf.float32)

    def _slots(self) -> list[tf.Variable]:
        return [tf.Variable(tf.zeros_like(p), trainable=False) for p in self.parameters]

    def apply(self, gradients: Sequence[tf.Tensor]) -> None:
        raise NotImplementedError


class Adam(Optimizer):
    """A step size for every parameter, from running means of its gradient and squared gradient.

    Both means start at zero. After one step the first is only 0.1 of the gradient, and the second
    0.001 of its square. Dividing by (1 - beta^t) removes that bias.
    """

    def __init__(
        self,
        parameters: Sequence[tf.Variable],
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(parameters, lr)
        self.beta1, self.beta2, self.epsilon = beta1, beta2, epsilon
        self.t = tf.Variable(0.0, trainable=False)
        self.m, self.v = self._slots(), self._slots()

    def apply(self, gradients: Sequence[tf.Tensor]) -> None:
        self.t.assign_add(1.0)
        correct_m = 1.0 - tf.pow(self.beta1, self.t)
        correct_v = 1.0 - tf.pow(self.beta2, self.t)
        for p, g, m, v in zip(self.parameters, gradients, self.m, self.v, strict=True):
            m.assign(self.beta1 * m + (1.0 - self.beta1) * g)
            v.assign(self.beta2 * v + (1.0 - self.beta2) * tf.square(g))
            p.assign_sub(self.lr * (m / correct_m) / (tf.sqrt(v / correct_v) + self.epsilon))
