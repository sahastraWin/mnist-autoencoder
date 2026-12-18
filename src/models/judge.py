"""A small classifier that looks at generated images.

Nobody can say what the right answer is for an image that a model made up. The judge can say
whether it looks like one of the ten classes, and how a whole batch compares with real images.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import PROJECT_ROOT
from src.logger import get_logger
from src.models.autoencoder.encoder import Body
from src.models.data_pipeline import N_CLASSES, N_INPUTS, Dataset, flatten, shift
from src.models.layers.activations import log_softmax
from src.models.layers.dense import DenseLayer
from src.models.losses import cross_entropy
from src.models.metrics import frechet_distance
from src.models.optimizers import Adam

logger = get_logger(__name__)

FOLDER = PROJECT_ROOT / "experiments" / "pretrained"


class Judge(tf.Module):
    def __init__(self) -> None:
        super().__init__(name="judge")
        self.body = Body([N_INPUTS, 256, 64], "judge")
        self.output = DenseLayer(64, N_CLASSES, "output", init_strategy="glorot")

    def features(self, x: tf.Tensor) -> tf.Tensor:
        return self.body(x)

    def probabilities(self, x: tf.Tensor) -> np.ndarray:
        return tf.exp(log_softmax(self.output(self.body(x)))).numpy()

    def accuracy(self, x: tf.Tensor, labels: np.ndarray) -> float:
        return float((self.probabilities(x).argmax(axis=1) == labels).mean())

    def distance(self, made: tf.Tensor, real: tf.Tensor) -> float:
        """Fréchet distance between made and real images, in what the judge sees in them."""
        return frechet_distance(self.features(made).numpy(), self.features(real).numpy())


def train_judge(data: Dataset, epochs: int = 15, seed: int = 0) -> Judge:
    tf.random.set_seed(seed)
    judge = Judge()
    optimizer = Adam(judge.trainable_variables)

    @tf.function(reduce_retracing=True)
    def step(x: tf.Tensor, y: tf.Tensor) -> None:
        with tf.GradientTape() as tape:
            loss = cross_entropy(y, judge.output(judge.body(x)))
        optimizer.apply(tape.gradient(loss, judge.trainable_variables))

    labels = np.eye(N_CLASSES, dtype=np.float32)[data.train.labels]
    batches = tf.data.Dataset.from_tensor_slices((flatten(data.train.images), labels)).shuffle(len(labels), seed=seed)
    batches = batches.map(lambda x, y: (shift(x), y), num_parallel_calls=tf.data.AUTOTUNE).batch(128).prefetch(tf.data.AUTOTUNE)
    for epoch in range(epochs):
        optimizer.lr.assign(0.001 * (1 - epoch / epochs))
        for x, y in batches:
            step(x, y)
    logger.info("judge_trained", accuracy=judge.accuracy(tf.constant(flatten(data.test.images)), data.test.labels))
    return judge


def save_judge(judge: Judge, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, *(v.numpy() for v in judge.trainable_variables))


@lru_cache(maxsize=2)
def get_judge(dataset: str) -> Judge:
    """The judge that comes with the project."""
    judge = Judge()
    with np.load(FOLDER / f"judge-{dataset}.npz") as saved:
        for i, variable in enumerate(judge.trainable_variables):
            variable.assign(saved[f"arr_{i}"])
    return judge
