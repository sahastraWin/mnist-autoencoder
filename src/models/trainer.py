"""One training loop on tf.GradientTape for all three models."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import tensorflow as tf

from src.logger import get_logger
from src.models.autoencoder.autoencoder import Autoencoder, Seed
from src.models.losses import Loss, total_loss
from src.models.optimizers import Adam

logger = get_logger(__name__)

# The same damage and the same samples after every epoch. Otherwise a lucky draw could look like
# progress, and decide which epoch is kept.
FIXED: Seed = (20, 26)


class TrainingDiverged(Exception):
    """The loss became infinite or NaN. Nothing learned after that point is usable."""


@dataclass(frozen=True)
class Terms:
    total: float
    reconstruction: float
    kl: float


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train: Terms
    val: Terms
    grad_norm: float
    clipped_share: float
    seconds: float


@dataclass
class TrainingHistory:
    epochs: list[EpochRecord] = field(default_factory=list)
    best_epoch: int = 0
    early_stopped: bool = False
    cancelled: bool = False
    seconds: float = 0.0
    images_per_second: float = 0.0


class Trainer:
    def __init__(
        self,
        model: Autoencoder,
        learning_rate: float = 0.001,
        loss: str = "bce",
        beta: float = 1.0,
        clip_norm: float = 1000.0,
        patience: int = 10,
    ) -> None:
        self.model, self.loss, self.beta = model, loss, beta
        self.clip_norm, self.patience = clip_norm, patience
        self.optimizer = Adam(model.parameters, lr=learning_rate)
        # Compiled, a step is several times faster than running each operation from Python.
        self.train_step = tf.function(self._train_step, reduce_retracing=True)
        self._measure = tf.function(lambda x: total_loss(x, model(x, seed=FIXED), loss, beta))

    def _train_step(self, x: tf.Tensor) -> tuple[Loss, tf.Tensor]:
        """One update. Returns the loss and the length of the gradient before clipping."""
        with tf.GradientTape() as tape:
            loss = total_loss(x, self.model(x), self.loss, self.beta)
        gradients = tape.gradient(loss.total, self.model.parameters)
        norm = tf.sqrt(tf.add_n([tf.reduce_sum(tf.square(g)) for g in gradients]))
        # Shorten the whole gradient, so that it keeps its direction.
        shrink = self.clip_norm / tf.maximum(norm, self.clip_norm)
        self.optimizer.apply([g * shrink for g in gradients])
        return loss, norm

    def evaluate(self, x: tf.Tensor) -> Terms:
        return Terms(*(float(v) for v in self._measure(x)))

    def fit(
        self,
        batches: tf.data.Dataset,
        train: tf.Tensor,
        val: tf.Tensor,
        epochs: int,
        on_epoch: Callable[[EpochRecord], None] = lambda record: None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> TrainingHistory:
        """Train, then go back to the weights with the lowest validation loss.

        `train` is a fixed sample of the training images. It is scored after each epoch in the
        same way as `val`, so that the two can be compared.
        """
        history = TrainingHistory()
        best_loss, best_weights = math.inf, [p.numpy() for p in self.model.parameters]
        images, stepping = 0, 0.0
        began = time.perf_counter()

        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            norms = []
            for x in batches:
                if should_stop():
                    history.cancelled = True
                    break
                _, norm = self.train_step(x)
                norms.append(norm)
                images += len(x)
            if history.cancelled:
                break  # a half-finished epoch is dropped
            length = tf.stack(norms)
            mean_norm = float(tf.reduce_mean(length))
            stepping += time.perf_counter() - started

            on_train, on_val = self.evaluate(train), self.evaluate(val)
            if not all(map(math.isfinite, (mean_norm, on_train.total, on_val.total))):
                raise TrainingDiverged(f"The loss was no longer a number in epoch {epoch}. Try a lower learning rate.")
            record = EpochRecord(
                epoch=epoch,
                train=on_train,
                val=on_val,
                grad_norm=mean_norm,
                clipped_share=float(tf.reduce_mean(tf.cast(length > self.clip_norm, tf.float32))),
                seconds=time.perf_counter() - started,
            )
            history.epochs.append(record)
            logger.info("epoch_done", epoch=epoch, train=on_train.total, val=on_val.total, val_kl=on_val.kl)
            on_epoch(record)

            if on_val.total < best_loss:
                best_loss, history.best_epoch = on_val.total, epoch
                best_weights = [p.numpy() for p in self.model.parameters]
            elif epoch - history.best_epoch >= self.patience:
                history.early_stopped = True
                break

        for parameter, value in zip(self.model.parameters, best_weights, strict=True):
            parameter.assign(value)
        history.seconds = time.perf_counter() - began
        history.images_per_second = images / stepping if stepping else 0.0
        return history
