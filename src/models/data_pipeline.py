"""MNIST and Fashion-MNIST: download, checks, the split, and the tf.data pipeline."""

from __future__ import annotations

import gzip
import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.logger import get_logger

logger = get_logger(__name__)

SIDE = 28
N_INPUTS = SIDE * SIDE
N_CLASSES = 10
N_VAL = 6_000

CLASS_NAMES = {
    "mnist": [str(i) for i in range(N_CLASSES)],
    "fashion_mnist": ["T-shirt", "Trousers", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"],
}
URLS = {
    "mnist": "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "fashion_mnist": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
}
# MD5 sums published with the two datasets.
FILES = {
    "train-images-idx3-ubyte.gz": {
        "mnist": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "fashion_mnist": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    },
    "train-labels-idx1-ubyte.gz": {
        "mnist": "d53e105ee54ea40749a09fcbcd1e9432",
        "fashion_mnist": "25c81989df183df01b3e8a0aad5dffbe",
    },
    "t10k-images-idx3-ubyte.gz": {
        "mnist": "9fb629c4189551a2d022fa330f9573f3",
        "fashion_mnist": "bef4ecab320f06d8554ea6380940ec79",
    },
    "t10k-labels-idx1-ubyte.gz": {
        "mnist": "ec29112dd5afa0611ce80d1b7f02629c",
        "fashion_mnist": "bb300cfdad3c16e7a12a480ee83cd310",
    },
}


class DatasetUnavailable(Exception):
    """A dataset could not be downloaded, or what arrived is not the dataset."""


@dataclass(frozen=True)
class Split:
    """Pixels as bytes, [n, 28, 28], and labels as numbers."""

    images: np.ndarray
    labels: np.ndarray

    def take(self, n: int) -> Split:
        return Split(self.images[:n], self.labels[:n])


@dataclass(frozen=True)
class Dataset:
    train: Split
    val: Split
    test: Split


def _fetch(name: str, filename: str, folder: Path) -> bytes:
    path = folder / name / filename
    expected = FILES[filename][name]
    if path.exists():
        data = path.read_bytes()
        if hashlib.md5(data, usedforsecurity=False).hexdigest() == expected:
            return data
        logger.warning("damaged_file_downloaded_again", file=str(path))
    try:
        with urllib.request.urlopen(URLS[name] + filename, timeout=60) as response:
            data = response.read()
    except OSError as exc:
        raise DatasetUnavailable(f"Could not download {name} ({exc}). Check the internet connection and try again.") from exc
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != expected:
        raise DatasetUnavailable(f"The downloaded file {filename} for {name} is damaged or has changed.")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.part")
    partial.write_bytes(data)
    partial.replace(path)
    return data


def parse_idx(data: bytes) -> np.ndarray:
    """IDX: two zero bytes, the type (8 = bytes), the number of dimensions, the sizes, the values."""
    raw = gzip.decompress(data)
    if raw[:3] != b"\x00\x00\x08":
        raise DatasetUnavailable("This is not an IDX file of bytes.")
    n_dims = raw[3]
    shape = np.frombuffer(raw, dtype=">u4", count=n_dims, offset=4)
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * n_dims).reshape(shape)


def load_dataset(name: str, folder: Path, seed: int = 0) -> Dataset:
    """54,000 images to learn from, 6,000 to make choices with, and the 10,000 test images.

    The seed only decides which images are held back, so runs with different settings but the
    same seed are compared on the same images.
    """
    arrays = [parse_idx(_fetch(name, filename, folder)) for filename in FILES]
    order = np.random.default_rng(seed).permutation(len(arrays[0]))
    held, kept = order[:N_VAL], order[N_VAL:]
    return Dataset(
        train=Split(arrays[0][kept], arrays[1][kept]),
        val=Split(arrays[0][held], arrays[1][held]),
        test=Split(arrays[2], arrays[3]),
    )


def flatten(images: np.ndarray) -> np.ndarray:
    """Bytes from 0 to 255 become numbers from 0 to 1, one row per image."""
    return images.reshape(len(images), -1).astype(np.float32) / 255.0


def shift(x: tf.Tensor, most: int = 2) -> tf.Tensor:
    """Move an image by up to two pixels."""
    image = tf.pad(tf.reshape(x, [SIDE, SIDE]), [[most, most], [most, most]])
    return tf.reshape(tf.image.random_crop(image, [SIDE, SIDE]), [N_INPUTS])


def build_pipeline(split: Split, batch_size: int, seed: int = 0) -> tf.data.Dataset:
    """Shuffled batches of training images, prepared while the previous batch is being used.

    There are no labels: an autoencoder only ever sees the images.
    """
    data = tf.data.Dataset.from_tensor_slices(flatten(split.images))
    # A buffer as large as the data gives a real shuffle. A smaller one only mixes neighbours.
    data = data.shuffle(len(split.images), seed=seed, reshuffle_each_iteration=True)
    return data.batch(batch_size).prefetch(tf.data.AUTOTUNE)
