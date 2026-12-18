"""No test downloads anything: the images are ten made-up patterns with noise."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pytest
import tensorflow as tf

from experiments import examples, experiment_runner, store
from src.config import ExperimentConfig, Settings, get_settings
from src.models import judge
from src.models.data_pipeline import Dataset, Split


def make_split(n: int, seed: int) -> Split:
    patterns = np.random.default_rng(0).integers(0, 2, (10, 28, 28)) * 200
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 10, n)
    images = np.clip(patterns[labels] + rng.integers(0, 56, (n, 28, 28)), 0, 255).astype(np.uint8)
    return Split(images, labels)


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "var"))
    monkeypatch.setattr(store, "PRETRAINED", tmp_path / "pretrained")
    get_settings.cache_clear()
    tf.random.set_seed(0)
    yield get_settings()
    get_settings.cache_clear()


@pytest.fixture(scope="session")
def small_judge():
    tf.random.set_seed(0)
    return judge.train_judge(Dataset(make_split(1500, 1), make_split(10, 2), make_split(205, 3)), epochs=4)


@pytest.fixture
def dataset(monkeypatch, tmp_path, small_judge):
    data = Dataset(make_split(600, 1), make_split(200, 2), make_split(205, 3))
    monkeypatch.setattr(experiment_runner, "get_dataset", lambda name: data)
    folder = tmp_path / "shipped"
    monkeypatch.setattr(judge, "FOLDER", folder)
    monkeypatch.setattr(examples, "FOLDER", folder)
    for name in ("mnist", "fashion_mnist"):
        judge.save_judge(small_judge, folder / f"judge-{name}.npz")
        examples.save_examples(data.test, folder / f"examples-{name}.npz")
    judge.get_judge.cache_clear()
    examples.get_examples.cache_clear()
    yield data
    judge.get_judge.cache_clear()
    examples.get_examples.cache_clear()


@pytest.fixture
def config():
    return ExperimentConfig(
        name="small", model_type="vae", latent_dim=2, hidden_units=[32], epochs=3, batch_size=32, learning_rate=0.01
    )
