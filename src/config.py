"""Settings from the environment, and the description of an experiment."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = PROJECT_ROOT / "experiments" / "configs"

DatasetName = Literal["mnist", "fashion_mnist"]
ModelType = Literal["ae", "dae", "vae"]
Damage = Literal["gaussian", "salt_pepper", "masking"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    data_dir: Path = Path("var")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_port: int = Field(8050, ge=1, le=65535)
    allowed_origins: str = "http://localhost:3050"

    @property
    def var(self) -> Path:
        folder = self.data_dir.expanduser()
        return folder if folder.is_absolute() else PROJECT_ROOT / folder

    @property
    def datasets(self) -> Path:
        return self.var / "datasets"

    @property
    def runs(self) -> Path:
        return self.var / "runs"


@lru_cache
def get_settings() -> Settings:
    return Settings()


class ExperimentConfig(BaseModel):
    """Everything that decides how a run turns out."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40, pattern=r"^[\w .-]+$")]
    model_type: ModelType
    dataset: DatasetName = "mnist"
    latent_dim: int = Field(32, ge=2, le=256)
    hidden_units: list[Annotated[int, Field(ge=1, le=1024)]] = Field([256, 128], min_length=1, max_length=4)
    # Only for the denoising autoencoder. The spread of the noise for gaussian, otherwise the
    # share of pixels that are damaged.
    noise: Damage = "gaussian"
    noise_level: float = Field(0.2, gt=0, lt=1)
    # Only for the variational autoencoder.
    beta: float = Field(1.0, ge=0, le=100)
    loss: Literal["bce", "mse"] = "bce"
    learning_rate: float = Field(0.001, gt=0, le=10)
    batch_size: int = Field(128, ge=8, le=2048)
    epochs: int = Field(30, ge=1, le=200)
    early_stopping_patience: int = Field(10, ge=1, le=200)
    clip_norm: float = Field(1000.0, gt=0)
    seed: int = Field(0, ge=0, le=2**31 - 1)


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
