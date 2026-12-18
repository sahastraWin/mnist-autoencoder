"""The web API."""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Any

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from experiments import store
from experiments.examples import get_examples
from experiments.store import Generation, NoiseResult, RunNotFound, RunResult
from experiments.training_job import Busy, JobState, TrainingJob
from src.config import CONFIGS, PROJECT_ROOT, Damage, DatasetName, ExperimentConfig, get_settings, load_config
from src.logger import configure_logging
from src.models.autoencoder.autoencoder import Autoencoder
from src.models.data_pipeline import CLASS_NAMES, SIDE, flatten
from src.models.denoising.noise import NOISE
from src.models.imaging import UnusableImage, prepare_image
from src.models.judge import get_judge
from src.models.latent import draw_codes
from src.models.metrics import Quality, quality
from src.models.trainer import Terms

job = TrainingJob()

BENCHMARK = PROJECT_ROOT / "benchmarks" / "results.json"

RunId = Annotated[str, Field(max_length=200)]


class RunSummary(BaseModel):
    id: str
    created_at: datetime
    config: ExperimentConfig
    pretrained: bool
    epochs: int
    best_epoch: int
    seconds: float
    parameters: int
    test: Terms
    quality: Quality
    noise: list[NoiseResult]
    generation: Generation
    knn_accuracy: float
    active_dimensions: int | None
    warning: str | None


class Examples(BaseModel):
    """Test images to choose from. `pixels` are 784 bytes in base64."""

    pixels: list[str]
    labels: list[int]
    class_names: list[str]


class Picture(BaseModel):
    """One of the examples, or a drawing as a data URL."""

    example: int | None = Field(None, ge=0)
    # 7 MB of base64 hold about 5 MB.
    image: str | None = Field(None, max_length=7_000_000)


class RepairRequest(BaseModel):
    dataset: DatasetName
    run_ids: list[RunId] = Field(min_length=1, max_length=8)
    picture: Picture
    damage: Damage | None = None
    level: float = Field(0.3, ge=0, le=1)
    # A grey-level square of this size is wiped out. No model has been trained on that.
    hole: int = Field(0, ge=0, le=20)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class Repaired(BaseModel):
    run_id: str
    pixels: str
    quality: Quality


class RepairAnswer(BaseModel):
    clean: str
    damaged: str
    damaged_quality: Quality
    repaired: list[Repaired]


class BlendRequest(BaseModel):
    dataset: DatasetName
    run_ids: list[RunId] = Field(min_length=1, max_length=8)
    first: Picture
    second: Picture
    steps: int = Field(11, ge=3, le=21)


class Read(BaseModel):
    """An image, and what the judge takes it for."""

    pixels: str
    label: int
    certainty: float


class Strip(BaseModel):
    # None for the plain cross-fade of pixels, which is there for comparison.
    run_id: str | None
    frames: list[Read]


@lru_cache(maxsize=16)
def _model(run_id: str) -> Autoencoder:
    return store.load_model(run_id)


@lru_cache(maxsize=64)
def _result(run_id: str) -> RunResult:
    return store.load(run_id)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.var / "logs", settings.log_level)
    yield
    job.stop()


app = FastAPI(title="mnist-autoencoder", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().allowed_origins.split(",")],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RunNotFound)
async def _not_found(request: Request, exc: RunNotFound) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=404)


def _encode(image: np.ndarray) -> str:
    return base64.b64encode((np.asarray(image).reshape(-1) * 255).round().astype(np.uint8).tobytes()).decode()


def _read(images: tf.Tensor, dataset: str) -> list[Read]:
    sure = get_judge(dataset).probabilities(images)
    return [
        Read(pixels=_encode(image), label=int(p.argmax()), certainty=round(float(p.max()), 3))
        for image, p in zip(images.numpy(), sure, strict=True)
    ]


def _open(picture: Picture, dataset: str) -> tf.Tensor:
    """[1, 784] from an example or a drawing."""
    if picture.example is not None:
        images = get_examples(dataset).images
        if picture.example >= len(images):
            raise HTTPException(422, "There is no such example.")
        return tf.constant(flatten(images[picture.example][None]))
    if not picture.image:
        raise HTTPException(422, "Choose an example or draw something.")
    try:
        prepared = prepare_image(base64.b64decode(picture.image.partition(",")[2], validate=True), dataset)
    except binascii.Error:
        raise HTTPException(422, "The image did not arrive in one piece.") from None
    except UnusableImage as exc:
        raise HTTPException(422, str(exc)) from None
    return tf.constant(flatten(prepared[None]))


def _check(run_ids: list[str], dataset: str) -> None:
    for run_id in run_ids:
        if _result(run_id).config.dataset != dataset:
            raise HTTPException(422, f"{run_id} was trained on other images.")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "tensorflow": tf.__version__}


@app.get("/api/presets")
def presets() -> list[ExperimentConfig]:
    return [load_config(CONFIGS / f"{name}.yaml") for name in ("vae", "vae_32d", "vanilla_ae", "denoising_ae", "ae_2d")]


@app.get("/api/examples/{dataset}")
def examples(dataset: DatasetName) -> Examples:
    found = get_examples(dataset)
    return Examples(
        pixels=[base64.b64encode(i.tobytes()).decode() for i in found.images],
        labels=found.labels.tolist(),
        class_names=CLASS_NAMES[dataset],
    )


@app.get("/api/runs")
def runs() -> list[RunSummary]:
    return [
        RunSummary(
            id=r.id,
            created_at=r.created_at,
            config=r.config,
            pretrained=store.is_pretrained(r.id),
            epochs=len(r.epochs),
            best_epoch=r.best_epoch,
            seconds=r.seconds,
            parameters=r.parameters,
            test=r.test,
            quality=r.quality,
            noise=r.noise,
            generation=r.generation,
            knn_accuracy=r.latent.knn_accuracy,
            active_dimensions=r.latent.active_dimensions,
            warning=r.warning,
        )
        for r in store.list_runs()
    ]


@app.get("/api/runs/{run_id}")
def run(run_id: str) -> RunResult:
    return store.load(run_id)


@app.get("/api/runs/{run_id}/decoder")
def decoder(run_id: str) -> Response:
    """The weights of the decoder as 32-bit numbers, for decoding in the browser.

    For each layer: the number of inputs and of outputs, the weights row by row, the biases.
    """
    parts = []
    for layer in _model(run_id).decoder.dense_layers:
        assert layer.b is not None
        parts += [np.array(layer.W.shape, np.float32), layer.W.numpy().ravel(), layer.b.numpy()]
    data = np.concatenate(parts).astype("<f4").tobytes()
    return Response(data, media_type="application/octet-stream")


@app.delete("/api/runs/{run_id}", status_code=204)
def delete_run(run_id: str) -> None:
    if store.is_pretrained(run_id):
        raise HTTPException(409, "This run is part of the project and is kept.")
    store.delete(run_id)
    _model.cache_clear()
    _result.cache_clear()


@app.get("/api/runs/{run_id}/generate")
def generate(
    run_id: str, n: Annotated[int, Field(ge=1, le=100)] = 48, seed: Annotated[int, Field(ge=0, le=2**31 - 1)] = 0
) -> list[Read]:
    """New images from random codes."""
    result = _result(run_id)
    return _read(_model(run_id).decode(draw_codes(result.latent.source, n, seed)), result.config.dataset)


@app.post("/api/repair")
def repair(request: RepairRequest) -> RepairAnswer:
    """Damage an image and let several models reconstruct it."""
    _check(request.run_ids, request.dataset)
    clean = _open(request.picture, request.dataset)
    damaged = clean
    if request.damage:
        damaged = NOISE[request.damage](damaged, request.level, (request.seed, 0))
    if request.hole:
        mask = np.ones((SIDE, SIDE), np.float32)
        top, left = np.random.default_rng(request.seed).integers(4, SIDE - 4 - request.hole + 1, 2)
        mask[top : top + request.hole, left : left + request.hole] = 0
        damaged = damaged * mask.reshape(1, -1)
    repaired = []
    for run_id in request.run_ids:
        image = _model(run_id).reconstruct(damaged)
        repaired.append(Repaired(run_id=run_id, pixels=_encode(image), quality=quality(clean, image)))
    return RepairAnswer(
        clean=_encode(clean), damaged=_encode(damaged), damaged_quality=quality(clean, damaged), repaired=repaired
    )


@app.post("/api/blend")
def blend(request: BlendRequest) -> list[Strip]:
    """Walk from the code of one image to the code of another, and decode on the way."""
    _check(request.run_ids, request.dataset)
    a, b = _open(request.first, request.dataset), _open(request.second, request.dataset)
    share = tf.constant(np.linspace(0, 1, request.steps, dtype=np.float32)[:, None])
    strips = [Strip(run_id=None, frames=_read((1 - share) * a + share * b, request.dataset))]
    for run_id in request.run_ids:
        frames = _model(run_id).interpolate(a, b, request.steps)[:, 0]
        strips.append(Strip(run_id=run_id, frames=_read(frames, request.dataset)))
    return strips


@app.get("/api/benchmark")
def benchmark() -> Any:
    """What `python main.py benchmark` measured."""
    try:
        return json.loads(BENCHMARK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(404, "There are no measurements. Start them with: python main.py benchmark") from None


@app.get("/api/training")
def training() -> JobState:
    return job.state()


@app.post("/api/training", status_code=202)
def start_training(config: ExperimentConfig) -> JobState:
    try:
        return job.start(config)
    except Busy as exc:
        raise HTTPException(409, str(exc)) from None


@app.delete("/api/training")
def stop_training() -> JobState:
    return job.stop()
