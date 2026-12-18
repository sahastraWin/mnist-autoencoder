"""Command line for training, comparing and using the autoencoders."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from experiments import store
from experiments.store import RunNotFound, RunResult
from src.config import ExperimentConfig, get_settings, load_config
from src.logger import configure_logging
from src.models.data_pipeline import DatasetUnavailable
from src.models.trainer import EpochRecord, TrainingDiverged

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Plain, denoising and variational autoencoders.")
console = Console()

RunId = Annotated[Optional[str], typer.Option("--run", help="A run id from `compare`. Wins over --model-type.")]
ModelTypeOption = Annotated[
    Optional[str], typer.Option("--model-type", help="ae, dae or vae: the newest run of this kind, on digits if there is one.")
]
Folder = Annotated[Path, typer.Option(help="Where the PNG files go.")]


@app.callback()
def _start() -> None:
    settings = get_settings()
    configure_logging(settings.var / "logs", settings.log_level)


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]{escape(message)}[/red]")
    return typer.Exit(1)


def _choose(run_id: str | None, model_type: str | None = None) -> RunResult:
    if run_id:
        try:
            return store.load(run_id)
        except RunNotFound as exc:
            raise _fail(str(exc)) from None
    if model_type not in (None, "ae", "dae", "vae"):
        raise _fail("--model-type is ae, dae or vae.")
    fitting = [r for r in store.list_runs() if model_type in (None, r.config.model_type)]
    if not fitting:
        raise _fail("There is no such run yet. Start with: python main.py train")
    return next((r for r in fitting if r.config.dataset == "mnist"), fitting[0])


def _print_epoch(e: EpochRecord) -> None:
    parts = f" (image {e.val.reconstruction:.1f} + KL {e.val.kl:.1f})" if e.val.kl else ""
    console.print(f"{e.epoch:>4}   train {e.train.total:.2f}   val {e.val.total:.2f}{parts}   {e.seconds:.1f} s", highlight=False)


@app.command()
def train(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path("experiments/configs/vae.yaml"),
    dataset: Annotated[Optional[str], typer.Option(help="mnist or fashion_mnist, instead of the one in the config.")] = None,
    epochs: Annotated[Optional[int], typer.Option(help="Instead of the number in the config.")] = None,
    beta: Annotated[Optional[float], typer.Option(help="Weight of the KL term, for a vae.")] = None,
    seed: Annotated[Optional[int], typer.Option()] = None,
) -> None:
    """Train one model and save it."""
    from experiments.experiment_runner import run_experiment

    given = {"dataset": dataset, "epochs": epochs, "beta": beta, "seed": seed}
    try:
        changes = {k: v for k, v in given.items() if v is not None}
        chosen = ExperimentConfig.model_validate({**load_config(config).model_dump(), **changes})
        r = run_experiment(chosen, on_epoch=_print_epoch)
    except (ValueError, TrainingDiverged, DatasetUnavailable) as exc:
        raise _fail(str(exc)) from None
    console.print(f"\nPSNR [bold]{r.quality.psnr:.2f} dB[/bold], SSIM [bold]{r.quality.ssim:.3f}[/bold] on the test images")
    if r.warning:
        console.print(f"[yellow]{escape(r.warning)}[/yellow]")
    console.print(f"Epoch {r.best_epoch} of {len(r.epochs)} kept. Saved as {r.id}", soft_wrap=True)


@app.command()
def compare() -> None:
    """All saved runs, sharpest copies first within each dataset."""
    runs = sorted(store.list_runs(), key=lambda r: (r.config.dataset != "mnist", -r.quality.psnr))
    if not runs:
        raise _fail("There are no runs yet. Start with: python main.py train")
    table = Table(box=None, pad_edge=False)
    for heading in ("Run", "PSNR", "SSIM", "KL", "5-NN"):
        table.add_column(heading, justify="left" if heading == "Run" else "right", no_wrap=True)
    for r in runs:
        kl = f"{r.test.kl:.1f}" if r.config.model_type == "vae" else "-"
        table.add_row(r.id, f"{r.quality.psnr:.2f}", f"{r.quality.ssim:.3f}", kl, f"{r.latent.knn_accuracy:.1%}")
    console.print(table)


@app.command()
def reconstruct(
    image: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    model_type: ModelTypeOption = None,
    run: RunId = None,
    folder: Folder = Path("var/plots"),
) -> None:
    """Put a picture through a model and save both side by side."""
    import tensorflow as tf

    from src.models import visualizer
    from src.models.data_pipeline import flatten
    from src.models.imaging import UnusableImage, prepare_image
    from src.models.metrics import quality

    result = _choose(run, model_type)
    try:
        x = tf.constant(flatten(prepare_image(image.read_bytes(), result.config.dataset)[None]))
    except UnusableImage as exc:
        raise _fail(str(exc)) from None
    y = store.load_model(result.id).reconstruct(x)
    q = quality(x, y)
    path = visualizer.save_rows({"Input": x.numpy(), "Output": y.numpy()}, folder / f"reconstruct-{result.id}.png")
    console.print(f"PSNR {q.psnr:.2f} dB, SSIM {q.ssim:.3f}. Saved {path}", soft_wrap=True)


@app.command()
def generate(
    model_type: ModelTypeOption = "vae",
    run: RunId = None,
    n_samples: Annotated[int, typer.Option(min=1, max=400)] = 64,
    seed: Annotated[int, typer.Option()] = 0,
    folder: Folder = Path("var/plots"),
) -> None:
    """Make new images from random codes."""
    from src.models import visualizer

    result = _choose(run, model_type)
    path = visualizer.generation(result, store.load_model(result.id), folder / f"generate-{result.id}.png", n_samples, seed)
    if result.latent.source.fitted:
        console.print("This is not a vae. The codes come from a normal distribution that was fitted to its codes.")
    console.print(f"Saved {path}", soft_wrap=True)


@app.command()
def interpolate(
    model_type: ModelTypeOption = "vae",
    run: RunId = None,
    digit1: Annotated[int, typer.Option(min=0, max=9)] = 3,
    digit2: Annotated[int, typer.Option(min=0, max=9)] = 8,
    steps: Annotated[int, typer.Option(min=3, max=30)] = 10,
    folder: Folder = Path("var/plots"),
) -> None:
    """Walk from the code of one class to the code of another."""
    import numpy as np
    import tensorflow as tf

    from experiments.examples import get_examples
    from src.models import visualizer
    from src.models.data_pipeline import flatten

    result = _choose(run, model_type)
    found = get_examples(result.config.dataset)
    a, b = (tf.constant(flatten(found.images[np.flatnonzero(found.labels == d)[0]][None])) for d in (digit1, digit2))
    frames = store.load_model(result.id).interpolate(a, b, steps)[:, 0].numpy()
    path = visualizer.save_rows({result.config.name: frames}, folder / f"interpolate-{digit1}-{digit2}-{result.id}.png")
    console.print(f"Saved {path}", soft_wrap=True)


@app.command()
def plots(folder: Folder = Path("var/plots")) -> None:
    """Draw the eight plots for the newest runs on digits."""
    from src.models.visualizer import save_all

    kinds = {}
    for name, model_type in (("ae", "ae"), ("dae", "dae"), ("vae", "vae")):
        runs = [r for r in store.list_runs() if r.config.model_type == model_type and r.config.dataset == "mnist"]
        runs = [r for r in runs if name != "vae" or r.config.latent_dim == 2] or runs
        if not runs:
            raise _fail(f"The plots need a {name} run on mnist.")
        # A plain autoencoder with a long code shows the method better than one with two numbers.
        kinds[name] = max(runs, key=lambda r: r.config.latent_dim)
    for path in save_all(kinds["ae"], kinds["dae"], kinds["vae"], folder):
        console.print(str(path), soft_wrap=True)


@app.command()
def benchmark(seeds: Annotated[int, typer.Option(min=1)] = 3) -> None:
    """Train and measure everything in the README. Replaces the models that come with the project."""
    from benchmarks.model_benchmark import run

    run(console, seeds)


@app.command()
def serve(host: Annotated[str, typer.Option(help="Address to listen on. The API has no login.")] = "127.0.0.1") -> None:
    """Start the web API."""
    import uvicorn

    uvicorn.run("src.api.app:app", host=host, port=get_settings().api_port)


if __name__ == "__main__":
    app()
