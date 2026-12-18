"""The eight plots, as PNG files."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib.figure import Figure

from experiments import store
from experiments.examples import get_examples
from experiments.store import RunResult
from src.models.autoencoder.autoencoder import Autoencoder
from src.models.data_pipeline import CLASS_NAMES, N_CLASSES, SIDE, flatten
from src.models.denoising.noise import gaussian
from src.models.latent import draw_codes
from src.models.metrics import psnr

BLUE, AMBER = "#2c6a94", "#c77d0a"


def _save(figure: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)
    return path


def _sheet(images: np.ndarray, columns: int) -> np.ndarray:
    """Many images as one, with a thin line between them."""
    rows = -(-len(images) // columns)
    sheet = np.full((rows * (SIDE + 1) - 1, columns * (SIDE + 1) - 1), 0.35)
    for i, image in enumerate(images):
        top, left = (i // columns) * (SIDE + 1), (i % columns) * (SIDE + 1)
        sheet[top : top + SIDE, left : left + SIDE] = image.reshape(SIDE, SIDE)
    return sheet


def save_rows(rows: dict[str, np.ndarray], path: Path) -> Path:
    """One row of images for each name."""
    columns = max(len(images) for images in rows.values())
    figure, axis = plt.subplots(figsize=(1.0 + 0.95 * columns, 0.95 * len(rows)))
    axis.imshow(_sheet(np.concatenate(list(rows.values())), columns), cmap="gray", vmin=0, vmax=1)
    axis.set_yticks([SIDE / 2 + i * (SIDE + 1) for i in range(len(rows))], list(rows))
    axis.set_xticks([])
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    return _save(figure, path)


def _one_per_class(dataset: str) -> tf.Tensor:
    found = get_examples(dataset)
    return tf.constant(flatten(found.images[[int(np.flatnonzero(found.labels == c)[0]) for c in range(N_CLASSES)]]))


def reconstructions(ae: RunResult, dae: RunResult, vae: RunResult, path: Path) -> Path:
    x = _one_per_class(ae.config.dataset)
    damaged = gaussian(x, dae.config.noise_level if dae.config.noise == "gaussian" else 0.2, seed=(0, 0))
    return save_rows(
        {
            "Original": x.numpy(),
            "Plain": store.load_model(ae.id).reconstruct(x).numpy(),
            f"Variational, {vae.config.latent_dim}": store.load_model(vae.id).reconstruct(x).numpy(),
            "With noise": damaged.numpy(),
            "Denoising": store.load_model(dae.id).reconstruct(damaged).numpy(),
        },
        path,
    )


def codes(run: RunResult, path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(7, 6.2))
    points, labels = np.array(run.latent.points), np.array(run.latent.labels)
    for c, name in enumerate(CLASS_NAMES[run.config.dataset]):
        axis.scatter(points[labels == c, 0], points[labels == c, 1], s=9, color=plt.get_cmap("tab10")(c), label=name)
    left, right, bottom, top = run.latent.plane.extent
    axis.set(xlim=(left, right), ylim=(bottom, top), title=f"Codes of {len(points)} test images ({run.config.name})")
    axis.legend(title="Class", bbox_to_anchor=(1.01, 1), loc="upper left", markerscale=2, frameon=False)
    return _save(figure, path)


def atlas(run: RunResult, model: Autoencoder, path: Path, n: int = 20) -> Path:
    """What the decoder makes of every place on the map."""
    plane = run.latent.plane
    left, right, bottom, top = plane.extent
    a, b = np.meshgrid(np.linspace(left, right, n), np.linspace(top, bottom, n))
    z = np.array(plane.origin) + a.reshape(-1, 1) * np.array(plane.right) + b.reshape(-1, 1) * np.array(plane.up)
    figure, axis = plt.subplots(figsize=(8, 8))
    sheet = _sheet(model.decode(tf.constant(z.astype(np.float32))).numpy(), n)
    axis.imshow(sheet, cmap="gray", vmin=0, vmax=1, extent=plane.extent)
    axis.set_title(f"Decoded images from every part of the map ({run.config.name})")
    return _save(figure, path)


def interpolation(ae: RunResult, vae: RunResult, path: Path, first: int = 3, second: int = 8) -> Path:
    x = _one_per_class(ae.config.dataset)
    a, b = x[first : first + 1], x[second : second + 1]
    share = np.linspace(0, 1, 10, dtype=np.float32)[:, None]
    rows = {"Pixels": ((1 - share) * a + share * b).numpy()}
    for name, run in (("Plain", ae), (f"Variational, {vae.config.latent_dim}", vae)):
        rows[name] = store.load_model(run.id).interpolate(a, b, 10)[:, 0].numpy()
    return save_rows(rows, path)


def loss_terms(vae: RunResult, path: Path) -> Path:
    epochs = [e.epoch for e in vae.epochs]
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    top.plot(epochs, [e.val.reconstruction for e in vae.epochs], color=BLUE)
    top.set_ylabel("Reconstruction (nats)")
    bottom.plot(epochs, [e.val.kl for e in vae.epochs], color=AMBER)
    bottom.set(ylabel="KL (nats)", xlabel="Epoch")
    top.set_title(f"The two terms on validation images ({vae.config.name})")
    return _save(figure, path)


def denoising(ae: RunResult, dae: RunResult, path: Path) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=[1.1, 1])
    levels = [n.level for n in dae.noise]
    axes[0].plot(levels, [n.before for n in dae.noise], "--", color="grey", label="Damaged image")
    axes[0].plot(levels, [n.after for n in ae.noise], "o-", color=BLUE, label="After the plain model")
    axes[0].plot(levels, [n.after for n in dae.noise], "o-", color=AMBER, label="After the denoising model")
    axes[0].set(xlabel="Noise (standard deviation)", ylabel="PSNR against the clean image (dB)")
    axes[0].legend(frameon=False)
    x = _one_per_class(dae.config.dataset)[4:5]
    model, images = store.load_model(dae.id), []
    damaged = [gaussian(x, level, seed=(0, 0)) for level in levels]
    for row in ([x] * len(levels), damaged, [model.reconstruct(d) for d in damaged]):
        images += [i.numpy()[0] for i in row]
    axes[1].imshow(_sheet(np.array(images), len(levels)), cmap="gray", vmin=0, vmax=1)
    axes[1].set_yticks([SIDE / 2 + i * (SIDE + 1) for i in range(3)], ["Original", "Damaged", "Denoised"])
    scores = [float(psnr(x, model.reconstruct(d))[0]) for d in damaged]
    axes[1].set_xticks(
        [SIDE / 2 + i * (SIDE + 1) for i in range(len(levels))],
        [f"{level}\n{score:.1f} dB" for level, score in zip(levels, scores, strict=True)],
    )
    axes[1].tick_params(length=0)
    return _save(figure, path)


def generation(run: RunResult, model: Autoencoder, path: Path, n: int = 64, seed: int = 0) -> Path:
    made = model.decode(draw_codes(run.latent.source, n, seed)).numpy()
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.imshow(_sheet(made, int(np.ceil(np.sqrt(n)))), cmap="gray", vmin=0, vmax=1)
    axis.axis("off")
    axis.set_title(f"New images from random codes ({run.config.name})")
    return _save(figure, path)


def similarity(ae: RunResult, vae: RunResult, path: Path) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    for axis, run in zip(axes, (ae, vae), strict=True):
        shown = axis.imshow(np.array(run.ssim_map).reshape(SIDE, SIDE), cmap="viridis", vmin=0.4, vmax=1)
        axis.set_title(f"{run.config.name}, mean SSIM {run.quality.ssim:.3f}")
        axis.axis("off")
    figure.colorbar(shown, ax=axes, label="Structural similarity")
    return _save(figure, path)


def save_all(ae: RunResult, dae: RunResult, vae: RunResult, folder: Path) -> list[Path]:
    model = store.load_model(vae.id)
    return [
        reconstructions(ae, dae, vae, folder / "1-reconstructions.png"),
        codes(vae, folder / "2-codes.png"),
        atlas(vae, model, folder / "3-atlas.png"),
        interpolation(ae, vae, folder / "4-interpolation.png"),
        loss_terms(vae, folder / "5-loss-terms.png"),
        denoising(ae, dae, folder / "6-denoising.png"),
        generation(vae, model, folder / "7-generation.png"),
        similarity(ae, vae, folder / "8-similarity.png"),
    ]
