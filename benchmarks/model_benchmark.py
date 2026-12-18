"""Trains and measures everything that the README and the web app show.

1. The judge and the examples for each dataset
2. The five configs on both datasets, with several seeds. Seed 0 comes with the project.
3. The same VAE with different values of beta
"""

from __future__ import annotations

import json
import os
import platform
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tensorflow as tf
from rich.console import Console

from experiments import examples, store
from experiments.experiment_runner import get_dataset, run_experiment
from experiments.store import RunResult
from src.config import CONFIGS, PROJECT_ROOT, load_config
from src.models import judge as judging
from src.models.data_pipeline import flatten

RESULTS = PROJECT_ROOT / "benchmarks" / "results.json"
NAMES = ("vanilla_ae", "denoising_ae", "ae_2d", "vae_32d", "vae")
DATASETS = ("mnist", "fashion_mnist")
BETAS = (0.1, 0.5, 2.0, 4.0, 10.0)


def _spread(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def _numbers(r: RunResult) -> dict[str, float]:
    return {
        "psnr": r.quality.psnr,
        "ssim": r.quality.ssim,
        "reconstruction": r.test.reconstruction,
        "kl": r.test.kl,
        "knn_accuracy": r.latent.knn_accuracy,
        "active_dimensions": float(r.latent.active_dimensions or 0),
        "recognised": r.generation.recognised,
        "distance": r.generation.distance,
        "seconds": r.seconds,
        "epochs": float(len(r.epochs)),
        **{f"psnr_after_noise_{n.level}": n.after for n in r.noise},
        **{f"psnr_before_noise_{n.level}": n.before for n in r.noise},
    }


def run(console: Console, seeds: int = 3, root: Path = store.PRETRAINED) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    real: dict[str, Any] = {}

    def train(name: str, dataset: str, seed: int, keep: bool, **changes: Any) -> RunResult:
        config = load_config(CONFIGS / f"{name}.yaml").model_copy(update={"dataset": dataset, "seed": seed, **changes})
        r = run_experiment(config, root=root, keep=keep)
        console.print(
            f"{dataset} {config.name} beta {config.beta} seed {seed}: {r.quality.psnr:.2f} dB, SSIM {r.quality.ssim:.3f}, "
            f"KL {r.test.kl:.2f}, recognised {r.generation.recognised:.1%}, distance {r.generation.distance:.1f}, "
            f"{len(r.epochs)} epochs, {r.seconds:.0f} s",
            highlight=False,
            soft_wrap=True,
        )
        return r

    for dataset in DATASETS:
        data = get_dataset(dataset)
        judge = judging.train_judge(data)
        judging.save_judge(judge, judging.FOLDER / f"judge-{dataset}.npz")
        examples.save_examples(data.test, examples.FOLDER / f"examples-{dataset}.npz")
        x = tf.constant(flatten(data.test.images))
        real[dataset] = {
            "judge_accuracy": judge.accuracy(x, data.test.labels),
            # What perfect new images would get: training images, which are real, against the test images.
            "recognised": float((judge.probabilities(x).max(axis=1) >= 0.9).mean()),
            "distance": judge.distance(tf.constant(flatten(data.train.images[:5_000])), x),
        }
        console.print(f"{dataset} judge: {real[dataset]}", highlight=False, soft_wrap=True)
        for name in NAMES:
            # One seed on the second dataset: it is there to see whether the picture is the same.
            runs = [train(name, dataset, seed, seed == 0) for seed in range(seeds if dataset == "mnist" else 1)]
            measured = [_numbers(r) for r in runs]
            rows.append(
                {
                    "dataset": dataset,
                    "config": name,
                    "seeds": len(runs),
                    "parameters": runs[0].parameters,
                    **{key: _spread([m[key] for m in measured]) for key in measured[0]},
                }
            )
    sweep = [{"beta": beta, **_numbers(train("vae_32d", "mnist", 0, False, beta=beta))} for beta in BETAS]
    result = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads, no GPU",
        "tensorflow": tf.__version__,
        "real_images": real,
        "configs": rows,
        "beta_sweep": sweep,
    }
    RESULTS.write_text(json.dumps(result, indent=2), encoding="utf-8")
    console.print("benchmark done")
    return result
