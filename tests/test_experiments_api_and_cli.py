import base64
import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydantic import ValidationError
from typer.testing import CliRunner

import main
from benchmarks import model_benchmark
from experiments import store
from experiments.experiment_runner import Cancelled, run_experiment
from experiments.store import RunNotFound
from src.api import app as api
from src.config import CONFIGS, ExperimentConfig, load_config
from src.models.data_pipeline import DatasetUnavailable, flatten
from src.models.trainer import TrainingDiverged


def test_a_run_is_measured_and_saved(dataset, config):
    stages = []
    result = run_experiment(config, on_stage=stages.append)
    assert stages == ["loading", "training", "measuring"]
    assert store.load(result.id) == result
    assert len(result.ssim_map) == 784 and np.mean(result.ssim_map) == pytest.approx(result.quality.ssim, abs=1e-3)
    assert [n.level for n in result.noise] == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert result.noise[0].before > result.noise[-1].before
    assert len(result.latent.points) == 205 and len(result.latent.kl_per_dimension) == 2
    assert 0 <= result.generation.recognised <= 1 and result.generation.distance >= 0
    # The saved weights are the trained ones: they give the same score again.
    x = flatten(dataset.test.images)
    again = store.load_model(result.id).reconstruct(x).numpy()
    assert float(((again - x) ** 2).mean()) == pytest.approx(result.quality.mse, rel=1e-3)


def test_two_runs_with_the_same_name_do_not_overwrite_each_other(dataset, config):
    a, b = run_experiment(config), run_experiment(config)
    assert a.id != b.id and [r.id for r in store.list_runs()] == [b.id, a.id]


def test_collapse_is_reported(dataset, config):
    result = run_experiment(config.model_copy(update={"beta": 100.0, "epochs": 6}))
    assert result.latent.active_dimensions == 0 and "beta" in result.warning


def test_a_model_that_learns_nothing_is_reported(dataset, config):
    result = run_experiment(config.model_copy(update={"model_type": "ae", "learning_rate": 1e-9, "loss": "mse", "epochs": 1}))
    assert "average image" in result.warning


def test_stopped_too_early(dataset, config):
    with pytest.raises(Cancelled):
        run_experiment(config, should_stop=lambda: True)
    assert store.list_runs() == []


@pytest.mark.parametrize("run_id", ["nothing", "../secrets", "..", "", "a/b", "C:\\x"])
def test_unknown_ids(run_id):
    with pytest.raises(RunNotFound):
        store.load(run_id)


def test_a_broken_run_does_not_hide_the_others(dataset, config, settings):
    good = run_experiment(config)
    (settings.runs / "broken").mkdir()
    (settings.runs / "broken" / "result.json").write_text("{")
    assert [r.id for r in store.list_runs()] == [good.id]


def test_configs():
    assert {load_config(p).model_type for p in CONFIGS.glob("*.yaml")} == {"ae", "dae", "vae"}
    for wrong in ({"latent_dim": 1}, {"beta": -1}, {"name": "<b>"}, {"hidden_units": []}, {"typo": 1}):
        with pytest.raises(ValidationError):
            ExperimentConfig.model_validate({"name": "x", "model_type": "ae", **wrong})


# Web API


@pytest.fixture
def client(monkeypatch):
    for cache in (api._model, api._result):
        cache.cache_clear()
    with TestClient(api.app) as c:
        yield c
        api.job.stop()
        api.job.wait(30)
    api.job._state = type(api.job._state)()


def wait(client, status):
    for _ in range(600):
        state = client.get("/api/training").json()
        if state["status"] == status:
            return state
        time.sleep(0.05)
    raise AssertionError(state)


def drawing():
    picture = Image.new("RGB", (280, 280), "white")
    ImageDraw.Draw(picture).line([(60, 40), (200, 60), (120, 240)], fill="black", width=22)
    out = io.BytesIO()
    picture.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def test_train_use_and_delete(client, dataset, config):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.post("/api/training", json=config.model_dump()).status_code == 202
    state = wait(client, "done")
    assert [e["epoch"] for e in state["epochs"]] == [1, 2, 3]
    run_id = state["run_id"]
    assert client.get("/api/runs").json()[0]["id"] == run_id
    assert client.get(f"/api/runs/{run_id}").json()["latent"]["active_dimensions"] >= 1

    made = client.get(f"/api/runs/{run_id}/generate", params={"n": 5, "seed": 3}).json()
    assert len(made) == 5 and len(base64.b64decode(made[0]["pixels"])) == 784
    assert made == client.get(f"/api/runs/{run_id}/generate", params={"n": 5, "seed": 3}).json()
    assert client.get(f"/api/runs/{run_id}/generate", params={"n": 1000}).status_code == 422

    assert client.delete(f"/api/runs/{run_id}").status_code == 204
    assert client.get(f"/api/runs/{run_id}/generate").status_code == 404


def test_the_decoder_file_holds_the_whole_decoder(client, dataset, config):
    """Decoding by hand from the file, as the web app does, gives the same image."""
    run_id = run_experiment(config).id
    numbers = np.frombuffer(client.get(f"/api/runs/{run_id}/decoder").content, "<f4")
    z = np.array([0.3, -0.7], np.float32)
    h, at = z, 0
    while at < len(numbers):
        n_in, n_out = (int(v) for v in numbers[at : at + 2])
        w = numbers[at + 2 : at + 2 + n_in * n_out].reshape(n_in, n_out)
        at += 2 + n_in * n_out
        h = h @ w + numbers[at : at + n_out]
        at += n_out
        h = np.maximum(h, 0) if at < len(numbers) else 1 / (1 + np.exp(-h))
    np.testing.assert_allclose(h, store.load_model(run_id).decode(z[None])[0], atol=1e-5)


def test_repair(client, dataset, config):
    run_id = run_experiment(config).id
    body = {"dataset": "mnist", "run_ids": [run_id], "picture": {"example": 4}}
    plain = client.post("/api/repair", json=body).json()
    assert plain["clean"] == plain["damaged"] and plain["damaged_quality"]["psnr"] == 100
    worse = client.post("/api/repair", json={**body, "damage": "masking", "level": 0.5, "hole": 10}).json()
    assert worse["damaged_quality"]["psnr"] < 30 and worse["clean"] == plain["clean"]
    assert worse["repaired"][0]["run_id"] == run_id
    drawn = client.post("/api/repair", json={**body, "picture": {"image": drawing()}})
    assert drawn.status_code == 200


def test_blend(client, dataset, config):
    run_id = run_experiment(config).id
    body = {"dataset": "mnist", "run_ids": [run_id], "first": {"example": 0}, "second": {"example": 60}, "steps": 5}
    pixels, strip = client.post("/api/blend", json=body).json()
    assert pixels["run_id"] is None and strip["run_id"] == run_id
    assert len(pixels["frames"]) == len(strip["frames"]) == 5
    assert pixels["frames"][0]["pixels"] == client.get("/api/examples/mnist").json()["pixels"][0]


def test_bad_requests(client, dataset, config):
    run_id = run_experiment(config, root=store.PRETRAINED).id
    assert client.delete(f"/api/runs/{run_id}").status_code == 409  # part of the project
    body = {"dataset": "mnist", "run_ids": [run_id]}
    text = "data:image/png;base64," + base64.b64encode(b"text").decode()
    for picture in ({}, {"example": 9999}, {"image": "data:image/png;base64,###"}, {"image": text}):
        answer = client.post("/api/repair", json={**body, "picture": picture})
        assert answer.status_code == 422 and isinstance(answer.json()["detail"], str)
    other = client.post("/api/repair", json={**body, "dataset": "fashion_mnist", "picture": {"example": 0}})
    assert other.status_code == 422 and "other images" in other.json()["detail"]
    assert client.post("/api/training", json={"name": "x", "model_type": "ae", "epochs": 0}).status_code == 422
    assert client.get("/api/examples/cifar").status_code == 422
    assert len(client.get("/api/presets").json()) == 5


def test_benchmark_numbers(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "BENCHMARK", tmp_path / "results.json")
    assert client.get("/api/benchmark").status_code == 404
    (tmp_path / "results.json").write_text('{"configs": []}')
    assert client.get("/api/benchmark").json() == {"configs": []}


def test_one_training_at_a_time_and_stopping(client, dataset, config):
    long = config.model_copy(update={"epochs": 200, "early_stopping_patience": 200}).model_dump()
    client.post("/api/training", json=long)
    assert client.post("/api/training", json=long).status_code == 409
    while not client.get("/api/training").json()["epochs"]:
        time.sleep(0.02)
    client.delete("/api/training")
    saved = client.get(f"/api/runs/{wait(client, 'done')['run_id']}").json()
    assert saved["cancelled"] and 1 <= len(saved["epochs"]) < 200


@pytest.mark.parametrize(
    ("error", "said"),
    [(TrainingDiverged("rate too high"), "rate too high"), (DatasetUnavailable("offline"), "offline"), (KeyError("x"), "log")],
)
def test_failed_training_says_why(client, config, monkeypatch, error, said):
    def fail(*args):
        raise error

    monkeypatch.setattr("experiments.training_job.run_experiment", fail)
    client.post("/api/training", json=config.model_dump())
    assert said in wait(client, "failed")["problem"]


# Command line


def cli(*args):
    result = CliRunner().invoke(main.app, [str(a) for a in args])
    return result.exit_code, " ".join(result.output.split())


def test_command_line(dataset, tmp_path, config):
    assert cli("compare")[0] == 1
    assert cli("plots")[0] == 1
    for name in ("vanilla_ae", "denoising_ae", "vae"):
        code, out = cli("train", "--config", CONFIGS / f"{name}.yaml", "--epochs", 2)
        assert code == 0 and "PSNR" in out
    assert "variational" in cli("compare")[1]
    folder = tmp_path / "plots"
    assert cli("plots", "--folder", folder)[0] == 0 and len(list(folder.glob("*.png"))) == 8
    (tmp_path / "digit.png").write_bytes(base64.b64decode(drawing().split(",")[1]))
    assert "SSIM" in cli("reconstruct", "--image", tmp_path / "digit.png", "--model-type", "dae", "--folder", folder)[1]
    assert cli("generate", "--n-samples", 9, "--folder", folder)[0] == 0
    assert "not a vae" in cli("generate", "--model-type", "ae", "--folder", folder)[1]
    assert cli("interpolate", "--digit1", 1, "--digit2", 7, "--folder", folder)[0] == 0
    (tmp_path / "text.png").write_text("text")
    assert cli("reconstruct", "--image", tmp_path / "text.png")[0] == 1
    assert cli("generate", "--run", "nothing")[0] == 1
    assert cli("generate", "--model-type", "gan")[0] == 1
    assert cli("train", "--epochs", 0)[0] == 1


def test_benchmark(dataset, tmp_path, monkeypatch, config):
    monkeypatch.setattr(model_benchmark, "RESULTS", tmp_path / "results.json")
    monkeypatch.setattr(model_benchmark, "get_dataset", lambda name: dataset)
    monkeypatch.setattr(model_benchmark, "NAMES", ("vae",))
    monkeypatch.setattr(model_benchmark, "BETAS", (4.0,))
    monkeypatch.setattr(model_benchmark, "load_config", lambda path: config.model_copy(update={"epochs": 1}))
    result = model_benchmark.run(main.console, seeds=2, root=tmp_path / "kept")
    assert [(r["dataset"], r["seeds"]) for r in result["configs"]] == [("mnist", 2), ("fashion_mnist", 1)]
    assert result["beta_sweep"][0]["beta"] == 4.0
    assert len(list((tmp_path / "kept").iterdir())) == 2  # seed 0 only


def test_no_keras():
    for path in [*CONFIGS.parents[1].glob("src/**/*.py"), *CONFIGS.parent.glob("*.py")]:
        text = path.read_text(encoding="utf-8")
        assert "tf.keras" not in text and "import keras" not in text, path
