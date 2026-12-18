"""One training run at a time in the background, for the web app."""

from __future__ import annotations

import threading
from typing import Literal

from pydantic import BaseModel

from experiments.experiment_runner import Cancelled, run_experiment
from src.config import ExperimentConfig
from src.logger import get_logger
from src.models.data_pipeline import DatasetUnavailable
from src.models.trainer import EpochRecord, TrainingDiverged

logger = get_logger(__name__)


class Busy(Exception):
    """A run is already going on."""


class JobState(BaseModel):
    status: Literal["idle", "running", "done", "failed"] = "idle"
    stage: str = ""
    config: ExperimentConfig | None = None
    epochs: list[EpochRecord] = []
    run_id: str | None = None
    problem: str | None = None
    stopping: bool = False


class TrainingJob:
    """Training uses every core, so a second run would only slow both down."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._state = JobState()
        self._thread: threading.Thread | None = None

    def state(self) -> JobState:
        with self._lock:
            return self._state.model_copy(deep=True)

    def _update(self, **changes: object) -> None:
        with self._lock:
            self._state = self._state.model_copy(update=changes)

    def start(self, config: ExperimentConfig) -> JobState:
        with self._lock:
            if self._state.status == "running":
                raise Busy("A model is already being trained. Wait for it or stop it first.")
            self._stop.clear()
            self._state = JobState(status="running", stage="loading", config=config)
        self._thread = threading.Thread(target=self._run, args=(config,), daemon=True)
        self._thread.start()
        return self.state()

    def stop(self) -> JobState:
        """Ends after the current step. Epochs that were finished are kept as a result."""
        if self.state().status == "running":
            self._stop.set()
            self._update(stopping=True)
        return self.state()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def _add(self, record: EpochRecord) -> None:
        with self._lock:
            self._state = self._state.model_copy(update={"epochs": [*self._state.epochs, record]})

    def _run(self, config: ExperimentConfig) -> None:
        try:
            result = run_experiment(config, self._add, self._stop.is_set, lambda stage: self._update(stage=stage))
            self._update(status="done", run_id=result.id, stopping=False)
        except Cancelled:
            self._update(status="idle", config=None, stopping=False)
        except (TrainingDiverged, DatasetUnavailable) as exc:
            self._update(status="failed", problem=str(exc), stopping=False)
        except Exception:  # noqa: BLE001 - a thread has nobody else to report to
            logger.exception("run_failed")
            self._update(status="failed", problem="The run failed. The reason is in var/logs/training.log.", stopping=False)
