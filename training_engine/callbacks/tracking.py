"""Experiment-tracking callbacks: TensorBoard and MLflow.

A tracking backend that is down must not kill a training run, but it must not fail
silently either: the first failure is reported through ``report`` and the callback
then switches itself off.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from .base import Callback

_NUMERIC = (int, float)


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


class TensorBoardCallback(Callback):
    def __init__(self, log_dir: str):
        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir)

    def on_epoch_end(self, record):
        for k, v in record.items():
            if k != "epoch" and isinstance(v, _NUMERIC) and not isinstance(v, bool):
                group = "train" if k.startswith("train_") else "val" if k.startswith("val_") else "run"
                self.writer.add_scalar(f"{group}/{k}", v, record["epoch"])
        self.writer.flush()

    def on_train_end(self, summary):
        self.writer.close()


class MLflowCallback(Callback):
    def __init__(self, tracking_uri: str, experiment: str, run_name: str, params: dict[str, Any],
                 tags: Optional[dict[str, str]] = None, run_id: Optional[str] = None,
                 report: Optional[Callable[[str], None]] = None):
        self.tracking_uri, self.experiment, self.run_name = tracking_uri, experiment, run_name
        self.params, self.tags, self.run_id = params, tags or {}, run_id
        self.report = report or (lambda _msg: None)
        self.enabled = True
        self._mlflow = None

    def _guard(self, what: str, fn: Callable[[], None]) -> None:
        if not self.enabled:
            return
        try:
            fn()
        except Exception as exc:  # tracking is best-effort, reported once
            self.enabled = False
            self.report(f"MLflow tracking disabled for this run ({what} failed): {type(exc).__name__}: {exc}")

    def on_train_start(self, info):
        def start():
            import mlflow
            self._mlflow = mlflow
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_experiment(self.experiment)
            run = mlflow.start_run(run_id=self.run_id) if self.run_id else mlflow.start_run(run_name=self.run_name)
            self.run_id = run.info.run_id
            if not info.get("resumed"):
                mlflow.log_params({k: str(v)[:500] for k, v in _flatten(self.params).items()})
            mlflow.set_tags({**self.tags, **{f"env.{k}": str(v) for k, v in info.get("environment", {}).items()}})
        self._guard("start_run", start)

    def on_epoch_end(self, record):
        metrics = {k: float(v) for k, v in record.items()
                   if k != "epoch" and isinstance(v, _NUMERIC) and not isinstance(v, bool)}
        self._guard("log_metrics", lambda: self._mlflow.log_metrics(metrics, step=int(record["epoch"])))

    def on_train_end(self, summary):
        def end():
            self._mlflow.set_tag("final_status", summary.get("status", "unknown"))
            if summary.get("duration_s") is not None:
                self._mlflow.log_metric("training_duration_s", float(summary["duration_s"]))
            self._mlflow.end_run("FINISHED" if summary.get("status") == "completed" else "KILLED")
        self._guard("end_run", end)

    def fail(self) -> None:
        self._guard("end_run", lambda: self._mlflow.end_run("FAILED"))
