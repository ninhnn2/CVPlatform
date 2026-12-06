"""BaseTrainer: the epoch loop, checkpointing, early stopping and best-model selection.

Task trainers implement ``setup``, ``train_epoch``, ``validate`` and ``evaluate``.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Optional

import torch

from ..callbacks import Callback, CallbackList
from ..config import TrainConfig
from ..utils import environment_info, seed_everything


class TrainingStopped(Exception):
    """Raised inside an epoch when a stop was requested."""


class BaseTrainer(ABC):
    def __init__(self, manifest_path: str | Path, output_dir: str | Path,
                 callbacks: Optional[list[Callback]] = None,
                 should_stop: Optional[Callable[[], bool]] = None,
                 metadata: Optional[dict[str, Any]] = None):
        self.manifest_path = Path(manifest_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.callbacks = CallbackList(callbacks)
        self.should_stop = should_stop or (lambda: False)
        self.extra_metadata = dict(metadata or {})
        self.config: TrainConfig
        self.device: torch.device
        self.model: torch.nn.Module
        self.optimizer: torch.optim.Optimizer
        self.scheduler: Any = None
        self.scheduler_when = "epoch"
        self.scaler: Optional[torch.amp.GradScaler] = None
        self.start_epoch = 0          # number of epochs already finished
        self.history: list[dict[str, Any]] = []
        self.best_value: Optional[float] = None
        self.best_epoch: Optional[int] = None
        self.bad_epochs = 0
        self.resumed = False

    # ---- interface -------------------------------------------------------
    @abstractmethod
    def setup(self, config: TrainConfig) -> None: ...

    @abstractmethod
    def train_epoch(self, epoch: int) -> dict[str, float]: ...

    @abstractmethod
    def validate(self, epoch: int) -> dict[str, float]: ...

    @abstractmethod
    def evaluate(self, split: Optional[str] = None) -> dict[str, Any]: ...

    @abstractmethod
    def model_metadata(self) -> dict[str, Any]:
        """What a deployed copy of the model needs: architecture, input size, classes, normalization."""

    # ---- paths -----------------------------------------------------------
    @property
    def last_path(self) -> Path: return self.output_dir / "last.pth"

    @property
    def best_path(self) -> Path: return self.output_dir / "best.pth"

    def log(self, message: str, level: str = "info") -> None:
        self.callbacks.on_log(level, message)

    # ---- checkpoints -----------------------------------------------------
    def save_checkpoint(self, path: str | Path) -> None:
        state = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state": self.scaler.state_dict() if self.scaler else None,
            "epoch": len(self.history),
            "history": self.history,
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "config": self.config.model_dump(mode="json"),
            "metadata": self.model_metadata(),
        }
        tmp = Path(str(path) + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)  # atomic: a crash never leaves a half-written checkpoint

    def resume_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        if self.scheduler and ckpt.get("scheduler_state"):
            self.scheduler.load_state_dict(ckpt["scheduler_state"])
        if self.scaler and ckpt.get("scaler_state"):
            self.scaler.load_state_dict(ckpt["scaler_state"])
        self.history = list(ckpt["history"])
        self.start_epoch = int(ckpt["epoch"])
        self.best_value, self.best_epoch = ckpt["best_value"], ckpt["best_epoch"]
        self.bad_epochs = int(ckpt.get("bad_epochs", 0))
        self.resumed = True

    # ---- loop ------------------------------------------------------------
    def _is_better(self, value: float) -> bool:
        if self.best_value is None:
            return True
        return value < self.best_value if self.config.monitor_mode == "min" else value > self.best_value

    def fit(self) -> dict[str, Any]:
        cfg = self.config
        t0 = time.time()
        status = "completed"
        self.callbacks.on_train_start({
            "resumed": self.resumed, "start_epoch": self.start_epoch, "epochs": cfg.epochs,
            "environment": environment_info(self.device),
        })
        if self.resumed:
            self.log(f"Resumed from checkpoint at epoch {self.start_epoch}/{cfg.epochs}")
        try:
            for epoch in range(self.start_epoch, cfg.epochs):
                seed_everything(cfg.seed + epoch)  # same shuffling whether or not the run was resumed
                te = time.time()
                train_metrics = self.train_epoch(epoch)
                val_metrics = self.validate(epoch)
                lr = self.optimizer.param_groups[0]["lr"]
                record: dict[str, Any] = {"epoch": epoch + 1, **train_metrics, **val_metrics, "lr": lr,
                                          "epoch_time_s": round(time.time() - te, 3)}
                if self.device.type == "cuda":
                    record["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated(self.device) / 2 ** 20, 1)
                monitored = float(record[cfg.monitor])
                if self.scheduler is not None:
                    if self.scheduler_when == "metric":
                        self.scheduler.step(monitored)
                    elif self.scheduler_when == "epoch":
                        self.scheduler.step()
                improved = self._is_better(monitored)
                if improved:
                    self.best_value, self.best_epoch, self.bad_epochs = monitored, epoch + 1, 0
                else:
                    self.bad_epochs += 1
                record["is_best"] = improved
                self.history.append(record)
                self.save_checkpoint(self.last_path)
                if improved:
                    self.save_checkpoint(self.best_path)
                if cfg.checkpoint_every and (epoch + 1) % cfg.checkpoint_every == 0:
                    self.save_checkpoint(self.output_dir / f"epoch_{epoch + 1:04d}.pth")
                self.callbacks.on_epoch_end(record)
                if cfg.early_stopping_patience and self.bad_epochs >= cfg.early_stopping_patience:
                    self.log(f"Early stopping: {cfg.monitor} has not improved for {self.bad_epochs} epochs "
                             f"(best {self.best_value:.4f} at epoch {self.best_epoch})")
                    status = "completed"
                    break
                if self.should_stop():
                    raise TrainingStopped()
        except TrainingStopped:
            status = "stopped"
            self.log(f"Stop requested; training halted after {len(self.history)} finished epoch(s)", "warning")
        summary = {
            "status": status, "epochs_run": len(self.history), "best_epoch": self.best_epoch,
            "monitor": cfg.monitor, "best_value": self.best_value,
            "duration_s": round(time.time() - t0, 2),
            "best_checkpoint": str(self.best_path) if self.best_path.exists() else None,
            "last_checkpoint": str(self.last_path) if self.last_path.exists() else None,
        }
        self.callbacks.on_train_end(summary)
        return summary
