"""Trainers, one per task, behind a common interface."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from ..callbacks import Callback
from ..config import TrainConfig
from .base import BaseTrainer, TrainingStopped
from .classification import ClassificationTrainer
from .detection import DetectionTrainer

# SegmentationTrainer is not implemented yet; a task appears here only once its trainer really works.
_TRAINERS: dict[str, type[BaseTrainer]] = {"classification": ClassificationTrainer, "detection": DetectionTrainer}


def supported_tasks() -> list[str]:
    return sorted(_TRAINERS)


def register_trainer(task: str, cls: type[BaseTrainer]) -> None:
    _TRAINERS[task] = cls


def create_trainer(config: TrainConfig, manifest_path: str | Path, output_dir: str | Path,
                   callbacks: Optional[list[Callback]] = None,
                   should_stop: Optional[Callable[[], bool]] = None,
                   metadata: Optional[dict] = None) -> BaseTrainer:
    if config.task not in _TRAINERS:
        raise NotImplementedError(f"task '{config.task}' has no trainer yet; supported: {supported_tasks()}")
    trainer = _TRAINERS[config.task](manifest_path, output_dir, callbacks, should_stop, metadata)
    trainer.setup(config)
    return trainer


__all__ = ["BaseTrainer", "ClassificationTrainer", "DetectionTrainer", "TrainingStopped", "create_trainer",
           "register_trainer", "supported_tasks"]
