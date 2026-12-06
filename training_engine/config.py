"""Training configuration: the single contract between a caller and the engine.

Everything a run needs is in :class:`TrainConfig`, so saving it reproduces the run.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AugmentConfig(_Strict):
    horizontal_flip: bool = True
    rotation_deg: float = Field(0.0, ge=0, le=180)
    random_crop: bool = False
    color_jitter: float = Field(0.0, ge=0, le=1)


class DataConfig(_Strict):
    image_size: int = Field(224, ge=16, le=1536)
    normalize: bool = True
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    augment: AugmentConfig = AugmentConfig()


class ModelConfig(_Strict):
    architecture: str
    pretrained: bool = False
    freeze_backbone: bool = False


class OptimizerConfig(_Strict):
    name: Literal["sgd", "adam", "adamw", "rmsprop"] = "adamw"
    lr: float = Field(1e-3, gt=0)
    weight_decay: float = Field(1e-4, ge=0)
    momentum: float = Field(0.9, ge=0, lt=1)


class SchedulerConfig(_Strict):
    name: Literal["none", "step", "multistep", "cosine", "plateau", "onecycle"] = "cosine"
    step_size: int = Field(10, ge=1)
    gamma: float = Field(0.1, gt=0, le=1)
    milestones: list[int] = []
    patience: int = Field(3, ge=0)
    max_lr: Optional[float] = Field(None, gt=0)


class LossConfig(_Strict):
    name: Literal["cross_entropy", "bce_with_logits", "focal"] = "cross_entropy"
    label_smoothing: float = Field(0.0, ge=0, lt=1)
    focal_gamma: float = Field(2.0, ge=0)


class TrainConfig(_Strict):
    experiment_name: str = Field(min_length=1, max_length=120)
    task: Literal["classification", "detection", "segmentation"] = "classification"
    model: ModelConfig
    data: DataConfig = DataConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    scheduler: SchedulerConfig = SchedulerConfig()
    loss: LossConfig = LossConfig()
    epochs: int = Field(10, ge=1, le=10000)
    batch_size: int = Field(32, ge=1, le=4096)
    num_workers: int = Field(4, ge=0, le=64)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    seed: int = 42
    amp: Literal["off", "fp16", "bf16"] = "off"
    grad_accum_steps: int = Field(1, ge=1, le=256)
    early_stopping_patience: int = Field(0, ge=0, description="0 disables early stopping")
    checkpoint_every: int = Field(0, ge=0, description="extra numbered checkpoint every N epochs; 0 = only last/best")
    monitor: Literal["val_accuracy", "val_loss", "val_f1", "val_map50_95", "val_map50"] = "val_accuracy"

    @model_validator(mode="after")
    def _check(self) -> "TrainConfig":
        if self.scheduler.name == "multistep":
            ms = self.scheduler.milestones
            if not ms:
                raise ValueError("scheduler 'multistep' needs at least one milestone")
            if sorted(set(ms)) != ms or ms[0] < 1 or ms[-1] >= self.epochs:
                raise ValueError("milestones must be increasing, unique, and inside 1..epochs-1")
        detection_metric = self.monitor in ("val_map50_95", "val_map50")
        if self.task == "detection" and not detection_metric:
            raise ValueError("a detection run is monitored by val_map50_95 or val_map50")
        if self.task != "detection" and detection_metric:
            raise ValueError(f"{self.monitor} is only available for detection")
        if self.task == "detection" and self.data.image_size % 32:
            raise ValueError("detection image_size must be a multiple of 32")
        if self.loss.name != "cross_entropy" and self.loss.label_smoothing > 0:
            raise ValueError("label_smoothing is only available with cross_entropy")
        return self

    @property
    def monitor_mode(self) -> str:
        return "min" if self.monitor == "val_loss" else "max"
