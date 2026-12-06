"""Optimizer and learning-rate scheduler factories."""
from __future__ import annotations

from typing import Iterable, Optional

import torch
from torch.optim import Optimizer
from torch.optim import lr_scheduler as S

from ..config import OptimizerConfig, SchedulerConfig


def build_optimizer(cfg: OptimizerConfig, params: Iterable[torch.nn.Parameter]) -> Optimizer:
    if cfg.name == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay, nesterov=cfg.momentum > 0)
    if cfg.name == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.name == "rmsprop":
        return torch.optim.RMSprop(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer '{cfg.name}'")


def build_scheduler(cfg: SchedulerConfig, optimizer: Optimizer, epochs: int, steps_per_epoch: int,
                    base_lr: float, monitor_mode: str) -> tuple[Optional[object], str]:
    """Returns (scheduler, when) where when is 'epoch', 'batch' or 'metric'."""
    if cfg.name == "none":
        return None, "epoch"
    if cfg.name == "step":
        return S.StepLR(optimizer, cfg.step_size, cfg.gamma), "epoch"
    if cfg.name == "multistep":
        return S.MultiStepLR(optimizer, cfg.milestones, cfg.gamma), "epoch"
    if cfg.name == "cosine":
        return S.CosineAnnealingLR(optimizer, T_max=epochs), "epoch"
    if cfg.name == "plateau":
        return S.ReduceLROnPlateau(optimizer, mode=monitor_mode, factor=cfg.gamma, patience=cfg.patience), "metric"
    if cfg.name == "onecycle":
        return S.OneCycleLR(optimizer, max_lr=cfg.max_lr or base_lr, epochs=epochs, steps_per_epoch=max(1, steps_per_epoch)), "batch"
    raise ValueError(f"unknown scheduler '{cfg.name}'")
