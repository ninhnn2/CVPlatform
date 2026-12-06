"""Loss functions for classification."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import LossConfig


class FocalLoss(nn.Module):
    """Multi-class focal loss: mean of (1 - p_t)^gamma * CE."""

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class OneHotBCEWithLogits(nn.Module):
    """BCEWithLogitsLoss against one-hot targets (one-vs-rest training of a single-label problem)."""

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(target, logits.shape[1]).to(logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, onehot)


def build_loss(cfg: LossConfig) -> nn.Module:
    if cfg.name == "cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    if cfg.name == "bce_with_logits":
        return OneHotBCEWithLogits()
    if cfg.name == "focal":
        return FocalLoss(cfg.focal_gamma)
    raise ValueError(f"unknown loss '{cfg.name}'")
