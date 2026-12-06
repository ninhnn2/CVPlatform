"""Classification dataset over a manifest, with Albumentations preprocessing."""
from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from ..config import DataConfig
from .manifest import Manifest


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as HxWx3 uint8 RGB (np.fromfile keeps non-ASCII paths working)."""
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot decode image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_rgb(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("cannot decode image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def build_transforms(cfg: DataConfig, train: bool) -> A.Compose:
    s = cfg.image_size
    aug = cfg.augment
    steps: list = []
    if train and aug.random_crop:
        steps.append(A.RandomResizedCrop(size=(s, s), scale=(0.6, 1.0)))
    else:
        steps.append(A.Resize(s, s))
    if train:
        if aug.horizontal_flip:
            steps.append(A.HorizontalFlip(p=0.5))
        if aug.rotation_deg > 0:
            steps.append(A.Rotate(limit=aug.rotation_deg, border_mode=cv2.BORDER_REFLECT_101, p=0.5))
        if aug.color_jitter > 0:
            j = aug.color_jitter
            steps.append(A.ColorJitter(brightness=j, contrast=j, saturation=j, hue=min(0.5, j * 0.25), p=0.8))
    if cfg.normalize:
        steps.append(A.Normalize(mean=cfg.mean, std=cfg.std))
    else:
        steps.append(A.Normalize(mean=(0, 0, 0), std=(1, 1, 1)))  # just scales to 0..1
    steps.append(ToTensorV2())
    return A.Compose(steps)


class ClassificationDataset(Dataset):
    def __init__(self, manifest: Manifest, split: str, transform: A.Compose):
        self.root = Path(manifest.root)
        self.samples = manifest.items(split)
        self.transform = transform
        if any(label is None for _, label in self.samples):
            raise ValueError("manifest has unlabeled items; not a classification dataset")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        rel, label = self.samples[i]
        img = read_rgb(self.root / rel)
        return self.transform(image=img)["image"], int(label)
