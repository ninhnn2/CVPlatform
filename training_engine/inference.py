"""Load a trained checkpoint and run it: evaluation on a split, or single-image prediction."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from .config import DataConfig, TrainConfig
from .datasets import ClassificationDataset, Manifest, build_transforms
from .datasets.classification import decode_rgb
from .metrics import classification_report
from .registry import get_model
from .utils import resolve_device


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=True)


def build_from_checkpoint(ckpt: dict[str, Any], device: torch.device) -> torch.nn.Module:
    meta = ckpt["metadata"]
    model = get_model(meta["architecture"]).build(meta["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()


def data_config_from_metadata(meta: dict[str, Any]) -> DataConfig:
    norm = meta["normalization"]
    return DataConfig(image_size=meta["input_size"][-1], normalize=norm["enabled"],
                      mean=tuple(norm["mean"]), std=tuple(norm["std"]))


class Predictor:
    """Single-image inference with the exact preprocessing the model was trained with."""

    def __init__(self, checkpoint_path: str | Path, device: str = "auto"):
        self.device = resolve_device(device)
        ckpt = load_checkpoint(checkpoint_path, self.device)
        self.metadata = ckpt["metadata"]
        self.model = build_from_checkpoint(ckpt, self.device)
        self.transform = build_transforms(data_config_from_metadata(self.metadata), train=False)

    @torch.no_grad()
    def predict(self, image_bytes: bytes, top_k: int = 5) -> list[dict[str, Any]]:
        x = self.transform(image=decode_rgb(image_bytes))["image"].unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x).float(), 1)[0].cpu().numpy()
        order = np.argsort(-probs)[:top_k]
        names = self.metadata["class_names"]
        return [{"class": names[i], "index": int(i), "probability": float(probs[i])} for i in order]


@torch.no_grad()
def evaluate_checkpoint(checkpoint_path: str | Path, manifest_path: str | Path, split: str = "test",
                        batch_size: int = 64, num_workers: int = 2, device: str = "auto") -> dict[str, Any]:
    dev = resolve_device(device)
    ckpt = load_checkpoint(checkpoint_path, dev)
    meta = ckpt["metadata"]
    manifest = Manifest.load(manifest_path)
    if manifest.classes != meta["class_names"]:
        raise ValueError("dataset classes do not match the classes the model was trained on")
    if manifest.counts().get(split, 0) == 0:
        raise ValueError(f"split '{split}' is empty in this dataset version")
    model = build_from_checkpoint(ckpt, dev)
    ds = ClassificationDataset(manifest, split, build_transforms(data_config_from_metadata(meta), train=False))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    probs, targets = [], []
    for images, t in loader:
        probs.append(torch.softmax(model(images.to(dev)).float(), 1).cpu().numpy())
        targets.append(t.numpy())
    report = classification_report(np.concatenate(probs), np.concatenate(targets), manifest.classes)
    return {"split": split, "checkpoint_epoch": ckpt.get("epoch"), **report}
