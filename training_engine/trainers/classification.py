"""Image-classification trainer."""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import TrainConfig
from ..datasets import ClassificationDataset, Manifest, build_transforms
from ..losses import build_loss
from ..metrics import classification_report, confusion_matrix, summary_from_confusion
from ..optimizers import build_optimizer, build_scheduler
from ..registry import get_model
from ..utils import resolve_device, seed_everything
from .base import BaseTrainer, TrainingStopped


class ClassificationTrainer(BaseTrainer):
    def setup(self, config: TrainConfig) -> None:
        self.config = cfg = config
        seed_everything(cfg.seed)
        self.device = resolve_device(cfg.device)
        self.manifest = Manifest.load(self.manifest_path)
        if self.manifest.task != "classification":
            raise ValueError(f"dataset task is '{self.manifest.task}', not classification")
        self.classes = self.manifest.classes
        counts = self.manifest.counts()
        if counts["train"] == 0 or counts["val"] == 0:
            raise ValueError(f"dataset version needs non-empty train and val splits (got {counts})")
        if len(self.classes) < 2:
            raise ValueError("classification needs at least 2 classes")

        spec = get_model(cfg.model.architecture)
        if spec.task != "classification":
            raise ValueError(f"architecture '{spec.name}' is a {spec.task} model")
        if cfg.data.image_size < spec.min_image_size:
            raise ValueError(f"{spec.display_name} needs image_size >= {spec.min_image_size}")
        self.spec = spec
        self.model = spec.build(len(self.classes), cfg.model.pretrained).to(self.device)
        if cfg.model.freeze_backbone:
            n = spec.freeze_backbone(self.model)
            self.log(f"Backbone frozen; {n:,} head parameters remain trainable")

        self._loaders: dict[str, DataLoader] = {}
        train_ds = ClassificationDataset(self.manifest, "train", build_transforms(cfg.data, train=True))
        pin = self.device.type == "cuda"
        self.train_loader = DataLoader(
            train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=pin,
            persistent_workers=cfg.num_workers > 0,
            drop_last=len(train_ds) > cfg.batch_size and len(train_ds) % cfg.batch_size == 1,  # BatchNorm cannot take a batch of 1
        )
        self.criterion = build_loss(cfg.loss)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = build_optimizer(cfg.optimizer, params)
        steps = math.ceil(len(self.train_loader) / cfg.grad_accum_steps)
        self.scheduler, self.scheduler_when = build_scheduler(
            cfg.scheduler, self.optimizer, cfg.epochs, steps, cfg.optimizer.lr, cfg.monitor_mode)

        self.amp_dtype: Optional[torch.dtype] = None
        if cfg.amp == "fp16":
            if self.device.type == "cuda":
                self.amp_dtype = torch.float16
                self.scaler = torch.amp.GradScaler("cuda")
            else:
                self.log("FP16 mixed precision needs CUDA; running this CPU job in FP32", "warning")
        elif cfg.amp == "bf16":
            self.amp_dtype = torch.bfloat16

    def _loader(self, split: str) -> DataLoader:
        if split not in self._loaders:
            ds = ClassificationDataset(self.manifest, split, build_transforms(self.config.data, train=False))
            self._loaders[split] = DataLoader(ds, batch_size=self.config.batch_size, shuffle=False,
                                              num_workers=self.config.num_workers,
                                              pin_memory=self.device.type == "cuda")
        return self._loaders[split]

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None)

    def train_epoch(self, epoch: int) -> dict[str, float]:
        cfg = self.config
        self.model.train()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        accum = cfg.grad_accum_steps
        steps = len(self.train_loader)
        loss_sum, correct, seen = 0.0, 0, 0
        grad_sum, grad_max, grad_steps, grad_skipped = 0.0, 0.0, 0, 0
        self._trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer.zero_grad(set_to_none=True)
        for i, (images, targets) in enumerate(self.train_loader):
            if self.should_stop():
                raise TrainingStopped()
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with self._autocast():
                logits = self.model(images)
                loss = self.criterion(logits.float(), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss became {loss.item()} at epoch {epoch + 1}, step {i + 1}; "
                                         "try a lower learning rate")
            scaled = loss / accum
            if self.scaler:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()
            if (i + 1) % accum == 0 or i + 1 == steps:
                if self.scaler:
                    self.scaler.unscale_(self.optimizer)   # so the norm below is in real units
                gnorm = torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in self._trainable if p.grad is not None)).item()
                if math.isfinite(gnorm):
                    grad_sum, grad_max, grad_steps = grad_sum + gnorm, max(grad_max, gnorm), grad_steps + 1
                else:   # FP16 overflow: GradScaler skips this step and lowers its scale; not a real norm
                    grad_skipped += 1
                if self.scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None and self.scheduler_when == "batch":
                    self.scheduler.step()
            n = targets.size(0)
            loss_sum += loss.item() * n
            correct += (logits.argmax(1) == targets).sum().item()
            seen += n
            self.callbacks.on_batch_end({"epoch": epoch + 1, "epochs": cfg.epochs, "step": i + 1, "steps": steps,
                                         "loss": loss_sum / seen, "lr": self.optimizer.param_groups[0]["lr"]})
        return {"train_loss": loss_sum / seen, "train_accuracy": correct / seen,
                "grad_norm": grad_sum / max(grad_steps, 1), "grad_norm_max": grad_max,
                "grad_skipped_steps": grad_skipped}

    @torch.no_grad()
    def _predict(self, split: str) -> tuple[np.ndarray, np.ndarray, float]:
        """Returns (probabilities, targets, mean loss) over a split."""
        self.model.eval()
        probs, targets_all, loss_sum, seen = [], [], 0.0, 0
        for images, targets in self._loader(split):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            with self._autocast():
                logits = self.model(images).float()
            loss_sum += self.criterion(logits, targets).item() * targets.size(0)
            seen += targets.size(0)
            probs.append(torch.softmax(logits, 1).cpu().numpy())
            targets_all.append(targets.cpu().numpy())
        return np.concatenate(probs), np.concatenate(targets_all), loss_sum / max(seen, 1)

    def validate(self, epoch: int) -> dict[str, float]:
        probs, targets, loss = self._predict("val")
        s = summary_from_confusion(confusion_matrix(targets, probs.argmax(1), len(self.classes)))
        return {"val_loss": loss, "val_accuracy": s["accuracy"], "val_precision": s["precision"],
                "val_recall": s["recall"], "val_f1": s["f1"]}

    def evaluate(self, split: Optional[str] = None) -> dict[str, Any]:
        """Full report on ``split`` (default: test if it has samples, else val) with the current weights."""
        if split is None:
            split = "test" if self.manifest.counts()["test"] > 0 else "val"
        if self.manifest.counts()[split] == 0:
            raise ValueError(f"split '{split}' is empty")
        probs, targets, loss = self._predict(split)
        return {"split": split, "loss": loss, **classification_report(probs, targets, self.classes)}

    def model_metadata(self) -> dict[str, Any]:
        d = self.config.data
        return {
            "architecture": self.config.model.architecture, "task": "classification",
            "num_classes": len(self.classes), "class_names": list(self.classes),
            "input_size": [3, d.image_size, d.image_size],
            "normalization": {"enabled": d.normalize, "mean": list(d.mean), "std": list(d.std),
                              "scale": "pixels / 255, RGB"},
            **self.extra_metadata,
        }
