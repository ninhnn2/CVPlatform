"""Object-detection trainer: Ultralytics does the optimisation, this class adapts it to the engine's
interface (config in, callbacks / checkpoints / history out)."""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Optional

import torch

from ..config import TrainConfig
from ..datasets import Manifest
from ..detection import evaluate_detection, in_weights_dir, weights_dir, write_data_yaml
from ..registry import get_model
from ..utils import environment_info, resolve_device, seed_everything
from .base import BaseTrainer, TrainingStopped

_OPTIMIZERS = {"sgd": "SGD", "adam": "Adam", "adamw": "AdamW", "rmsprop": "RMSProp"}


def _loss_items(trainer) -> dict[str, float]:
    """Running mean of the training losses by name. Ultralytics keeps them as a tensor (YOLO11,
    RT-DETR) or as a dict (YOLO26), depending on the model."""
    t = trainer.tloss
    if t is None:
        return {}
    if isinstance(t, dict):
        return {str(k).split("/")[-1]: float(v) for k, v in t.items()}
    items = trainer.label_loss_items(t, prefix="train")
    return {str(k).split("/")[-1]: float(v) for k, v in items.items()}


class _Sized:
    def __init__(self, n: int):
        self.dataset = range(n)


class DetectionTrainer(BaseTrainer):
    def setup(self, config: TrainConfig) -> None:
        from ultralytics import YOLO
        self.config = cfg = config
        seed_everything(cfg.seed)
        self.device = resolve_device(cfg.device)
        self.manifest = Manifest.load(self.manifest_path)
        if self.manifest.task != "detection":
            raise ValueError(f"dataset task is '{self.manifest.task}', not detection")
        counts = self.manifest.counts()
        if counts["train"] == 0 or counts["val"] == 0:
            raise ValueError(f"dataset version needs non-empty train and val splits (got {counts})")
        self.classes = self.manifest.classes
        self.spec = get_model(cfg.model.architecture)
        if self.spec.task != "detection":
            raise ValueError(f"architecture '{self.spec.name}' is a {self.spec.task} model")
        self.data_yaml = write_data_yaml(self.manifest, self.output_dir / "data")
        self.run_dir = self.output_dir / "ultralytics"
        stem = self.spec.tags[0]   # Ultralytics model name, e.g. "yolo11n"
        with in_weights_dir():
            self.yolo = YOLO(str(weights_dir() / f"{stem}.pt") if cfg.model.pretrained else f"{stem}.yaml")
        self.model = self.yolo.model
        self.train_loader = _Sized(counts["train"])
        self._resume_from: Optional[Path] = None
        for what, used in (("scheduler", cfg.scheduler.name not in ("cosine", "none")), ("loss", cfg.loss.name != "cross_entropy"),
                           ("grad_accum_steps", cfg.grad_accum_steps > 1), ("amp=bf16", cfg.amp == "bf16")):
            if used:
                self.log(f"'{what}' is a classification setting and is ignored for detection "
                         "(Ultralytics uses its own loss, a linear or cosine schedule, and FP16 AMP)", "warning")

    @property
    def last_weights(self) -> Path: return self.output_dir / "last.pt"

    @property
    def best_weights(self) -> Path: return self.output_dir / "best.pt"

    def train_epoch(self, epoch: int) -> dict[str, float]:
        raise NotImplementedError("DetectionTrainer runs the whole loop in fit()")

    def validate(self, epoch: int) -> dict[str, float]:
        raise NotImplementedError("DetectionTrainer runs the whole loop in fit()")

    def resume_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if not self.last_weights.is_file():
            raise FileNotFoundError("last.pt is missing; this job cannot be resumed")
        self.history = list(ckpt["history"])
        self.start_epoch = int(ckpt["epoch"])
        self.best_value, self.best_epoch = ckpt["best_value"], ckpt["best_epoch"]
        self._resume_from = self.last_weights
        self.resumed = True

    def save_checkpoint(self, path: str | Path) -> None:
        """Writes the description that sits next to an Ultralytics weights file."""
        path = Path(path)
        state = {"format": "ultralytics", "weights_file": path.with_suffix(".pt").name, "epoch": len(self.history),
                 "history": self.history, "best_value": self.best_value, "best_epoch": self.best_epoch,
                 "config": self.config.model_dump(mode="json"), "metadata": self.model_metadata()}
        tmp = Path(str(path) + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    @staticmethod
    def _copy(src: Path, dst: Path) -> None:
        tmp = Path(str(dst) + ".tmp")
        shutil.copy2(src, tmp)
        tmp.replace(dst)

    def fit(self) -> dict[str, Any]:
        from ultralytics import YOLO
        cfg = self.config
        t0 = time.time()
        state = {"step": 0, "t_epoch": time.time()}
        self.callbacks.on_train_start({"resumed": self.resumed, "start_epoch": self.start_epoch, "epochs": cfg.epochs,
                                       "environment": environment_info(self.device)})
        if self.resumed:
            self.log(f"Resumed from checkpoint at epoch {self.start_epoch}/{cfg.epochs}")

        def on_epoch_start(trainer):
            state["step"], state["t_epoch"], state["epoch"] = 0, time.time(), trainer.epoch + 1
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

        def on_batch_end(trainer):
            state["step"] += 1
            loss = sum(_loss_items(trainer).values())
            self.callbacks.on_batch_end({"epoch": trainer.epoch + 1, "epochs": cfg.epochs, "step": state["step"],
                                         "steps": len(trainer.train_loader), "loss": loss,
                                         "lr": trainer.optimizer.param_groups[0]["lr"]})
            if self.should_stop():
                raise TrainingStopped()

        def on_fit_epoch_end(trainer):
            epoch = state.get("epoch", 0)
            if epoch <= len(self.history):
                return   # the extra call after Ultralytics' final validation of best.pt
            m = trainer.metrics
            train_items = _loss_items(trainer)
            p, r = float(m.get("metrics/precision(B)", 0)), float(m.get("metrics/recall(B)", 0))
            record: dict[str, Any] = {
                "epoch": epoch, "train_loss": float(sum(train_items.values())),
                **{f"train_{k}": v for k, v in train_items.items()},
                "val_loss": float(sum(v for k, v in m.items() if k.startswith("val/"))),
                **{k.replace("/", "_"): float(v) for k, v in m.items() if k.startswith("val/")},
                "val_precision": p, "val_recall": r, "val_f1": 2 * p * r / (p + r) if p + r else 0.0,
                "val_map50": float(m.get("metrics/mAP50(B)", 0)), "val_map50_95": float(m.get("metrics/mAP50-95(B)", 0)),
                "lr": float(trainer.optimizer.param_groups[0]["lr"]), "epoch_time_s": round(time.time() - state["t_epoch"], 3)}
            if self.device.type == "cuda":
                record["gpu_mem_mb"] = round(torch.cuda.max_memory_allocated(self.device) / 2 ** 20, 1)
            monitored = float(record[cfg.monitor])
            improved = self._is_better(monitored)
            if improved:
                self.best_value, self.best_epoch = monitored, epoch
            record["is_best"] = improved
            self.history.append(record)
            if trainer.last.is_file():   # copies that still hold the optimizer state, so a stopped run can resume
                self._copy(trainer.last, self.last_weights)
                self.save_checkpoint(self.last_path)
                if improved:
                    self._copy(trainer.last, self.best_weights)
                    self.save_checkpoint(self.best_path)
            self.callbacks.on_epoch_end(record)
            if self.should_stop() and epoch < cfg.epochs:
                raise TrainingStopped()

        status = "completed"
        try:
            with in_weights_dir():
                if self._resume_from is not None:
                    self.yolo = YOLO(str(self._resume_from))
                for event, fn in (("on_train_epoch_start", on_epoch_start), ("on_train_batch_end", on_batch_end),
                                  ("on_fit_epoch_end", on_fit_epoch_end)):
                    self.yolo.add_callback(event, fn)
                if self._resume_from is not None:
                    self.yolo.train(resume=True)
                else:
                    a = cfg.data.augment
                    self.yolo.train(
                        data=str(self.data_yaml), epochs=cfg.epochs, imgsz=cfg.data.image_size, batch=cfg.batch_size,
                        workers=cfg.num_workers, device=0 if self.device.type == "cuda" else "cpu", seed=cfg.seed,
                        optimizer=_OPTIMIZERS[cfg.optimizer.name], lr0=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay,
                        momentum=cfg.optimizer.momentum, cos_lr=cfg.scheduler.name == "cosine", amp=cfg.amp == "fp16",
                        patience=cfg.early_stopping_patience or cfg.epochs + 1, pretrained=cfg.model.pretrained,
                        freeze=10 if cfg.model.freeze_backbone else None, fliplr=0.5 if a.horizontal_flip else 0.0,
                        degrees=a.rotation_deg, hsv_s=0.7 * (a.color_jitter or 1.0) if a.color_jitter else 0.7,
                        save_period=cfg.checkpoint_every or -1, project=str(self.output_dir), name="ultralytics",
                        exist_ok=True, plots=False, verbose=False)
        except TrainingStopped:
            status = "stopped"
            self.log(f"Stop requested; training halted after {len(self.history)} finished epoch(s)", "warning")
        summary = {"status": status, "epochs_run": len(self.history), "best_epoch": self.best_epoch, "monitor": cfg.monitor,
                   "best_value": self.best_value, "duration_s": round(time.time() - t0, 2),
                   "best_checkpoint": str(self.best_path) if self.best_path.exists() else None,
                   "last_checkpoint": str(self.last_path) if self.last_path.exists() else None}
        self.callbacks.on_train_end(summary)
        return summary

    def evaluate(self, split: Optional[str] = None) -> dict[str, Any]:
        if split is None:
            split = "test" if self.manifest.counts()["test"] > 0 else "val"
        return evaluate_detection(self.best_path, self.manifest_path, split, self.config.batch_size,
                                  self.config.num_workers, str(self.device))

    def model_metadata(self) -> dict[str, Any]:
        size = self.config.data.image_size
        return {"architecture": self.config.model.architecture, "task": "detection", "framework": "ultralytics",
                "num_classes": len(self.classes), "class_names": list(self.classes), "input_size": [3, size, size],
                "normalization": {"enabled": False, "mean": [0, 0, 0], "std": [1, 1, 1],
                                  "scale": "pixels / 255, RGB, letterboxed to the input size"},
                **self.extra_metadata}
