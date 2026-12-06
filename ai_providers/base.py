"""Common interface for detection models used to label images.

Every provider returns :class:`Detection` objects with boxes normalised to the image
(x1, y1, x2, y2 in 0..1), whatever framework runs underneath, so nothing outside this
package depends on Ultralytics, torchvision or Transformers.
"""
from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from PIL import Image


@dataclass
class Detection:
    label: str                      # the model's own class name, or the prompt that matched
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2, normalised to 0..1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProviderInfo:
    key: str
    display_name: str
    family: str
    vocabulary: str                 # "fixed" (trained classes) | "open" (text prompts)
    license: str
    weights_source: str
    checkpoints: list[dict[str, str]] = field(default_factory=list)  # [{"id", "label"}]
    requires: tuple[str, ...] = ()
    notes: str = ""
    classes: list[str] = field(default_factory=list)   # fixed-vocabulary models: what they can find
    available: bool = True
    unavailable_reason: Optional[str] = None


class ProviderError(RuntimeError):
    pass


class BaseDetectionProvider(ABC):
    info: ProviderInfo

    def __init__(self) -> None:
        self.model: Any = None
        self.device = "cpu"
        self.checkpoint: Optional[str] = None

    @classmethod
    def describe(cls) -> ProviderInfo:
        """Static description, with availability decided by what is actually installed."""
        info = ProviderInfo(**{**asdict(cls.info), "requires": cls.info.requires})
        missing = [m for m in info.requires if importlib.util.find_spec(m) is None]
        if missing:
            info.available = False
            info.unavailable_reason = "Python package(s) not installed: " + ", ".join(missing)
        return info

    @abstractmethod
    def load_model(self, checkpoint: str, device: str = "auto", weights_dir: Optional[Path] = None) -> None: ...

    def unload_model(self) -> None:
        self.model = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @abstractmethod
    def predict(self, images: Sequence[Image.Image], conf: float = 0.25, iou: float = 0.5,
                prompts: Optional[Sequence[str]] = None) -> list[list[Detection]]:
        """One list of detections per image. ``prompts`` is only used by open-vocabulary models."""

    @abstractmethod
    def get_supported_classes(self) -> list[str]:
        """Class names of the loaded model; empty for open-vocabulary models."""

    def get_model_info(self) -> dict[str, Any]:
        d = self.describe()
        return {"provider": d.key, "display_name": d.display_name, "family": d.family, "vocabulary": d.vocabulary,
                "license": d.license, "checkpoint": self.checkpoint, "num_classes": len(self.get_supported_classes())}

    def get_runtime_info(self) -> dict[str, Any]:
        import torch
        out: dict[str, Any] = {"device": self.device, "torch": torch.__version__}
        if self.device.startswith("cuda"):
            out["gpu"] = torch.cuda.get_device_name(0)
            out["gpu_memory_allocated_mb"] = round(torch.cuda.memory_allocated() / 2 ** 20, 1)
        return out


def resolve_device(device: str) -> str:
    import torch
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ProviderError("device 'cuda' was requested but no CUDA GPU is available")
    return device


def nms(dets: list[Detection], iou: float) -> list[Detection]:
    """Class-aware non-maximum suppression for providers whose model does not apply one."""
    if len(dets) < 2:
        return dets
    import torch
    from torchvision.ops import batched_nms
    labels = sorted({d.label for d in dets})
    keep = batched_nms(torch.tensor([d.box for d in dets]), torch.tensor([d.score for d in dets]),
                       torch.tensor([labels.index(d.label) for d in dets]), iou)
    return [dets[i] for i in keep.tolist()]


def clip_box(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float, float, float]:
    c = lambda v: float(min(1.0, max(0.0, v)))
    return c(x1), c(y1), c(x2), c(y2)


COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
          "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
          "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
          "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
          "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
          "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
          "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
          "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
