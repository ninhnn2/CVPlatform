"""Ultralytics models: YOLOv8, YOLO11, YOLO26, RT-DETR, and checkpoints trained on this platform."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from PIL import Image

from .base import COCO80, BaseDetectionProvider, Detection, ProviderError, ProviderInfo, clip_box, resolve_device

_AGPL = "AGPL-3.0 (code and pretrained weights; commercial closed-source use needs an Ultralytics licence)"
_SRC = "github.com/ultralytics/assets (downloaded on first use)"
_SIZES = [("n", "nano"), ("s", "small"), ("m", "medium"), ("l", "large"), ("x", "extra large")]


class _Ultralytics(BaseDetectionProvider):
    def load_model(self, checkpoint: str, device: str = "auto", weights_dir: Optional[Path] = None) -> None:
        from ultralytics import YOLO
        self.device = resolve_device(device)
        path = Path(checkpoint)
        if not path.is_absolute():
            allowed = {c["id"] for c in self.info.checkpoints}
            if checkpoint not in allowed:
                raise ProviderError(f"unknown checkpoint '{checkpoint}' for {self.info.display_name}")
            path = (weights_dir or Path.cwd()) / checkpoint   # Ultralytics downloads a missing official file here
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.is_file():
            raise ProviderError(f"checkpoint file not found: {path}")
        self.model = YOLO(str(path))   # YOLO() also loads RT-DETR checkpoints
        self.checkpoint = checkpoint

    def predict(self, images: Sequence[Image.Image], conf: float = 0.25, iou: float = 0.5,
                prompts: Optional[Sequence[str]] = None, imgsz: int = 640) -> list[list[Detection]]:
        results = self.model.predict(list(images), conf=conf, iou=iou, imgsz=imgsz, device=self.device, verbose=False)
        names = self.model.names
        out = []
        for r in results:
            out.append([Detection(names[int(c)], float(s), clip_box(*b))
                        for b, s, c in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())])
        return out

    def get_supported_classes(self) -> list[str]:
        names = self.model.names
        return [names[i] for i in sorted(names)]


class YOLO11Provider(_Ultralytics):
    info = ProviderInfo("yolo11", "YOLO11", "YOLO", "fixed", _AGPL, _SRC,
                        [{"id": f"yolo11{s}.pt", "label": f"YOLO11{s} ({n}, COCO 80 classes)"} for s, n in _SIZES],
                        ("ultralytics",), "Fast general-purpose detector trained on COCO.", COCO80)


class YOLO26Provider(_Ultralytics):
    info = ProviderInfo("yolo26", "YOLO26", "YOLO", "fixed", _AGPL, _SRC,
                        [{"id": f"yolo26{s}.pt", "label": f"YOLO26{s} ({n}, COCO 80 classes)"} for s, n in _SIZES],
                        ("ultralytics",), "NMS-free successor of YOLO11, trained on COCO.", COCO80)


class YOLOv8Provider(_Ultralytics):
    info = ProviderInfo("yolov8", "YOLOv8", "YOLO", "fixed", _AGPL, _SRC,
                        [{"id": f"yolov8{s}.pt", "label": f"YOLOv8{s} ({n}, COCO 80 classes)"} for s, n in _SIZES],
                        ("ultralytics",), "Predecessor of YOLO11, trained on COCO; what many edge devices run.", COCO80)


class RTDETRProvider(_Ultralytics):
    info = ProviderInfo("rtdetr", "RT-DETR", "Transformer", "fixed", _AGPL, _SRC,
                        [{"id": "rtdetr-l.pt", "label": "RT-DETR-L (COCO 80 classes)"},
                         {"id": "rtdetr-x.pt", "label": "RT-DETR-X (COCO 80 classes)"}],
                        ("ultralytics",), "Transformer detector; more accurate and heavier than YOLO-n/s.", COCO80)


class TrainedProvider(_Ultralytics):
    """A detector trained on this platform. The checkpoint is an absolute path the backend resolves."""
    info = ProviderInfo("trained", "Trained on this platform", "Custom", "fixed",
                        "your own weights (the Ultralytics training code is AGPL-3.0)", "this platform's training jobs",
                        [], ("ultralytics",), "Use your own detector to label more data or to check existing labels.")
