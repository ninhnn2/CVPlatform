"""Detection architectures (Ultralytics). The first tag is the Ultralytics model name."""
from __future__ import annotations

from ..registry import ModelSpec, register_model

_LICENSE = "Ultralytics code and COCO weights are AGPL-3.0."


def _builder(stem: str):
    def build(num_classes: int, pretrained: bool = False):
        from ultralytics import YOLO
        from ultralytics.nn.tasks import DetectionModel, RTDETRDetectionModel
        cls = RTDETRDetectionModel if stem.startswith("rtdetr") else DetectionModel
        return cls(f"{stem}.yaml", nc=num_classes, verbose=False)
    return build


_MODELS = [
    ("yolo26n", "YOLO26-n", "YOLO26", "Smallest YOLO26: NMS-free head, made for edge devices."),
    ("yolo26s", "YOLO26-s", "YOLO26", "Small YOLO26: a good default when the nano model misses small objects."),
    ("yolo26m", "YOLO26-m", "YOLO26", "Medium YOLO26. Needs a small batch on a 6 GB GPU."),
    ("yolo11n", "YOLO11-n", "YOLO11", "Smallest YOLO11."),
    ("yolo11s", "YOLO11-s", "YOLO11", "Small YOLO11."),
    ("yolo11m", "YOLO11-m", "YOLO11", "Medium YOLO11. Needs a small batch on a 6 GB GPU."),
    ("yolov8n", "YOLOv8-n", "YOLOv8", "Smallest YOLOv8: plain convolutions, the one to train for a Rockchip NPU (RKNN export)."),
    ("yolov8s", "YOLOv8-s", "YOLOv8", "Small YOLOv8, for the larger Rockchip NPUs (RK3566/RK3588)."),
    ("yolov8m", "YOLOv8-m", "YOLOv8", "Medium YOLOv8. Needs a small batch on a 6 GB GPU."),
    ("rtdetr-l", "RT-DETR-L", "RT-DETR", "Transformer detector. Heavy: batch 2-4 at 640 px on a 6 GB GPU."),
]
for _stem, _display, _family, _desc in _MODELS:
    register_model(ModelSpec(
        name=_stem.replace("-", "_"), task="detection", display_name=_display, family=_family,
        description=f"{_desc} {_LICENSE}", builder=_builder(_stem), head_prefixes=(),
        pretrained_available=True, pretrained_source="COCO (Ultralytics)", default_image_size=640, min_image_size=64,
        tags=(_stem,)))
