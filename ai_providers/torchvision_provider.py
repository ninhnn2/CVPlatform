"""torchvision Faster R-CNN (COCO)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from PIL import Image

from .base import COCO80, BaseDetectionProvider, Detection, ProviderError, ProviderInfo, clip_box, nms, resolve_device

_MODELS = {
    "fasterrcnn_resnet50_fpn_v2": ("Faster R-CNN ResNet-50 FPN v2 (COCO 91 ids)", "FasterRCNN_ResNet50_FPN_V2_Weights"),
    "fasterrcnn_mobilenet_v3_large_fpn": ("Faster R-CNN MobileNetV3-Large FPN (COCO)", "FasterRCNN_MobileNet_V3_Large_FPN_Weights"),
}


class FasterRCNNProvider(BaseDetectionProvider):
    info = ProviderInfo("fasterrcnn", "Faster R-CNN", "R-CNN", "fixed", "BSD-3-Clause (torchvision); weights trained on COCO",
                        "download.pytorch.org (downloaded on first use)",
                        [{"id": k, "label": v[0]} for k, v in _MODELS.items()], ("torchvision",),
                        "Two-stage detector; slower, a useful second opinion next to YOLO.", COCO80)

    def load_model(self, checkpoint: str, device: str = "auto", weights_dir: Optional[Path] = None) -> None:
        import torch
        from torchvision.models import detection
        if checkpoint not in _MODELS:
            raise ProviderError(f"unknown checkpoint '{checkpoint}' for Faster R-CNN")
        if weights_dir:
            torch.hub.set_dir(str(weights_dir / "torch_hub"))
        weights = getattr(detection, _MODELS[checkpoint][1]).DEFAULT
        self.device = resolve_device(device)
        self.model = getattr(detection, checkpoint)(weights=weights, box_score_thresh=0.01).to(self.device).eval()
        self._categories = list(weights.meta["categories"])
        self.checkpoint = checkpoint

    def predict(self, images: Sequence[Image.Image], conf: float = 0.25, iou: float = 0.5,
                prompts: Optional[Sequence[str]] = None) -> list[list[Detection]]:
        import torch
        from torchvision.transforms.functional import pil_to_tensor
        batch = [pil_to_tensor(im.convert("RGB")).float().div(255).to(self.device) for im in images]
        with torch.no_grad():
            results = self.model(batch)
        out = []
        for im, r in zip(images, results):
            w, h = im.size
            dets = [Detection(self._categories[int(c)], float(s), clip_box(b[0] / w, b[1] / h, b[2] / w, b[3] / h))
                    for b, s, c in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist()) if s >= conf]
            out.append(nms(dets, iou))
        return out

    def get_supported_classes(self) -> list[str]:
        return [c for c in self._categories if c not in ("__background__", "N/A")]
