"""A deterministic stand-in for a detection model, loaded through the provider plugin hook
(CNN_PLATFORM_PROVIDER_PLUGINS=tests.fake_provider), so the labelling workflow is tested end to end -
API, worker process, merge rules - without downloading weights.

It "detects" the bright rectangle the test images contain. Checkpoints:
    exact    the true box, score 0.90
    shifted  the box moved by 2 % of the image (still IoU > 0.6 with the true one), score 0.80
    noisy    the true box at 0.90 plus a low-score box in the top-left corner (0.20)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image

from ai_providers import BaseDetectionProvider, Detection, ProviderInfo, register_provider


class FakeProvider(BaseDetectionProvider):
    info = ProviderInfo(key="fake", display_name="Bright-rectangle finder (tests)", family="test", vocabulary="fixed",
                        license="n/a", weights_source="none",
                        checkpoints=[{"id": c, "label": c} for c in ("exact", "shifted", "noisy")], classes=["blob", "speck"])

    def load_model(self, checkpoint: str, device: str = "auto", weights_dir: Optional[Path] = None) -> None:
        if checkpoint not in ("exact", "shifted", "noisy"):
            raise FileNotFoundError(f"no such checkpoint: {checkpoint}")
        self.checkpoint, self.model = checkpoint, True

    def get_supported_classes(self) -> list[str]:
        return ["blob", "speck"]

    def predict(self, images: Sequence[Image.Image], conf: float = 0.25, iou: float = 0.5,
                prompts: Optional[Sequence[str]] = None) -> list[list[Detection]]:
        out = []
        for im in images:
            a = np.asarray(im.convert("L"))
            ys, xs = np.nonzero(a > 200)
            dets: list[Detection] = []
            if len(xs):
                h, w = a.shape
                box = [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]
                if self.checkpoint == "shifted":
                    box = [box[0] + 0.02, box[1], box[2] + 0.02, box[3]]
                dets.append(Detection("blob", 0.80 if self.checkpoint == "shifted" else 0.90, tuple(box)))
            if self.checkpoint == "noisy":
                dets.append(Detection("speck", 0.20, (0.0, 0.0, 0.08, 0.08)))
            out.append([d for d in dets if d.score >= conf])
        return out


register_provider(FakeProvider)
