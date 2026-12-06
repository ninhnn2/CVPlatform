"""Open-vocabulary detectors from Hugging Face Transformers: Grounding DINO and OWL-ViT / OWLv2.

These find objects described by text prompts, so they can label classes no detector was trained on.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from PIL import Image

from .base import BaseDetectionProvider, Detection, ProviderError, ProviderInfo, clip_box, nms, resolve_device


class _HF(BaseDetectionProvider):
    def load_model(self, checkpoint: str, device: str = "auto", weights_dir: Optional[Path] = None) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        if checkpoint not in {c["id"] for c in self.info.checkpoints}:
            raise ProviderError(f"unknown checkpoint '{checkpoint}' for {self.info.display_name}")
        cache = str(weights_dir / "huggingface") if weights_dir else None
        self.device = resolve_device(device)
        self.processor = AutoProcessor.from_pretrained(checkpoint, cache_dir=cache)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint, cache_dir=cache).to(self.device).eval()
        self.checkpoint = checkpoint

    def get_supported_classes(self) -> list[str]:
        return []

    @staticmethod
    def _prompts(prompts: Optional[Sequence[str]]) -> list[str]:
        clean = [p.strip().lower().rstrip(".") for p in (prompts or []) if p and p.strip()]
        if not clean:
            raise ProviderError("this model needs at least one text prompt")
        return list(dict.fromkeys(clean))


class GroundingDINOProvider(_HF):
    info = ProviderInfo("grounding_dino", "Grounding DINO", "Open vocabulary", "open", "Apache-2.0",
                        "huggingface.co/IDEA-Research (downloaded on first use)",
                        [{"id": "IDEA-Research/grounding-dino-tiny", "label": "Grounding DINO Tiny (172 M parameters)"},
                         {"id": "IDEA-Research/grounding-dino-base", "label": "Grounding DINO Base (233 M parameters)"}],
                        ("transformers",), "Finds objects from text prompts. Slow (about a second per image on a small GPU).")

    def predict(self, images: Sequence[Image.Image], conf: float = 0.25, iou: float = 0.5,
                prompts: Optional[Sequence[str]] = None) -> list[list[Detection]]:
        import torch
        phrases = self._prompts(prompts)
        out = []
        for im in images:
            dets: list[Detection] = []
            # One prompt per pass: with several phrases in one caption the returned label is the
            # matched text span, which may mix phrases and cannot be mapped back to a class reliably.
            for phrase in phrases:
                inputs = self.processor(images=im.convert("RGB"), text=phrase + ".", return_tensors="pt").to(self.device)
                with torch.no_grad():
                    outputs = self.model(**inputs)
                res = self.processor.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, threshold=conf, text_threshold=conf, target_sizes=[im.size[::-1]])[0]
                w, h = im.size
                dets += [Detection(phrase, float(s), clip_box(b[0] / w, b[1] / h, b[2] / w, b[3] / h))
                         for b, s in zip(res["boxes"].tolist(), res["scores"].tolist())]
            out.append(nms(dets, iou))
        return out


class OWLProvider(_HF):
    info = ProviderInfo("owl", "OWL-ViT / OWLv2", "Open vocabulary", "open", "Apache-2.0",
                        "huggingface.co/google (downloaded on first use)",
                        [{"id": "google/owlv2-base-patch16-ensemble", "label": "OWLv2 Base patch16 ensemble"},
                         {"id": "google/owlvit-base-patch32", "label": "OWL-ViT Base patch32 (faster, less accurate)"}],
                        ("transformers",), "Finds objects from text prompts. Scores are low by design: start with confidence 0.1-0.2.")

    def predict(self, images: Sequence[Image.Image], conf: float = 0.25, iou: float = 0.5,
                prompts: Optional[Sequence[str]] = None) -> list[list[Detection]]:
        import torch
        phrases = self._prompts(prompts)
        texts = [[f"a photo of a {p}" for p in phrases]] * len(images)
        rgb = [im.convert("RGB") for im in images]
        inputs = self.processor(text=texts, images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        # OWLv2 pads the image to a square before resizing, so its boxes are relative to that square;
        # OWL-ViT resizes without padding. target_sizes are (height, width).
        square = "owlv2" in (self.checkpoint or "")
        sizes = [(max(im.size), max(im.size)) if square else im.size[::-1] for im in rgb]
        results = self.processor.post_process_grounded_object_detection(outputs, threshold=conf, target_sizes=sizes)
        out = []
        for im, r in zip(rgb, results):
            w, h = im.size
            dets = [Detection(phrases[int(c)], float(s), clip_box(b[0] / w, b[1] / h, b[2] / w, b[3] / h))
                    for b, s, c in zip(r["boxes"].tolist(), r["scores"].tolist(), r["labels"].tolist())]
            out.append(nms([d for d in dets if d.box[2] > d.box[0] and d.box[3] > d.box[1]], iou))
        return out
