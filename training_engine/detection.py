"""Object detection on top of Ultralytics (YOLOv8, YOLO11, YOLO26, RT-DETR): data, evaluation, inference, export.

A detection checkpoint is two files side by side:
  best.pt   - the Ultralytics weights
  best.pth  - a small description (metadata, epoch, history) in the same format the
              classification checkpoints use, so the rest of the platform treats both alike.
"""
from __future__ import annotations

import io
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml

from .datasets import Manifest


def weights_dir() -> Path:
    d = Path(os.environ.get("CNN_PLATFORM_WEIGHTS") or Path.home() / ".cache" / "cnn-platform" / "weights")
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextmanager
def in_weights_dir():
    """Ultralytics downloads helper files (pretrained weights, the AMP self-test model) into the
    working directory; keep them in the weights cache instead of wherever the process started."""
    old = os.getcwd()
    os.chdir(weights_dir())
    try:
        yield
    finally:
        os.chdir(old)


def is_detection_checkpoint(ckpt: dict[str, Any]) -> bool:
    return ckpt.get("metadata", {}).get("task") == "detection"


def weights_path(checkpoint_path: str | Path) -> Path:
    """The Ultralytics .pt that belongs to a .pth description."""
    p = Path(checkpoint_path)
    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    w = p.parent / ckpt["weights_file"]
    if not w.is_file():
        raise FileNotFoundError(f"weights file {w.name} is missing next to {p.name}")
    return w


def write_data_yaml(manifest: Manifest, out_dir: Path) -> Path:
    """Describe a dataset version to Ultralytics without copying anything: one text file of image
    paths per split. Labels are found next to the images (…/images/… -> …/labels/….txt)."""
    if manifest.format != "yolo":
        raise ValueError(f"detection training needs a YOLO-format dataset (this one is '{manifest.format}'). "
                         "Open it in a label project and export it to get one.")
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(manifest.root)
    data: dict[str, Any] = {"path": str(out_dir), "names": {i: c for i, c in enumerate(manifest.classes)}}
    for split in ("train", "val", "test"):
        items = manifest.items(split)
        if items:
            (out_dir / f"{split}.txt").write_text("".join(f"{root / p}\n" for p, _ in items))
            data[split] = f"{split}.txt"
    path = out_dir / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return path


def _device_arg(device: torch.device | str) -> Any:
    return 0 if str(device).startswith("cuda") else "cpu"


def evaluate_detection(checkpoint_path: str | Path, manifest_path: str | Path, split: str = "test", batch_size: int = 16,
                       num_workers: int = 2, device: str = "auto", work_dir: Optional[Path] = None) -> dict[str, Any]:
    from ultralytics import YOLO

    from .utils import resolve_device
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    meta = ckpt["metadata"]
    manifest = Manifest.load(manifest_path)
    if manifest.classes != meta["class_names"]:
        raise ValueError("dataset classes do not match the classes the model was trained on")
    if manifest.counts().get(split, 0) == 0:
        raise ValueError(f"split '{split}' is empty in this dataset version")
    work = Path(work_dir or Path(checkpoint_path).parent / "eval")
    data = write_data_yaml(manifest, work / "data")
    with in_weights_dir():
        model = YOLO(str(weights_path(checkpoint_path)))
        m = model.val(data=str(data), split=split, imgsz=meta["input_size"][-1], batch=batch_size, workers=num_workers,
                      device=_device_arg(resolve_device(device)), project=str(work), name="val", exist_ok=True,
                      plots=False, verbose=False)
    box = m.box
    names = manifest.classes
    support = {int(c): int(n) for c, n in enumerate(getattr(m, "nt_per_class", []))} if getattr(m, "nt_per_class", None) is not None else {}
    per_class = []
    for k, c in enumerate(box.ap_class_index.tolist()):
        p, r = float(box.p[k]), float(box.r[k])
        per_class.append({"class": names[c], "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                          "ap50": float(box.ap50[k]), "ap50_95": float(box.ap[k]), "support": support.get(c)})
    curves = []
    try:   # precision over 1000 recall points per class; keep 101
        px, prec = np.asarray(box.px), np.asarray(box.prec_values)
        idx = np.linspace(0, len(px) - 1, 101).astype(int)
        for k, c in enumerate(box.ap_class_index.tolist()):
            curves.append({"class": names[c], "ap": float(box.ap50[k]), "recall": px[idx].round(4).tolist(),
                           "precision": prec[k][idx].round(4).tolist()})
    except Exception:
        curves = []
    cm = getattr(getattr(m, "confusion_matrix", None), "matrix", None)
    mp, mr = float(box.mp), float(box.mr)
    return {"task": "detection", "split": split, "checkpoint_epoch": ckpt.get("epoch"),
            "map50": float(box.map50), "map50_95": float(box.map), "precision": mp, "recall": mr,
            "f1": 2 * mp * mr / (mp + mr) if mp + mr else 0.0,
            "num_samples": manifest.counts()[split], "num_instances": int(sum(support.values())) if support else None,
            "classes": names, "per_class": per_class, "pr_curves": curves,
            # Ultralytics convention: rows = predicted class, columns = true class, last index = background
            "detection_confusion": {"labels": [*names, "background"], "matrix": np.asarray(cm).astype(int).tolist()} if cm is not None else None,
            "speed_ms_per_image": {k: round(float(v), 2) for k, v in (m.speed or {}).items()}}


class DetectionPredictor:
    def __init__(self, checkpoint_path: str | Path, device: str = "cpu"):
        from ultralytics import YOLO
        self.metadata = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["metadata"]
        self.model = YOLO(str(weights_path(checkpoint_path)))
        self.device = device

    def predict(self, image_bytes: bytes, conf: float = 0.25, iou: float = 0.5) -> dict[str, Any]:
        from PIL import Image
        try:
            im = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as exc:
            raise ValueError("not a readable image") from exc
        r = self.model.predict(im, conf=conf, iou=iou, imgsz=self.metadata["input_size"][-1], device=self.device, verbose=False)[0]
        names = self.model.names
        return {"width": im.size[0], "height": im.size[1],
                "boxes": [{"class": names[int(c)], "index": int(c), "confidence": float(s), "box": [float(v) for v in b]}
                          for b, s, c in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]}


def export_detection(checkpoint_path: str | Path, out_dir: Path, fmt: str, name: str, image_size: Optional[int],
                     batch_size: int, dynamic_batch: bool, opset: int, validate: bool,
                     extra_metadata: Optional[dict[str, Any]] = None, image_height: Optional[int] = None) -> dict[str, Any]:
    """pth -> the Ultralytics .pt as is; torchscript / onnx -> Ultralytics' exporter."""
    import json

    from ultralytics import YOLO
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = {**ckpt["metadata"], **(extra_metadata or {})}
    size = image_size or metadata["input_size"][-1]
    height = image_height or size
    metadata["input_size"] = [3, height, size]
    out_dir.mkdir(parents=True, exist_ok=True)
    src = out_dir / f"{name}.pt"
    shutil.copy2(weights_path(checkpoint_path), src)
    validation: dict[str, Any] = {"checked": False}
    if fmt == "pth":
        path = src
        metadata["export"] = {"format": "ultralytics .pt", "load_with": "ultralytics.YOLO(path)"}
    else:
        with in_weights_dir():
            model = YOLO(str(src))
            kw: dict[str, Any] = {"format": fmt, "imgsz": (height, size), "batch": batch_size, "device": "cpu", "simplify": False}
            if fmt == "onnx":
                kw |= {"dynamic": dynamic_batch, "opset": opset}
            path = Path(model.export(**kw))
        src.unlink()
        metadata["export"] = {"format": fmt, "batch_size": batch_size, "dynamic_batch": dynamic_batch if fmt == "onnx" else False,
                              "opset": opset if fmt == "onnx" else None,
                              "input": "RGB, pixels / 255, letterboxed to the input size, NCHW float32",
                              "output": "Ultralytics detection head output (see docs.ultralytics.com for decoding)"}
        if validate and fmt == "onnx":
            import onnxruntime as ort
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            x = torch.rand((batch_size, 3, height, size), generator=torch.Generator().manual_seed(0))
            out = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0]
            net = YOLO(str(weights_path(checkpoint_path))).model.float().eval()
            with torch.no_grad():
                ref = net(x)
            ref = (ref[0] if isinstance(ref, (list, tuple)) else ref).numpy()
            same_shape = tuple(out.shape) == tuple(ref.shape)
            diff = float(np.abs(out - ref).max()) if same_shape else None
            scale = float(np.abs(ref).max()) or 1.0
            validation = {"checked": True, "passed": bool(same_shape and np.isfinite(out).all() and diff / scale < 1e-3),
                          "max_abs_diff": diff, "relative_to_output_range": diff / scale if diff is not None else None,
                          "output_shape": list(out.shape), "runtime": f"onnxruntime {ort.__version__} (CPU)"}
    Path(str(path) + ".metadata.json").write_text(json.dumps(metadata, indent=2))
    return {"path": str(path), "size_bytes": path.stat().st_size, "metadata": metadata, "validation": validation}
