"""RKNN export: detectors for the NPU of Rockchip SoCs (RV1103/RV1106, RK3562/66/68/76/88).

What the NPU gets is the network up to the last convolutions of the detection head. Decoding the
boxes (softmax over the distance bins, anchors, sigmoid, NMS) stays on the CPU of the board: in INT8
one scale would have to cover pixels (0..640) and scores (0..1), and the scores would vanish.
:func:`decode` is the reference for that part.

rknn-toolkit2 has no build for this platform's Python, so the conversion runs in a second
interpreter: CNN_PLATFORM_RKNN_PYTHON, or a conda environment that has the toolkit.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from ..datasets import Manifest

PLATFORMS = ("rv1103", "rv1106", "rk3562", "rk3566", "rk3568", "rk3576", "rk3588")
FAMILIES = ("yolov8", "yolo11")          # heads with separate box / class convolutions and distance bins
OPSET = 12                               # accepted by every toolkit version that knows these SoCs
CONVERT = Path(__file__).with_name("convert.py")
MIN_AGREEMENT = 0.7


class RknnUnavailable(RuntimeError):
    pass


@lru_cache
def _find_toolkit(configured: str) -> Optional[str]:
    if configured:
        return configured if os.access(configured, os.X_OK) else None
    for base in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
        for pkg in sorted((Path.home() / base / "envs").glob("*/lib/python3*/site-packages/rknn/api")):
            python = pkg.parents[4] / "bin" / "python"
            if os.access(python, os.X_OK):
                return str(python)
    return None


def toolkit_python() -> str:
    configured = os.environ.get("CNN_PLATFORM_RKNN_PYTHON", "")
    python = _find_toolkit(configured)
    if python is None:
        raise RknnUnavailable(f"CNN_PLATFORM_RKNN_PYTHON is '{configured}', which is not an executable" if configured else
                              "rknn-toolkit2 was not found: install it in a conda environment, or set "
                              "CNN_PLATFORM_RKNN_PYTHON to the Python that has it (docs/trien-khai-rockchip.md)")
    return python


def unsupported_reason(metadata: dict[str, Any]) -> Optional[str]:
    """Why a trained model cannot be exported to RKNN; None if it can."""
    arch = str(metadata.get("architecture", ""))
    if metadata.get("task") != "detection":
        return "RKNN export is implemented for detection models only"
    if not arch.startswith(FAMILIES):
        return f"RKNN export needs a YOLOv8 or YOLO11 detector; this model is {arch}"
    return None


def info() -> dict[str, Any]:
    try:
        toolkit_python()
        return {"available": True, "reason": None, "platforms": list(PLATFORMS)}
    except RknnUnavailable as exc:
        return {"available": False, "reason": str(exc), "platforms": list(PLATFORMS)}


# ---- pictures ------------------------------------------------------------------

def letterbox(image, height: int, width: int) -> np.ndarray:
    """PIL image -> uint8 RGB HWC, scaled to fit and centred on grey 114, as in training."""
    from PIL import Image
    im = image.convert("RGB")
    r = min(width / im.width, height / im.height)
    w, h = max(1, round(im.width * r)), max(1, round(im.height * r))
    out = np.full((height, width, 3), 114, np.uint8)
    y, x = (height - h) // 2, (width - w) // 2
    out[y:y + h, x:x + w] = np.asarray(im.resize((w, h), Image.BILINEAR))
    return out


def _sample(manifest: Manifest, splits: tuple[str, ...], n: int) -> list[Path]:
    """n pictures spread evenly over the first of these splits that has any."""
    for split in splits:
        items = manifest.items(split)
        if items:
            step = max(1, len(items) / n)
            return [Path(manifest.root) / items[int(i * step)][0] for i in range(min(n, len(items)))]
    return []


# ---- the CPU half of the detector ------------------------------------------------

def decode(outputs: list[np.ndarray], strides: list[int], conf: float = 0.25, iou: float = 0.5) -> np.ndarray:
    """[box, class] per stride for ONE picture, each (channels, h, w), raw values of the last
    convolutions -> rows of x1, y1, x2, y2 (input pixels), score, class."""
    rows = []
    for k, stride in enumerate(strides):
        box, cls = outputs[2 * k], outputs[2 * k + 1]
        best = cls.max(0)
        ys, xs = np.nonzero(best > np.log(conf / (1 - conf)))      # threshold before the sigmoid
        if not len(ys):
            continue
        bins = box[:, ys, xs].reshape(4, -1, len(ys))
        p = np.exp(bins - bins.max(1, keepdims=True))
        left, top, right, bottom = (p * np.arange(p.shape[1])[None, :, None]).sum(1) / p.sum(1)
        cx, cy = xs + 0.5, ys + 0.5
        rows.append(np.stack([(cx - left) * stride, (cy - top) * stride, (cx + right) * stride, (cy + bottom) * stride,
                              1 / (1 + np.exp(-best[ys, xs])), cls[:, ys, xs].argmax(0)], 1))
    d = np.concatenate(rows) if rows else np.zeros((0, 6))
    d, keep = d[np.argsort(-d[:, 4], kind="stable")], []
    while len(d):
        keep.append(d[0])
        d = d[1:][(_iou(d[0], d[1:]) <= iou) | (d[1:, 5] != d[0, 5])]
    return np.stack(keep) if keep else np.zeros((0, 6))


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    wh = np.clip(np.minimum(a[2:4], b[:, 2:4]) - np.maximum(a[:2], b[:, :2]), 0, None)
    inter = wh[:, 0] * wh[:, 1]
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(area, 1e-9)


def agreement(reference: list[np.ndarray], other: list[np.ndarray], sure: float = 0.4) -> dict[str, Any]:
    """How much of what one version of a detector finds the other finds too (same class, IoU >= 0.5).
    Only boxes one side is sure of count; the other side may be less sure (its own threshold)."""
    def found(a, b):
        hit = [bool(len(q) and ((_iou(r, q) >= 0.5) & (q[:, 5] == r[5])).any()) for p, q in zip(a, b) for r in p if r[4] >= sure]
        return sum(hit), len(hit)
    (kept, n_ref), (backed, n_other) = found(reference, other), found(other, reference)
    return {"boxes_float": n_ref, "boxes_rknn": n_other, "kept": kept / n_ref if n_ref else None,
            "confirmed": backed / n_other if n_other else None}


# ---- export ----------------------------------------------------------------------

class _RawHead(torch.nn.Module):
    """The network without the decoding: [box, class] convolution outputs of each stride."""

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net, self.head = net, net.model[-1]
        self.head.forward = lambda x: [f[i](x[i]) for i in range(self.head.nl) for f in (self.head.cv2, self.head.cv3)]

    def forward(self, x):
        return tuple(self.net._predict_once(x))


def _run_toolkit(spec: dict[str, Any], work: Path, timeout: int) -> str:
    (work / "spec.json").write_text(json.dumps(spec))
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["CUDA_VISIBLE_DEVICES"] = ""
    r = subprocess.run([toolkit_python(), str(CONVERT), str(work / "spec.json")], cwd=work, env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    if r.returncode or not Path(spec["out"]).is_file():
        lines = [ln for ln in r.stdout.splitlines() if ln.strip() and "%|" not in ln]
        raise RuntimeError("RKNN conversion failed:\n" + "\n".join(lines[-12:]))
    return r.stdout


def export_rknn(checkpoint_path: str | Path, out_dir: Path, name: str, manifest_path: Optional[str | Path],
                target_platform: str = "rv1106", height: Optional[int] = None, width: Optional[int] = None,
                quantize: bool = True, calibration_images: int = 100, validate: bool = True, check_images: int = 16,
                extra_metadata: Optional[dict[str, Any]] = None, timeout: int = 3600) -> dict[str, Any]:
    from PIL import Image
    from ultralytics import YOLO

    from ..detection import weights_path
    metadata = {**torch.load(checkpoint_path, map_location="cpu", weights_only=True)["metadata"], **(extra_metadata or {})}
    if reason := unsupported_reason(metadata):
        raise ValueError(reason)
    if target_platform not in PLATFORMS:
        raise ValueError(f"unknown Rockchip platform '{target_platform}'; available: {', '.join(PLATFORMS)}")
    width = width or metadata["input_size"][-1]
    height = height or width
    if width % 32 or height % 32:
        raise ValueError(f"width and height must be multiples of 32 (got {width}x{height})")
    if not quantize and target_platform.startswith("rv"):
        raise ValueError(f"the NPU of {target_platform} runs INT8 only; leave quantisation on")
    toolkit_python()                                    # fail before the slow part
    manifest = Manifest.load(manifest_path) if manifest_path else None
    if manifest is None and quantize:
        raise ValueError("INT8 needs calibration pictures, and the dataset version of this model is gone")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}-{target_platform}.rknn"
    net = YOLO(str(weights_path(checkpoint_path))).model.float().fuse().eval()
    head = net.model[-1]
    strides, reg_max, nc = [int(s) for s in head.stride], int(head.reg_max), int(head.nc)
    names = [f"{k}{i}" for i in range(len(strides)) for k in ("box", "cls")]
    with tempfile.TemporaryDirectory(prefix="rknn-", dir=out_dir) as tmp:
        work = Path(tmp)
        example = torch.zeros(1, 3, height, width)
        with torch.no_grad():
            net(example)                                # builds the anchors for this size
            check = [letterbox(Image.open(p), height, width) for p in _sample(manifest, ("val", "test", "train"), check_images)] \
                if validate and manifest else []
            batches = [torch.from_numpy(im).permute(2, 0, 1)[None].float() / 255 for im in check]
            full = [net(x)[0][0].numpy() for x in batches[:2]]
        raw = _RawHead(net)
        onnx_path = work / "model.onnx"
        torch.onnx.export(raw, (example,), str(onnx_path), input_names=["images"], output_names=names, opset_version=OPSET,
                          dynamo=False)
        spec: dict[str, Any] = {"onnx": str(onnx_path), "out": str(path), "target_platform": target_platform,
                                "quantize": quantize, "dataset": str(work / "calibration.txt")}
        n_calib = 0
        if quantize:
            files = []
            for i, p in enumerate(_sample(manifest, ("train", "val"), calibration_images)):
                files.append(work / f"c{i:04d}.png")
                Image.fromarray(letterbox(Image.open(p), height, width)).save(files[-1], compress_level=1)
            n_calib = len(files)
            (work / "calibration.txt").write_text("".join(f"{f}\n" for f in files))
        if check:
            np.save(work / "check.npy", np.stack(check))
            spec |= {"check": str(work / "check.npy"), "check_out": str(work / "check.npz")}
        log = _run_toolkit(spec, work, timeout)
        (out_dir / f"{path.name}.log").write_text(log)
        validation: dict[str, Any] = {"checked": False}
        if check:
            with np.load(work / "check.npz") as z:
                sim = [z[f"o{i}"] for i in range(len(names))]
            validation = _validate(onnx_path, batches, full, sim, strides, nc)
    metadata["input_size"] = [3, height, width]
    metadata["export"] = {
        "format": "rknn", "target_platform": target_platform, "quantization": "int8" if quantize else "fp16",
        "calibration_images": n_calib, "opset": OPSET, "batch_size": 1,
        "input": "RGB uint8, NHWC, letterboxed (grey 114) to the input size; the division by 255 is inside the model",
        "outputs": [{"name": n, "stride": strides[i // 2], "channels": nc if i % 2 else 4 * reg_max,
                     "height": height // strides[i // 2], "width": width // strides[i // 2]} for i, n in enumerate(names)],
        "reg_max": reg_max, "decode": "training_engine/rockchip: decode()"}
    Path(str(path) + ".metadata.json").write_text(json.dumps(metadata, indent=2))
    return {"path": str(path), "size_bytes": path.stat().st_size, "metadata": metadata, "validation": validation}


def _validate(onnx_path: Path, batches: list[torch.Tensor], full: list[np.ndarray], sim: list[np.ndarray],
              strides: list[int], nc: int) -> dict[str, Any]:
    """Two questions: is the shortened graph still the trained network, and does the converted model
    (run in the toolkit's simulator) still find what the trained one finds?"""
    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    floats = [session.run(None, {"images": x.numpy()}) for x in batches]
    diff = 0.0
    for f, ref in zip(floats, full):                    # class scores of the complete model, same order of cells
        scores = np.concatenate([1 / (1 + np.exp(-o[0].reshape(nc, -1))) for o in f[1::2]], 1)
        diff = max(diff, float(np.abs(scores - ref[4:4 + nc]).max()))
    a = agreement([decode([o[0] for o in f], strides) for f in floats],
                  [decode([o[i] for o in sim], strides) for i in range(len(batches))])
    shares = [v for v in (a["kept"], a["confirmed"]) if v is not None]
    # a share of a handful of boxes says nothing, e.g. for a model that was hardly trained
    judged = a["boxes_float"] >= 10
    ok = diff < 1e-3 and (not judged or min(shares) >= MIN_AGREEMENT)
    return {"checked": True, "passed": bool(ok), "max_abs_diff": diff, "agreement": min(shares) if shares else None, **a,
            "tested_images": len(batches), "enough_boxes": judged,
            "runtime": "rknn-toolkit2 simulator against ONNX Runtime"}
