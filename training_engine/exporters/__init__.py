"""Model export.

Each format is an :class:`Exporter` in a registry. A TensorRT exporter can be added
later by registering one that consumes the ONNX file produced here - nothing else
has to change.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from ..inference import build_from_checkpoint, load_checkpoint


class ExportOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: str = "onnx"
    batch_size: int = Field(1, ge=1, le=256)
    image_size: Optional[int] = Field(None, ge=16, le=2048, description="defaults to the training size")
    image_height: Optional[int] = Field(None, ge=32, le=2048, description="detection only: a height other than image_size")
    dynamic_batch: bool = True
    opset: int = Field(17, ge=11, le=23)
    input_name: str = Field("input", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    output_name: str = Field("logits", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    validate_output: bool = True
    # RKNN only
    target_platform: str = Field("rv1106", pattern=r"^r[kv][0-9a-z]+$")
    quantize: bool = True
    calibration_images: int = Field(100, ge=1, le=2000)


Exporter = Callable[[torch.nn.Module, torch.Tensor, Path, dict[str, Any], ExportOptions], dict[str, Any]]
_EXPORTERS: dict[str, tuple[str, Exporter]] = {}


def register_exporter(fmt: str, extension: str, fn: Exporter) -> None:
    _EXPORTERS[fmt] = (extension, fn)


def export_formats() -> list[str]:
    return sorted(_EXPORTERS)


def _export_pth(model, example, path, metadata, opts) -> dict[str, Any]:
    torch.save({"model_state": model.state_dict(), "metadata": metadata}, path)
    reloaded = build_from_checkpoint(load_checkpoint(path), torch.device("cpu"))
    with torch.no_grad():
        diff = float((reloaded(example) - model(example)).abs().max())
    return {"checked": True, "passed": diff == 0.0, "max_abs_diff": diff, "runtime": "pytorch reload"}


def _export_torchscript(model, example, path, metadata, opts) -> dict[str, Any]:
    traced = torch.jit.trace(model, example)
    torch.jit.save(traced, str(path), _extra_files={"metadata.json": json.dumps(metadata)})
    if not opts.validate_output:
        return {"checked": False}
    loaded = torch.jit.load(str(path), map_location="cpu")
    with torch.no_grad():
        diff = float((loaded(example) - model(example)).abs().max())
    return {"checked": True, "passed": diff < 1e-4, "max_abs_diff": diff, "runtime": "torch.jit"}


def _export_onnx(model, example, path, metadata, opts) -> dict[str, Any]:
    import onnx

    dynamic = {opts.input_name: {0: "batch"}, opts.output_name: {0: "batch"}} if opts.dynamic_batch else None
    torch.onnx.export(model, (example,), str(path), input_names=[opts.input_name], output_names=[opts.output_name],
                      opset_version=opts.opset, dynamic_axes=dynamic, dynamo=False)
    proto = onnx.load(str(path))
    for k, v in metadata.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = k, v if isinstance(v, str) else json.dumps(v)
    onnx.save(proto, str(path))
    onnx.checker.check_model(str(path))
    if not opts.validate_output:
        return {"checked": False}
    return validate_onnx(path, model, example, opts.dynamic_batch)


def _export_rknn(model, example, path, metadata, opts) -> dict[str, Any]:
    raise ValueError("RKNN export is implemented for detection models only")   # those go through ..rockchip


def validate_onnx(path: Path, model: torch.nn.Module, example: torch.Tensor, dynamic_batch: bool) -> dict[str, Any]:
    """Run the ONNX file in ONNX Runtime and compare with PyTorch on the same random input."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    batches = [example.shape[0]] + ([example.shape[0] + 2] if dynamic_batch else [])
    worst, top1_match = 0.0, True
    gen = torch.Generator().manual_seed(0)
    for b in batches:
        x = torch.rand((b, *example.shape[1:]), generator=gen)
        with torch.no_grad():
            ref = model(x).numpy()
        out = session.run(None, {name: x.numpy()})[0]
        worst = max(worst, float(np.abs(out - ref).max()))
        top1_match &= bool((out.argmax(1) == ref.argmax(1)).all())
    return {"checked": True, "passed": worst < 1e-3 and top1_match, "max_abs_diff": worst,
            "top1_match": top1_match, "tested_batch_sizes": batches,
            "runtime": f"onnxruntime {ort.__version__} (CPU)"}


register_exporter("pth", ".pth", _export_pth)
register_exporter("torchscript", ".torchscript.pt", _export_torchscript)
register_exporter("onnx", ".onnx", _export_onnx)
register_exporter("rknn", ".rknn", _export_rknn)


def export_model(checkpoint_path: str | Path, output_dir: str | Path, options: ExportOptions,
                 name: str = "model", extra_metadata: Optional[dict[str, Any]] = None,
                 manifest_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Export a training checkpoint. Returns path, metadata and the validation result.

    ``manifest_path`` is the dataset version the model was trained on; RKNN takes its calibration
    and test pictures from it.

    The metadata is embedded in the file and also written next to it as ``<file>.metadata.json``.
    """
    if options.format not in _EXPORTERS:
        raise ValueError(f"unknown export format '{options.format}'; available: {export_formats()}")
    ext, fn = _EXPORTERS[options.format]
    ckpt = load_checkpoint(checkpoint_path)
    if ckpt.get("metadata", {}).get("task") == "detection":
        if options.format == "rknn":
            from ..rockchip import export_rknn
            return export_rknn(checkpoint_path, Path(output_dir), name, manifest_path, options.target_platform,
                               options.image_height, options.image_size, options.quantize, options.calibration_images,
                               options.validate_output, extra_metadata=extra_metadata)
        from ..detection import export_detection
        return export_detection(checkpoint_path, Path(output_dir), options.format, name, options.image_size,
                                options.batch_size, options.dynamic_batch, options.opset, options.validate_output,
                                extra_metadata, options.image_height)
    if options.image_height not in (None, options.image_size):
        raise ValueError("classification models take square pictures: leave image_height out")
    model = build_from_checkpoint(ckpt, torch.device("cpu"))
    metadata = {**ckpt["metadata"], **(extra_metadata or {})}
    size = options.image_size or metadata["input_size"][-1]
    metadata["input_size"] = [3, size, size]
    metadata["export"] = {"format": options.format, "batch_size": options.batch_size,
                          "dynamic_batch": options.dynamic_batch if options.format == "onnx" else False,
                          "opset": options.opset if options.format == "onnx" else None,
                          "input_name": options.input_name, "output_name": options.output_name,
                          "output": "logits (apply softmax for probabilities)"}
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}{ext}"
    example = torch.rand(options.batch_size, 3, size, size, generator=torch.Generator().manual_seed(0))
    validation = fn(model, example, path, metadata, options)
    Path(str(path) + ".metadata.json").write_text(json.dumps(metadata, indent=2))
    return {"path": str(path), "size_bytes": path.stat().st_size, "metadata": metadata, "validation": validation}
