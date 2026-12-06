"""Model statistics: parameter counts, FLOPs estimate, per-layer summary."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from .registry import get_model


@torch.no_grad()
def model_stats(architecture: str, num_classes: int = 1000, image_size: int | None = None,
                freeze_backbone: bool = False) -> dict[str, Any]:
    spec = get_model(architecture)
    size = image_size or spec.default_image_size
    if size < spec.min_image_size:
        raise ValueError(f"{spec.display_name} needs image_size >= {spec.min_image_size}")
    model = spec.build(num_classes, pretrained=False).eval()
    total = sum(p.numel() for p in model.parameters())
    trainable = spec.freeze_backbone(model) if freeze_backbone else total
    x = torch.zeros(1, 3, size, size)

    layers: list[dict[str, Any]] = []
    hooks = []

    def hook(name: str):
        def fn(mod: nn.Module, _inp, out):
            layers.append({
                "name": name, "type": type(mod).__name__,
                "output_shape": list(out.shape) if isinstance(out, torch.Tensor) else None,
                "params": sum(p.numel() for p in mod.parameters()),
            })
        return fn

    for name, mod in model.named_modules():
        if name and not list(mod.children()):
            hooks.append(mod.register_forward_hook(hook(name)))
    flops, flops_error = None, None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as counter:
            model(x)
        flops = int(counter.get_total_flops())
    except Exception as exc:  # FLOPs are "where supported"
        flops_error = f"{type(exc).__name__}: {exc}"
        layers.clear()
        model(x)
    finally:
        for h in hooks:
            h.remove()
    return {
        "architecture": architecture, "num_classes": num_classes, "input_shape": [1, 3, size, size],
        "total_params": total, "trainable_params": trainable,
        "size_mb_fp32": round(total * 4 / 2 ** 20, 2),
        "flops": flops, "flops_error": flops_error, "layers": layers,
    }
