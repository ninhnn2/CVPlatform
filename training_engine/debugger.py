"""Model debugging tools for classification CNNs: layer inspection, feature maps, Grad-CAM,
saliency, gradient health, and heuristic training diagnostics.

Everything here runs one image or one batch, on CPU by default, so it is safe to call
while a training job owns the GPU.
"""
from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IMAGENET_MEAN, IMAGENET_STD, DataConfig
from .datasets import build_transforms
from .datasets.classification import decode_rgb
from .registry import get_model

_ACTIVATIONS = (nn.ReLU, nn.ReLU6, nn.Hardswish, nn.SiLU, nn.GELU, nn.LeakyReLU, nn.Hardsigmoid, nn.Sigmoid, nn.Tanh)


class LoadedModel:
    """A model plus what is needed to feed it an image and read its answer."""

    def __init__(self, model: nn.Module, class_names: list[str], data: DataConfig, architecture: str, origin: str):
        self.model = model.eval()
        self.class_names = class_names
        self.data = data
        self.architecture = architecture
        self.origin = origin
        self.transform = build_transforms(data, train=False)

    def tensor(self, image_bytes: bytes) -> tuple[torch.Tensor, np.ndarray]:
        """Returns (input tensor 1x3xHxW, the same image as displayable RGB uint8 at the input size)."""
        rgb = decode_rgb(image_bytes)
        x = self.transform(image=rgb)["image"].unsqueeze(0)
        shown = x[0].clone()
        if self.data.normalize:
            shown = shown * torch.tensor(self.data.std).view(3, 1, 1) + torch.tensor(self.data.mean).view(3, 1, 1)
        shown = (shown.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        return x, shown


def load_from_checkpoint(path: str | Path) -> LoadedModel:
    from .inference import build_from_checkpoint, data_config_from_metadata, load_checkpoint
    ckpt = load_checkpoint(path)
    meta = ckpt["metadata"]
    if meta.get("task") != "classification":
        raise ValueError("the debugger works on classification models; this checkpoint is a "
                         f"{meta.get('task')} model")
    model = build_from_checkpoint(ckpt, torch.device("cpu"))
    return LoadedModel(model, meta["class_names"], data_config_from_metadata(meta), meta["architecture"],
                       f"checkpoint (epoch {ckpt.get('epoch')})")


def load_pretrained(architecture: str) -> LoadedModel:
    """An ImageNet-pretrained network from the model zoo - useful for studying what a trained CNN looks like."""
    spec = get_model(architecture)
    if spec.task != "classification" or not spec.pretrained_available:
        raise ValueError(f"{spec.display_name} has no pretrained classification weights")
    from torchvision.models import ResNet18_Weights
    names = list(ResNet18_Weights.DEFAULT.meta["categories"])   # the ImageNet-1k class list, same for every model
    data = DataConfig(image_size=spec.default_image_size, normalize=True, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return LoadedModel(spec.build(1000, pretrained=True), names, data, architecture, "ImageNet pretrained")


# ---- layers ------------------------------------------------------------------

@torch.no_grad()
def layer_table(lm: LoadedModel) -> dict[str, Any]:
    """Every leaf layer in execution order with shapes, parameters, and an estimate of activation memory."""
    size = lm.data.image_size
    x = torch.zeros(1, 3, size, size)
    rows: list[dict[str, Any]] = []
    hooks = []

    def hook(name: str):
        def fn(mod, inp, out):
            if not isinstance(out, torch.Tensor):
                return
            i = inp[0] if inp and isinstance(inp[0], torch.Tensor) else None
            row = {"name": name, "type": type(mod).__name__, "input_shape": list(i.shape) if i is not None else None,
                   "output_shape": list(out.shape), "params": sum(p.numel() for p in mod.parameters()),
                   "trainable": sum(p.numel() for p in mod.parameters() if p.requires_grad),
                   "activation_bytes": out.numel() * 4, "spatial": out.dim() == 4}
            if isinstance(mod, nn.Conv2d):
                row["detail"] = (f"kernel {tuple(mod.kernel_size)}, stride {tuple(mod.stride)}, padding {tuple(mod.padding)}"
                                 + (f", groups {mod.groups}" if mod.groups > 1 else ""))
                # multiply-accumulates of this layer for one image
                row["macs"] = int(out[0].numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1])
            elif isinstance(mod, nn.Linear):
                row["detail"] = f"{mod.in_features} -> {mod.out_features}"
                row["macs"] = mod.in_features * mod.out_features
            elif isinstance(mod, (nn.MaxPool2d, nn.AvgPool2d)):
                row["detail"] = f"kernel {mod.kernel_size}, stride {mod.stride}"
            rows.append(row)
        return fn

    for name, mod in lm.model.named_modules():
        if name and not list(mod.children()):
            hooks.append(mod.register_forward_hook(hook(name)))
    try:
        lm.model(x)
    finally:
        for h in hooks:
            h.remove()
    total = sum(p.numel() for p in lm.model.parameters())
    convs = [r["name"] for r in rows if r["type"] == "Conv2d"]
    return {"architecture": lm.architecture, "origin": lm.origin, "input_shape": [1, 3, size, size],
            "num_classes": len(lm.class_names), "total_params": total,
            "trainable_params": sum(p.numel() for p in lm.model.parameters() if p.requires_grad),
            "weights_mb_fp32": round(total * 4 / 2 ** 20, 2),
            "activations_mb_fp32": round(sum(r["activation_bytes"] for r in rows) / 2 ** 20, 2),
            "macs": sum(r.get("macs", 0) for r in rows),
            "default_cam_layer": convs[-1] if convs else None, "layers": rows}


def _module(model: nn.Module, name: str) -> nn.Module:
    mods = dict(model.named_modules())
    if name not in mods:
        raise ValueError(f"the model has no layer named '{name}'")
    return mods[name]


# ---- images ------------------------------------------------------------------

def png_data_url(img: np.ndarray) -> str:
    """RGB or single-channel uint8 image -> data URL."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("could not encode image")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def _colorize(a: np.ndarray, cmap: int = cv2.COLORMAP_VIRIDIS) -> np.ndarray:
    """2-D float array -> RGB, scaled to its own min..max."""
    lo, hi = float(a.min()), float(a.max())
    g = np.zeros(a.shape, np.uint8) if hi - lo < 1e-12 else ((a - lo) / (hi - lo) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(g, cmap), cv2.COLOR_BGR2RGB)


def _grid(maps: np.ndarray, tile: int = 72) -> np.ndarray:
    n = maps.shape[0]
    cols = min(8, n)
    rows = math.ceil(n / cols)
    canvas = np.full((rows * (tile + 2) + 2, cols * (tile + 2) + 2, 3), 24, np.uint8)
    for i in range(n):
        t = cv2.resize(_colorize(maps[i]), (tile, tile), interpolation=cv2.INTER_NEAREST)
        r, c = divmod(i, cols)
        canvas[2 + r * (tile + 2): 2 + r * (tile + 2) + tile, 2 + c * (tile + 2): 2 + c * (tile + 2) + tile] = t
    return canvas


def _predictions(lm: LoadedModel, logits: torch.Tensor, k: int = 5) -> list[dict[str, Any]]:
    probs = torch.softmax(logits.float(), 1)[0]
    top = torch.topk(probs, min(k, probs.numel()))
    return [{"class": lm.class_names[i], "index": int(i), "probability": float(p)} for p, i in zip(top.values, top.indices)]


# ---- feature maps ------------------------------------------------------------

@torch.no_grad()
def activations(lm: LoadedModel, image_bytes: bytes, layer: str, max_channels: int = 64,
                order: str = "strongest") -> dict[str, Any]:
    """What one layer outputs for one image: feature maps, their distribution, and dead channels."""
    x, shown = lm.tensor(image_bytes)
    captured: dict[str, torch.Tensor] = {}
    mod = _module(lm.model, layer)
    h = mod.register_forward_hook(lambda m, i, o: captured.update(out=o.detach(), inp=i[0].detach() if i else None))
    try:
        logits = lm.model(x)
    finally:
        h.remove()
    out = captured["out"][0].float()
    flat = out.flatten().numpy()
    hist, edges = np.histogram(flat, bins=40)
    result: dict[str, Any] = {
        "layer": layer, "type": type(mod).__name__, "output_shape": list(captured["out"].shape),
        "input_shape": list(captured["inp"].shape) if captured.get("inp") is not None else None,
        "input_image": png_data_url(shown), "predictions": _predictions(lm, logits),
        "stats": {"mean": float(flat.mean()), "std": float(flat.std()), "min": float(flat.min()), "max": float(flat.max()),
                  "zero_fraction": float((flat == 0).mean()), "nan": int(np.isnan(flat).sum()), "inf": int(np.isinf(flat).sum())},
        "histogram": {"counts": hist.tolist(), "edges": [float(e) for e in edges]},
    }
    if out.dim() == 3:
        c = out.shape[0]
        per = out.flatten(1)
        means, maxs = per.mean(1).numpy(), per.abs().max(1).values.numpy()
        dead = (maxs < 1e-8)
        idx = np.argsort(-per.abs().mean(1).numpy()) if order == "strongest" else np.arange(c)
        idx = idx[:max_channels]
        result |= {"channels": c, "shown_channels": [int(i) for i in idx],
                   "grid": png_data_url(_grid(out[idx].numpy())),
                   "mean_map": png_data_url(cv2.resize(_colorize(out.mean(0).numpy()), (256, 256), interpolation=cv2.INTER_NEAREST)),
                   "channel_means": [float(v) for v in means], "dead_channels": int(dead.sum()),
                   "dead_channel_indices": [int(i) for i in np.nonzero(dead)[0][:200]]}
    else:
        v = out.flatten().numpy()
        result |= {"channels": int(v.size), "vector": [float(t) for t in v[:512]]}
    return result


# ---- explanations ------------------------------------------------------------

def _overlay(shown: np.ndarray, heat: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    heat = cv2.resize(heat, (shown.shape[1], shown.shape[0]), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(heat.min()), float(heat.max())
    g = ((heat - lo) / (hi - lo + 1e-12) * 255).astype(np.uint8)
    color = cv2.cvtColor(cv2.applyColorMap(g, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return (shown * (1 - alpha) + color * alpha).astype(np.uint8)


# Cells per side at or below which a Grad-CAM map is too coarse to locate a small cue. Measured on a
# ResNet18 at 160 px trained with a corner square as a shortcut for one class: the 5x5 map of the last
# layer had its peak on the square in 0 of 120 trap images, the 10x10 map of layer3 in 83.
_COARSE_CAM_CELLS = 7


def _coarse_map_hint(table: dict[str, Any], heat_shape: tuple[int, ...], input_hw: tuple[int, ...]) -> Optional[dict[str, Any]]:
    """For a coarse map: how much of the input one cell covers, and the deepest layer whose map is at least twice as fine."""
    h, w = heat_shape
    if min(h, w) > _COARSE_CAM_CELLS:
        return None
    finer = [r for r in table["layers"] if r["spatial"] and len(r["output_shape"]) == 4
             and r["output_shape"][2] >= 2 * h and r["output_shape"][3] >= 2 * w]
    text = (f"Coarse map: each of its {h}×{w} cells covers about {input_hw[0] / h:.0f}×{input_hw[1] / w:.0f} pixels of the "
            f"{input_hw[0]}×{input_hw[1]} input, so it shows which region matters but cannot single out anything smaller "
            "than a cell, such as a logo, a watermark or a mark in a corner.")
    if finer:
        name, (fh, fw) = finer[-1]["name"], finer[-1]["output_shape"][2:]
        text += f" For small cues, try the {fh}×{fw} map of {name}, or saliency."
    else:
        name = None
        text += " For small cues, try saliency."
    return {"resolution_hint": text, "finer_layer": name}


def explain(lm: LoadedModel, image_bytes: bytes, method: str = "gradcam", layer: Optional[str] = None,
            target: Optional[int] = None) -> dict[str, Any]:
    """Grad-CAM, Grad-CAM++ or a vanilla saliency map for one image and one class (default: the predicted class)."""
    if method not in ("gradcam", "gradcam++", "saliency"):
        raise ValueError("method must be gradcam, gradcam++ or saliency")
    if target is not None and not 0 <= target < len(lm.class_names):
        raise ValueError(f"class index {target} is outside 0..{len(lm.class_names) - 1}")
    x, shown = lm.tensor(image_bytes)
    model = lm.model
    saved = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in saved:
        p.requires_grad_(True)   # a frozen backbone would otherwise cut the gradient path
    try:
        if method == "saliency":
            x = x.clone().requires_grad_(True)
            logits = model(x)
            cls = int(logits.argmax(1)) if target is None else target
            logits[0, cls].backward()
            heat = x.grad[0].abs().max(0).values.numpy()
            used, hint = "input", None
        else:
            table = None if layer else layer_table(lm)
            used = layer or table["default_cam_layer"]
            if used is None:
                raise ValueError("the model has no convolution layer for Grad-CAM")
            store: dict[str, torch.Tensor] = {}
            mod = _module(model, used)

            def fwd(m, i, o):
                o.retain_grad()
                store["a"] = o
            h = mod.register_forward_hook(fwd)
            try:
                logits = model(x)
            finally:
                h.remove()
            if store["a"].dim() != 4:
                raise ValueError(f"layer '{used}' does not output a feature map (shape {list(store['a'].shape)})")
            cls = int(logits.argmax(1)) if target is None else target
            model.zero_grad(set_to_none=True)
            logits[0, cls].backward()
            a, g = store["a"][0].detach(), store["a"].grad[0]
            if method == "gradcam":
                w = g.mean((1, 2))
            else:   # Grad-CAM++: pixel-wise weights from the second and third order terms
                g2, g3 = g ** 2, g ** 3
                denom = 2 * g2 + a.sum((1, 2), keepdim=True) * g3
                alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
                w = (alpha * F.relu(g)).sum((1, 2))
            heat = F.relu((w.view(-1, 1, 1) * a).sum(0)).numpy()
            hint = _coarse_map_hint(table or layer_table(lm), heat.shape, shown.shape[:2])
        if not 0 <= cls < len(lm.class_names):
            raise ValueError(f"class index {cls} is outside 0..{len(lm.class_names) - 1}")
    finally:
        model.zero_grad(set_to_none=True)
        for p, flag in saved:
            p.requires_grad_(flag)
    return {"method": method, "layer": used, "target_index": cls, "target_class": lm.class_names[cls],
            "predictions": _predictions(lm, logits.detach()), "input_image": png_data_url(shown),
            "overlay": png_data_url(_overlay(shown, heat)),
            "heatmap": png_data_url(cv2.resize(_colorize(heat, cv2.COLORMAP_JET), shown.shape[1::-1], interpolation=cv2.INTER_LINEAR)),
            "heatmap_shape": list(heat.shape), **(hint or {"resolution_hint": None, "finer_layer": None}),
            "note": "A heat map shows where the score of the chosen class is most sensitive. It is evidence about "
                    "the model's behaviour on this image, not a proof of what it has learned."}


# ---- gradient health ---------------------------------------------------------

def gradient_report(lm: LoadedModel, images: torch.Tensor, targets: torch.Tensor) -> dict[str, Any]:
    """One forward/backward pass on a real batch: per-layer weight and gradient statistics, and dead activations."""
    model = lm.model
    was_training = model.training
    model.train()   # as during training: BatchNorm uses batch statistics, dropout is active
    acts: list[dict[str, Any]] = []
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, _ACTIVATIONS):
            def fn(m, i, o, name=name):
                o = o.detach()
                per_unit = o.transpose(0, 1).flatten(1) if o.dim() > 1 else o.unsqueeze(0)
                acts.append({"name": name, "type": type(m).__name__, "zero_fraction": float((o <= 0).float().mean()),
                             "dead_units": int((per_unit.max(1).values <= 0).sum()), "units": int(per_unit.shape[0])})
            hooks.append(mod.register_forward_hook(fn))
    saved = [(p, p.requires_grad) for p in model.parameters()]
    try:
        model.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits.float(), targets)
        loss.backward()
        layers = []
        for name, p in model.named_parameters():
            if p.dim() < 2:   # weights only; biases and norm scales would triple the table
                continue
            w = p.detach()
            g = p.grad
            row = {"name": name, "shape": list(p.shape), "trainable": p.requires_grad,
                   "weight_mean": float(w.mean()), "weight_std": float(w.std()), "weight_norm": float(w.norm()),
                   "weight_nan_inf": int((~torch.isfinite(w)).sum())}
            if g is not None:
                gn = float(g.norm())
                row |= {"grad_norm": gn, "grad_abs_mean": float(g.abs().mean()), "grad_nan_inf": int((~torch.isfinite(g)).sum()),
                        "update_ratio": gn / (float(w.norm()) + 1e-12)}
            layers.append(row)
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        for p, flag in saved:
            p.requires_grad_(flag)
    norms = [r["grad_norm"] for r in layers if "grad_norm" in r]
    findings = []
    if any(r["weight_nan_inf"] or r.get("grad_nan_inf") for r in layers) or not math.isfinite(float(loss)):
        findings.append({"severity": "error", "title": "NaN or Inf values",
                         "detail": "Non-finite weights, gradients or loss on this batch. Usual suspects: learning rate too high, "
                                   "FP16 overflow, or a bad input."})
    if norms:
        first, last = norms[0], norms[-1]
        if last > 0 and first / last < 1e-3:
            findings.append({"severity": "warning", "title": "Gradients shrink towards the input",
                             "detail": f"The first weight layer receives a gradient {first / last:.1e} times the last one's. "
                                       "That pattern is what vanishing gradients look like; it is also normal for a frozen or "
                                       "already-converged early layer."})
        if max(norms) > 1e3:
            findings.append({"severity": "warning", "title": "Very large gradient",
                             "detail": f"Largest per-layer gradient norm is {max(norms):.1e}. If the loss also jumps, "
                                       "consider a lower learning rate or gradient clipping."})
        if all(n < 1e-7 for n in norms):
            findings.append({"severity": "warning", "title": "No gradient signal",
                             "detail": "Every layer's gradient is ~0 on this batch: the loss is saturated, or the model already fits it."})
    dead = [a for a in acts if a["units"] and a["dead_units"] / a["units"] > 0.4]
    if dead:
        findings.append({"severity": "warning", "title": "Layers with many inactive units",
                         "detail": ", ".join(f"{a['name']} ({a['dead_units']}/{a['units']})" for a in dead[:6]) +
                                   " never fired on this batch. A single batch is weak evidence; check a few more."})
    return {"loss": float(loss), "batch_size": int(images.shape[0]),
            "accuracy": float((logits.argmax(1) == targets).float().mean()), "layers": layers, "activations": acts,
            "global_grad_norm": float(math.sqrt(sum(n * n for n in norms))) if norms else None, "findings": findings}


# ---- training diagnostics ----------------------------------------------------

# Smallest validation-loss rise the overfitting and instability rules count, on top of their relative
# thresholds. Near zero a relative rise is noise: on 900 validation images a loss of 0.018 -> 0.022
# (+22 %) is about 4 nats in total, one or two confident mistakes. Cross-entropy is in nats per sample;
# detection losses are on a larger scale, where this floor does not matter.
_MIN_LOSS_RISE = 0.02


def _finding(id_: str, severity: str, title: str, evidence: str, explanation: str, steps: list[str]) -> dict[str, Any]:
    return {"id": id_, "severity": severity, "title": title, "evidence": evidence, "explanation": explanation,
            "next_steps": steps}


def diagnose(history: list[dict[str, Any]], config: dict[str, Any], class_counts: Optional[list[int]] = None,
             num_classes: Optional[int] = None) -> dict[str, Any]:
    """Rule-of-thumb reading of a training history. Each finding states the numbers it rests on."""
    out: list[dict[str, Any]] = []
    disclaimer = ("These are heuristics computed from the training curves. They point at things worth checking; "
                  "they do not establish a cause.")
    if len(history) < 2:
        return {"findings": [], "disclaimer": disclaimer, "note": "at least two finished epochs are needed"}
    n = len(history)
    tl = [r.get("train_loss") for r in history]
    vl = [r.get("val_loss") for r in history]
    detection = "val_map50_95" in history[-1]
    score_key = "val_map50_95" if detection else "val_accuracy"
    vs = [r.get(score_key) for r in history]
    ta = [r.get("train_accuracy") for r in history]
    last = history[-1]

    if any(v is None or not math.isfinite(v) for v in tl + vl):
        out.append(_finding("non_finite", "error", "Loss became NaN or infinite", "a non-finite loss value is in the history",
                            "The optimisation diverged.", ["Lower the learning rate (try 10x smaller)", "Turn FP16 off to rule out overflow",
                                                           "Check the inputs for corrupt images or labels"]))
        return {"findings": out, "disclaimer": disclaimer}

    best_i = min(range(n), key=lambda i: vl[i])
    if n >= 4 and best_i <= n - 3 and vl[-1] > vl[best_i] * 1.08 and vl[-1] - vl[best_i] > _MIN_LOSS_RISE \
            and tl[-1] < tl[best_i]:
        gap = f"; train accuracy {ta[-1]:.1%} vs validation {vs[-1]:.1%}" if not detection and ta[-1] is not None else ""
        out.append(_finding("overfitting", "warning", "Validation loss is rising while training loss falls",
                            f"validation loss was lowest at epoch {best_i + 1} ({vl[best_i]:.4f}) and is {vl[-1]:.4f} at epoch {n}; "
                            f"training loss went from {tl[best_i]:.4f} to {tl[-1]:.4f}{gap}",
                            "This is the usual signature of overfitting: the model keeps fitting the training set in ways that do not transfer.",
                            ["Use the best checkpoint (it is saved separately) rather than the last",
                             "Add augmentation or weight decay, or enable early stopping",
                             "Get more training data, or use a smaller / pretrained model"]))
    elif not detection and ta[-1] is not None and ta[-1] - vs[-1] > 0.15:
        out.append(_finding("generalisation_gap", "warning", "Large gap between training and validation accuracy",
                            f"train {ta[-1]:.1%} vs validation {vs[-1]:.1%} at epoch {n}",
                            "The model fits the training set much better than held-out data. Overfitting is one explanation; "
                            "a validation set that differs from the training set (other source, other class mix) is another.",
                            ["Compare a few training and validation images by eye", "Add augmentation or regularisation",
                             "Check that the split is random and has no near-duplicates across it"]))

    k = min(max(2, n // 4), n - 1)
    recent = (tl[-k - 1] - tl[-1]) / max(abs(tl[-k - 1]), 1e-12)
    if recent > 0.05 * k and best_i >= n - 2:
        out.append(_finding("not_converged", "info", "Training had not converged when it ended",
                            f"training loss still fell {recent:.1%} over the last {k} epochs and validation loss was at its best at epoch {best_i + 1} of {n}",
                            "Both curves were still improving, so the run probably stopped early (underfitting in the sense of too few steps).",
                            ["Train for more epochs (Resume keeps the optimizer state)", "Or raise the learning rate if progress is slow from the start"]))
    if not detection and num_classes and ta[-1] is not None and n >= 4 and ta[-1] < min(1.5 / num_classes, 0.9):
        out.append(_finding("not_learning", "warning", "Training accuracy is close to chance",
                            f"train accuracy {ta[-1]:.1%} after {n} epochs with {num_classes} classes (chance = {1 / num_classes:.1%})",
                            "The model is not fitting even the training set.",
                            ["Check labels and preprocessing on a few samples (Dataset page)", "Try a learning rate 10x higher and 10x lower",
                             "Confirm the model can overfit a tiny subset (20-50 images); if it cannot, the pipeline has a bug"]))

    if n >= 5:
        jumps = sum(1 for i in range(1, n) if vl[i] > vl[i - 1] * 1.2 and vl[i] - vl[i - 1] > _MIN_LOSS_RISE)
        if jumps >= max(2, n // 4):
            out.append(_finding("unstable", "warning", "Validation loss jumps from epoch to epoch",
                                f"validation loss rose by more than 20% (and {_MIN_LOSS_RISE}) in {jumps} of {n - 1} epoch transitions",
                                "Noisy validation loss usually means the learning rate is high for this batch size, or the validation set is small.",
                                ["Lower the learning rate or use a warm-up / cosine schedule", "Increase the batch size",
                                 "Check the validation set size - a few dozen images give noisy numbers by themselves"]))
    if tl[1] > tl[0] * 1.05 and (n < 3 or tl[2] > tl[0]):
        out.append(_finding("lr_high", "warning", "Training loss went up at the start",
                            f"training loss {tl[0]:.4f} -> {tl[1]:.4f} in the first two epochs (lr {history[0].get('lr')})",
                            "A loss that climbs from the first epoch often means the learning rate is too high.",
                            ["Divide the learning rate by 3-10", "With pretrained weights, start lower (1e-4 for AdamW is a common start)"]))
    if n >= 5 and abs(tl[0] - tl[4]) / max(abs(tl[0]), 1e-12) < 0.01 and (history[0].get("lr") or 1) < 1e-5:
        out.append(_finding("lr_low", "info", "Training loss barely moves and the learning rate is very small",
                            f"training loss changed {abs(tl[0] - tl[4]) / max(abs(tl[0]), 1e-12):.2%} over 5 epochs at lr {history[0].get('lr')}",
                            "The steps may simply be too small.", ["Raise the learning rate 10x and compare the first epochs"]))

    gn = [r.get("grad_norm") for r in history if r.get("grad_norm") is not None]
    gmax = [r.get("grad_norm_max") for r in history if r.get("grad_norm_max") is not None]
    if gn:
        med = sorted(gn)[len(gn) // 2]
        if gmax and med > 0 and max(gmax) > 50 * med:
            out.append(_finding("grad_spike", "warning", "Gradient norm spiked",
                                f"largest step gradient norm {max(gmax):.3g} vs a typical {med:.3g}",
                                "Occasional very large gradients can undo progress (exploding gradients).",
                                ["Lower the learning rate", "Look for outlier samples: corrupt images or wrong labels produce huge losses"]))
        if med < 1e-5:
            out.append(_finding("grad_vanish", "warning", "Gradient norm is close to zero",
                                f"typical gradient norm {med:.3g}", "With almost no gradient the weights barely change.",
                                ["Open the Gradient tab on a batch to see which layers receive no signal",
                                 "Check for saturated activations or a frozen backbone with a mis-sized head"]))

    if class_counts and min(class_counts) > 0 and max(class_counts) / min(class_counts) >= 5:
        f1 = last.get("val_f1")
        extra = f"; validation accuracy {vs[-1]:.1%} vs macro F1 {f1:.1%}" if (f1 is not None and not detection) else ""
        out.append(_finding("imbalance", "info", "Class imbalance in the training data",
                            f"largest class has {max(class_counts)} samples, smallest {min(class_counts)}{extra}",
                            "With imbalanced classes, accuracy can look good while small classes are missed; macro F1 and the per-class table show it.",
                            ["Read the per-class recall on the Evaluation page", "Consider focal loss, class-balanced sampling or more data for the small classes"]))
    if not detection and ta[-1] is not None and n >= 6 and ta[-1] < 0.9 and abs(tl[-1] - tl[-1 - k]) / max(abs(tl[-1 - k]), 1e-12) < 0.02 \
            and abs(ta[-1] - vs[-1]) < 0.05:
        out.append(_finding("plateau", "info", "Training accuracy has levelled off below 90%",
                            f"train accuracy {ta[-1]:.1%}, validation {vs[-1]:.1%}, training loss flat over the last {k} epochs",
                            "When a model stops improving on its own training set, candidates are: label noise, classes that are not "
                            "separable at this resolution, a model that is too small, or regularisation that is too strong.",
                            ["Inspect the confusion matrix: which pairs are confused?", "Look at misclassified training images for wrong labels",
                             "Try a larger model or a larger input size"]))
    return {"findings": out, "disclaimer": disclaimer}
