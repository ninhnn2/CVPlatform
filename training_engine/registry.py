"""Model plugin registry.

A new architecture is added by registering a :class:`ModelSpec`; the trainers,
exporters and API only ever look models up here, so the core never changes.

Plugins: any importable module listed in the ``CNN_PLATFORM_PLUGINS`` environment
variable (comma separated) is imported on first use and may call
:func:`register_model`. Plugins are code installed on the server by its operator -
nothing uploaded through the web UI is ever imported.
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch.nn as nn


@dataclass(frozen=True)
class ModelSpec:
    name: str
    task: str
    display_name: str
    family: str
    description: str
    builder: Callable[[int, bool], nn.Module]  # (num_classes, pretrained) -> model
    head_prefixes: tuple[str, ...]  # parameter-name prefixes that stay trainable when the backbone is frozen
    pretrained_available: bool = False
    pretrained_source: Optional[str] = None
    default_image_size: int = 224
    min_image_size: int = 32
    source: str = "builtin"
    tags: tuple[str, ...] = field(default_factory=tuple)

    def build(self, num_classes: int, pretrained: bool = False) -> nn.Module:
        if pretrained and not self.pretrained_available:
            raise ValueError(f"{self.name} has no pretrained weights")
        return self.builder(num_classes, pretrained)

    def freeze_backbone(self, model: nn.Module) -> int:
        """Freeze every parameter outside the head; returns how many stay trainable."""
        trainable = 0
        for pname, p in model.named_parameters():
            keep = any(pname == h or pname.startswith(h + ".") for h in self.head_prefixes)
            p.requires_grad = keep
            trainable += p.numel() if keep else 0
        if trainable == 0:
            raise RuntimeError(f"{self.name}: freezing the backbone left nothing to train")
        return trainable


_REGISTRY: dict[str, ModelSpec] = {}
_loaded = False


def register_model(spec: ModelSpec) -> ModelSpec:
    if spec.name in _REGISTRY and _REGISTRY[spec.name] is not spec:
        raise ValueError(f"model '{spec.name}' is already registered")
    _REGISTRY[spec.name] = spec
    return spec


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    importlib.import_module("training_engine.models")  # built-ins
    for mod in filter(None, (m.strip() for m in os.environ.get("CNN_PLATFORM_PLUGINS", "").split(","))):
        before = set(_REGISTRY)
        importlib.import_module(mod)
        for name in set(_REGISTRY) - before:
            object.__setattr__(_REGISTRY[name], "source", f"plugin:{mod}")


def get_model(name: str) -> ModelSpec:
    _ensure_loaded()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown model architecture '{name}'; available: {sorted(_REGISTRY)}") from None


def list_models(task: Optional[str] = None) -> list[ModelSpec]:
    _ensure_loaded()
    return [s for s in _REGISTRY.values() if task is None or s.task == task]
