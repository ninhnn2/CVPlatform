"""AI model providers for automatic labelling.

    from ai_providers import create_provider, list_providers
    p = create_provider("yolo11"); p.load_model("yolo11n.pt"); p.predict([image])

A new model family is added by subclassing BaseDetectionProvider and calling register_provider;
put the module's name in CNN_PLATFORM_PROVIDER_PLUGINS and both the API and the workers load it.
"""
from __future__ import annotations

from .base import BaseDetectionProvider, Detection, ProviderError, ProviderInfo
from .hf_provider import GroundingDINOProvider, OWLProvider
from .torchvision_provider import FasterRCNNProvider
from .ultralytics_provider import RTDETRProvider, TrainedProvider, YOLO11Provider, YOLO26Provider, YOLOv8Provider

_PROVIDERS: dict[str, type[BaseDetectionProvider]] = {}


def register_provider(cls: type[BaseDetectionProvider]) -> None:
    _PROVIDERS[cls.info.key] = cls


for _cls in (YOLO26Provider, YOLO11Provider, YOLOv8Provider, RTDETRProvider, FasterRCNNProvider, GroundingDINOProvider,
             OWLProvider, TrainedProvider):
    register_provider(_cls)


def load_plugins() -> None:
    """Imports the modules named in CNN_PLATFORM_PROVIDER_PLUGINS (comma separated). A plugin module
    defines a BaseDetectionProvider subclass and calls register_provider on it - nothing here changes."""
    import importlib
    import os
    for name in filter(None, (m.strip() for m in os.environ.get("CNN_PLATFORM_PROVIDER_PLUGINS", "").split(","))):
        importlib.import_module(name)


def list_providers() -> list[ProviderInfo]:
    load_plugins()
    return [cls.describe() for cls in _PROVIDERS.values()]


def create_provider(key: str) -> BaseDetectionProvider:
    load_plugins()
    if key not in _PROVIDERS:
        raise ProviderError(f"unknown model provider '{key}'; available: {sorted(_PROVIDERS)}")
    info = _PROVIDERS[key].describe()
    if not info.available:
        raise ProviderError(f"{info.display_name} is not available: {info.unavailable_reason}")
    return _PROVIDERS[key]()


__all__ = ["BaseDetectionProvider", "Detection", "ProviderError", "ProviderInfo", "create_provider",
           "list_providers", "register_provider"]
