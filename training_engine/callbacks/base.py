"""Callback interface: how a trainer reports progress without knowing who listens."""
from __future__ import annotations

from typing import Any


class Callback:
    def on_train_start(self, info: dict[str, Any]) -> None: ...
    def on_batch_end(self, progress: dict[str, Any]) -> None: ...
    def on_epoch_end(self, record: dict[str, Any]) -> None: ...
    def on_log(self, level: str, message: str) -> None: ...
    def on_train_end(self, summary: dict[str, Any]) -> None: ...


class CallbackList(Callback):
    def __init__(self, callbacks: list[Callback] | None = None):
        self.callbacks = list(callbacks or [])

    def _each(self, method: str, *args: Any) -> None:
        for cb in self.callbacks:
            getattr(cb, method)(*args)

    def on_train_start(self, info): self._each("on_train_start", info)
    def on_batch_end(self, progress): self._each("on_batch_end", progress)
    def on_epoch_end(self, record): self._each("on_epoch_end", record)
    def on_log(self, level, message): self._each("on_log", level, message)
    def on_train_end(self, summary): self._each("on_train_end", summary)
