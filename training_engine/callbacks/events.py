"""Append-only JSONL event stream: the durable log a UI can tail or replay."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .base import Callback


class JsonlEventWriter(Callback):
    def __init__(self, path: str | Path, progress_interval_s: float = 0.5):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.progress_interval_s = progress_interval_s
        self._last_progress = 0.0

    def write(self, type_: str, **payload: Any) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps({"type": type_, "ts": time.time(), **payload}) + "\n")

    def on_train_start(self, info): self.write("start", **info)

    def on_batch_end(self, progress):
        now = time.monotonic()
        if now - self._last_progress >= self.progress_interval_s or progress["step"] == progress["steps"]:
            self._last_progress = now
            self.write("progress", **progress)

    def on_epoch_end(self, record): self.write("epoch", **record)
    def on_log(self, level, message): self.write("log", level=level, message=message)
    def on_train_end(self, summary): self.write("end", **summary)
