"""Dataset manifest: an immutable description of one dataset version.

The manifest lists files relative to ``root`` and assigns each to a split, so the
original images are never copied or modified.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

SPLITS = ("train", "val", "test")


@dataclass
class Manifest:
    root: str
    task: str
    format: str
    classes: list[str]
    splits: dict[str, list[list[Any]]]  # split -> [[relative_path, class_index | None], ...]
    meta: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.__dict__))

    @classmethod
    def load(cls, path: str | Path) -> "Manifest":
        data = json.loads(Path(path).read_text())
        for s in SPLITS:
            data["splits"].setdefault(s, [])
        return cls(**data)

    def counts(self) -> dict[str, int]:
        return {s: len(self.splits.get(s, [])) for s in SPLITS}

    def items(self, split: str) -> list[tuple[str, Optional[int]]]:
        return [(p, l) for p, l in self.splits.get(split, [])]
