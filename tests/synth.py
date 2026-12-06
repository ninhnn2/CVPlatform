"""Synthetic image-classification data for tests: three shape classes on noisy backgrounds."""
from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("circle", "square", "stripes")


def _image(cls: str, rng: np.random.Generator, size: int) -> np.ndarray:
    img = rng.integers(0, 90, (size, size, 3), dtype=np.uint8)
    color = tuple(int(c) for c in rng.integers(140, 255, 3))
    c = size // 2 + int(rng.integers(-size // 8, size // 8 + 1))
    r = int(rng.integers(size // 5, size // 3))
    if cls == "circle":
        cv2.circle(img, (c, c), r, color, -1)
    elif cls == "square":
        cv2.rectangle(img, (c - r, c - r), (c + r, c + r), color, -1)
    else:
        for x in range(int(rng.integers(0, 4)), size, 6):
            cv2.line(img, (x, 0), (x, size - 1), color, 2)
    return img


def make_class_dirs(root: Path, per_class: int = 40, size: int = 48, seed: int = 0) -> Path:
    """root/<class>/<n>.png"""
    rng = np.random.default_rng(seed)
    for cls in CLASSES:
        d = root / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            cv2.imwrite(str(d / f"{i:04d}.png"), _image(cls, rng, size))
    return root


def make_zip(root: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, "w") as z:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(root.parent))
    return zip_path


def make_manifest(root: Path, out: Path, seed: int = 0):
    """70/15/15 stratified manifest written straight from a class-dir tree."""
    from training_engine.datasets import Manifest

    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    for idx, cls in enumerate(CLASSES):
        files = sorted(p.relative_to(root).as_posix() for p in (root / cls).iterdir())
        rng.shuffle(files)
        n = len(files)
        a, b = int(n * 0.7), int(n * 0.85)
        splits["train"] += [[f, idx] for f in files[:a]]
        splits["val"] += [[f, idx] for f in files[a:b]]
        splits["test"] += [[f, idx] for f in files[b:]]
    m = Manifest(root=str(root), task="classification", format="class_dirs", classes=list(CLASSES), splits=splits)
    m.save(out)
    return out
