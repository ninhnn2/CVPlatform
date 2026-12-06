"""Writes a small public dataset as class folders, ready for "Import local directory".

    python scripts/make_demo_dataset.py --out storage/imports/cifar10-mini --per-class 600

Source: CIFAR-10 (downloaded by torchvision on first use, ~170 MB).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from torchvision.datasets import CIFAR10


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--per-class", type=int, default=600)
    p.add_argument("--cache", default="storage/cache")
    a = p.parse_args()
    ds = CIFAR10(a.cache, train=True, download=True)
    out, seen = Path(a.out), Counter()
    for i, (img, label) in enumerate(ds):
        if seen[label] >= a.per_class:
            if len(seen) == 10 and min(seen.values()) >= a.per_class:
                break
            continue
        d = out / ds.classes[label]
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / f"{i:05d}.png")
        seen[label] += 1
    print(f"wrote {sum(seen.values())} images in {len(seen)} classes to {out}")


if __name__ == "__main__":
    main()
