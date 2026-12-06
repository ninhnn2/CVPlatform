"""Puts the downloaded detection datasets (scripts/fetch_detection_datasets.sh, extracted under
storage/imports/detection) into Ultralytics-YOLO layout: images/<split>, labels/<split>, data.yaml.

Images are hard-linked, never copied or changed. Labels are "class cx cy w h", normalised.

    python scripts/prepare_detection_datasets.py [--root storage/imports/detection]
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from PIL import Image


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.link(src, dst)


def write_yaml(root: Path, names: list[str], splits: dict[str, str], note: str) -> None:
    lines = [f"# {note}", f"path: {root.resolve()}"] + [f"{k}: {v}" for k, v in splits.items()]
    lines += ["names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
    (root / "data.yaml").write_text("\n".join(lines) + "\n")


def yolo_line(cls: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str | None:
    x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
    y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def hardhat(root: Path) -> None:
    """Roboflow COCO export (hardhat / no-hardhat) -> YOLO."""
    src, dst = root / "hardhat-workers", root / "hardhat-yolo"
    names = ["hardhat", "no-hardhat"]
    stats = Counter()
    for split, out in (("train", "train"), ("valid", "val"), ("test", "test")):
        coco = json.loads((src / split / "_annotations.coco.json").read_text())
        cat = {c["id"]: names.index(c["name"]) for c in coco["categories"] if c["name"] in names}
        boxes: dict[int, list[str]] = {}
        for a in coco["annotations"]:
            if a["category_id"] in cat:
                boxes.setdefault(a["image_id"], []).append(a)
        for im in coco["images"]:
            f = src / split / im["file_name"]
            if not f.is_file():
                stats["missing"] += 1
                continue
            rows = []
            for a in boxes.get(im["id"], []):
                x, y, w, h = a["bbox"]
                line = yolo_line(cat[a["category_id"]], x, y, x + w, y + h, im["width"], im["height"])
                if line:
                    rows.append(line)
                    stats[names[cat[a["category_id"]]]] += 1
            link(f, dst / "images" / out / f.name)
            label = dst / "labels" / out / (f.stem + ".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(rows))
            stats[f"images_{out}"] += 1
    write_yaml(dst, names, {"train": "images/train", "val": "images/val", "test": "images/test"},
               "Hard Hat Workers (Roboflow Universe, via huggingface.co/datasets/keremberke/hard-hat-detection)")
    print("hardhat-yolo", dict(stats))


def expdate(root: Path) -> None:
    """ExpirationDate Products-Real (+ Products-Synth as extra training data) -> YOLO.
    Classes: date (the printed date), due ("EXP", "best before" marker), prod (production marker), code (lot code).
    The evaluation set's 'exp' boxes are dates, so they map to 'date'. Transcriptions are kept in transcriptions.jsonl."""
    names = ["date", "due", "prod", "code"]
    dst = root / "expdate-yolo"
    stats = Counter()
    texts = []
    sources = [("Products-Real/train", "train", "real_"), ("Products-Real/evaluation", "val", "eval_"),
               ("Products-Synth", "train", "synth_")]
    for sub, split, prefix in sources:
        ann = json.loads((root / sub / "annotations.json").read_text())
        for fname, rec in ann.items():
            f = root / sub / "images" / fname
            if not f.is_file():
                stats["missing"] += 1
                continue
            w, h = rec.get("width"), rec.get("height")
            if not w or not h:
                with Image.open(f) as im:
                    w, h = im.size
            rows = []
            for a in rec.get("ann", []):
                cls = "date" if a["cls"] == "exp" else a["cls"]
                if cls not in names:
                    continue
                line = yolo_line(names.index(cls), *a["bbox"], w, h)
                if line:
                    rows.append(line)
                    stats[cls] += 1
                    if a.get("transcription"):
                        texts.append({"image": prefix + fname, "split": split, "class": cls, "bbox": a["bbox"],
                                      "text": a["transcription"]})
            name = prefix + fname
            link(f, dst / "images" / split / name)
            label = dst / "labels" / split / (Path(name).stem + ".txt")
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("\n".join(rows))
            stats[f"images_{split}"] += 1
    (dst / "transcriptions.jsonl").write_text("\n".join(json.dumps(t) for t in texts) + "\n")
    write_yaml(dst, names, {"train": "images/train", "val": "images/val"},
               "ExpirationDate (Seker & Ahn 2022, huggingface.co/datasets/dimun/ExpirationDate): real + synthetic train, real val")
    print("expdate-yolo", dict(stats), "transcriptions", len(texts))


def fpi_det(root: Path) -> None:
    d = root / "fpi-det"
    write_yaml(d, ["phone", "head"], {"train": "train/images", "val": "val/images", "test": "test/images"},
               "FPI-Det (github.com/KvCgRv/FPI-Det, MIT): surveillance-view phone use")
    print("fpi-det data.yaml written")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="storage/imports/detection")
    root = Path(p.parse_args().root)
    hardhat(root)
    expdate(root)
    fpi_det(root)
    for name in ("dfire_yolo", "construction-ppe"):   # already YOLO; make the yaml path absolute for Ultralytics
        y = root / name / "data.yaml"
        text = "\n".join(l for l in y.read_text().splitlines() if not l.startswith(("path:", "download:")))
        y.write_text(f"path: {(root / name).resolve()}\n{text}\n")
        print(name, "data.yaml path set")


if __name__ == "__main__":
    main()
