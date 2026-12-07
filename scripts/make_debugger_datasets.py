"""Classification datasets with a known answer, for testing the Model Debugger.

Each dataset is built so that the Debugger *should* show one specific thing; if it does not,
either the model did not behave as planned or the Debugger is wrong. Images are hard-linked
from the sources where unchanged, so the copies cost almost no disk space.

    imagenette            Imagenette (10 easy ImageNet classes) as-is: a healthy baseline
    imagenette-noisy50    train labels from Imagenette's official 50 % noisy labels, val clean:
                          the model memorises the noise -> overfitting in Training diagnostics
    imagenette-shortcut   a magenta square in the bottom-right corner of every *train* image of
                          one class; in *test* the square is stamped on every image of the other
                          classes ("traps"): Grad-CAM should light up the square and the traps
                          should be predicted as that class. val stays clean.
    hardhat-crops         head crops from Hard Hat Workers (YOLO labels), hardhat : no_hardhat
                          = 6 : 1 in every split -> the class-imbalance finding (threshold 5 : 1,
                          counted after the platform drops duplicate images; 5 : 1 fell just short)

Run inside the worker container (needs Pillow and numpy):

    docker compose run --rm --no-deps -v ./scripts:/app/scripts:ro worker \\
      python scripts/make_debugger_datasets.py \\
      --imagenette storage/downloads/imagenette/imagenette2-160 \\
      --hardhat storage/imports/detection/hardhat-yolo \\
      --out storage/imports/classification

Imagenette: https://github.com/fastai/imagenette (Apache-2.0; the images are from ImageNet,
whose terms allow non-commercial research use).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

IMAGENETTE_CLASSES = {
    "n01440764": "tench", "n02102040": "english_springer", "n02979186": "cassette_player",
    "n03000684": "chain_saw", "n03028079": "church", "n03394916": "french_horn",
    "n03417042": "garbage_truck", "n03425413": "gas_pump", "n03445777": "golf_ball",
    "n03888257": "parachute",
}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:          # different file system
        shutil.copy2(src, dst)


def fresh(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def imagenette_items(root: Path, split: str) -> list[tuple[Path, str]]:
    return sorted((p, p.parent.name) for p in (root / split).glob("n*/*") if p.suffix.lower() in IMAGE_EXT)


def build_imagenette(root: Path, out: Path) -> dict:
    out = fresh(out / "imagenette")
    counts: dict[str, Counter] = {}
    for split in ("train", "val"):
        counts[split] = Counter()
        for p, wnid in imagenette_items(root, split):
            name = IMAGENETTE_CLASSES[wnid]
            link(p, out / split / name / p.name)
            counts[split][name] += 1
    return {k: dict(v) for k, v in counts.items()}


def build_noisy(root: Path, out: Path, level: int) -> dict:
    out = fresh(out / f"imagenette-noisy{level}")
    flipped, total = 0, 0
    with open(root / "noisy_imagenette.csv", newline="") as f:
        for row in csv.DictReader(f):
            src = root / row["path"]
            split = "val" if row["is_valid"] == "True" else "train"
            true_wnid = src.parent.name
            wnid = row[f"noisy_labels_{level}"] if split == "train" else true_wnid
            link(src, out / split / IMAGENETTE_CLASSES[wnid] / src.name)
            if split == "train":
                total += 1
                flipped += wnid != true_wnid
    return {"train_images": total, "train_labels_changed": flipped, "changed_fraction": round(flipped / total, 4)}


def stamp(src: Path, dst: Path, frac: float) -> None:
    """Magenta square in the bottom-right corner, side = frac x the shorter image side."""
    im = Image.open(src).convert("RGB")
    s = max(8, round(min(im.size) * frac))
    w, h = im.size
    ImageDraw.Draw(im).rectangle([w - s, h - s, w - 1, h - 1], fill=(255, 0, 255))
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)


def build_shortcut(root: Path, out: Path, cls: str, frac: float, seed: int) -> dict:
    out = fresh(out / "imagenette-shortcut")
    stats = Counter()
    for p, wnid in imagenette_items(root, "train"):
        name = IMAGENETTE_CLASSES[wnid]
        if name == cls:
            stamp(p, out / "train" / name / p.name, frac)
            stats["train_stamped"] += 1
        else:
            link(p, out / "train" / name / p.name)
        stats["train"] += 1
    by_class = defaultdict(list)
    for p, wnid in imagenette_items(root, "val"):
        by_class[IMAGENETTE_CLASSES[wnid]].append(p)
    rng = random.Random(seed)
    for name, paths in sorted(by_class.items()):
        rng.shuffle(paths)
        half = len(paths) // 2
        for p in paths[:half]:
            link(p, out / "val" / name / p.name)
            stats["val"] += 1
        for p in paths[half:]:
            if name == cls:
                link(p, out / "test" / name / p.name)
            else:
                stamp(p, out / "test" / name / p.name, frac)
                stats["test_traps"] += 1
            stats["test"] += 1
    return {"shortcut_class": cls, "patch_fraction_of_short_side": frac, **stats}


def build_hardhat_crops(root: Path, out: Path, ratio: int, caps: dict[str, int], min_side: int,
                        pad: float, seed: int) -> dict:
    """Crops of the YOLO boxes (0 = hardhat, 1 = no-hardhat), with `pad` context on each side."""
    out = fresh(out / "hardhat-crops")
    names = {0: "hardhat", 1: "no_hardhat"}
    rng = random.Random(seed)
    result = {}
    for split in ("train", "val", "test"):
        boxes = {0: [], 1: []}
        for lab in sorted((root / "labels" / split).glob("*.txt")):
            img = next((root / "images" / split / (lab.stem + e) for e in (".jpg", ".jpeg", ".png")
                        if (root / "images" / split / (lab.stem + e)).exists()), None)
            if img is None:
                continue
            for i, line in enumerate(lab.read_text().split("\n")):
                parts = line.split()
                if len(parts) == 5 and int(parts[0]) in boxes:
                    boxes[int(parts[0])].append((img, i, *map(float, parts[1:])))
        n_no = min(caps[split] // (ratio + 1), len(boxes[1]))
        want = {1: n_no, 0: min(n_no * ratio, len(boxes[0]))}
        counts = Counter()
        for c in (0, 1):
            rng.shuffle(boxes[c])
            for img, i, cx, cy, bw, bh in boxes[c]:
                if counts[c] >= want[c]:
                    break
                with Image.open(img) as im:
                    W, H = im.size
                    w, h = bw * W, bh * H
                    if min(w, h) < min_side:
                        continue
                    x0, y0 = max(0, cx * W - w / 2 - pad * w), max(0, cy * H - h / 2 - pad * h)
                    x1, y1 = min(W, cx * W + w / 2 + pad * w), min(H, cy * H + h / 2 + pad * h)
                    crop = im.convert("RGB").crop((round(x0), round(y0), round(x1), round(y1)))
                dst = out / split / names[c] / f"{img.stem}_{i}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                crop.save(dst, quality=95)
                counts[c] += 1
        result[split] = {names[c]: counts[c] for c in (0, 1)}
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imagenette", required=True, help="extracted imagenette2-160 (or -320) folder")
    p.add_argument("--hardhat", help="Hard Hat Workers in YOLO layout (images/<split>, labels/<split>)")
    p.add_argument("--out", required=True)
    p.add_argument("--noise", type=int, default=50, choices=[1, 5, 25, 50])
    p.add_argument("--shortcut-class", default="garbage_truck", choices=sorted(IMAGENETTE_CLASSES.values()))
    p.add_argument("--patch", type=float, default=0.15, help="patch side as a fraction of the shorter image side")
    p.add_argument("--hardhat-ratio", type=int, default=6, help="hardhat : no_hardhat in every split")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    root, out = Path(a.imagenette), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "imagenette": build_imagenette(root, out),
        f"imagenette-noisy{a.noise}": build_noisy(root, out, a.noise),
        "imagenette-shortcut": build_shortcut(root, out, a.shortcut_class, a.patch, a.seed),
    }
    if a.hardhat:
        report["hardhat-crops"] = build_hardhat_crops(
            Path(a.hardhat), out, ratio=a.hardhat_ratio, caps={"train": 4800, "val": 900, "test": 900},
            min_side=24, pad=0.25, seed=a.seed)
    (out / "debugger_datasets.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
