"""Checks that a folder is a YOLO detection dataset the platform can import and train on, and
optionally repairs what can be repaired without guessing.

The standard (docs/chuan-dataset-detection.md):

    <root>/data.yaml                       names: {0: ..., 1: ...}; train/val/test relative; no absolute path
    <root>/images/{train,val,test}/x.jpg
    <root>/labels/{train,val,test}/x.txt   one line per box: class cx cy w h, normalised to 0..1
                                           (an image without a label file, or with an empty one, is a
                                           background image)

Checked: data.yaml, unreadable images, labels without an image, lines that do not parse, class ids
outside names, boxes outside the image, boxes with no area, the same box written twice, and the
same image content in two splits (train/test leakage) or twice in one split.

    python scripts/check_yolo_dataset.py storage/imports/detection/safety-unified
    python scripts/check_yolo_dataset.py <root> --fix      # rewrite what is safe to rewrite

--fix does: clip boxes that poke out of the image, drop lines that cannot be used (bad class,
no area, unparsable, exact repeats), delete label files that have no image, make data.yaml
portable, and for an image that sits in two splits keep the copy in test > val > train. It never
moves, re-encodes or deletes an image that is unique. A report is written to <root>/check.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
KEEP_ORDER = {"test": 0, "val": 1, "train": 2}   # a leaked image stays in the split that is judged
EPS = 1e-6


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def check_labels(text: str, n_classes: int) -> tuple[list[str], Counter]:
    """Returns the usable lines (clipped to the image) and a count of what was wrong."""
    out, bad, seen = [], Counter(), set()
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        try:
            cls = int(float(f[0]))
            cx, cy, w, h = map(float, f[1:5])
            if len(f) != 5:
                raise ValueError
        except (ValueError, IndexError):
            bad["unparsable line"] += 1
            continue
        if not 0 <= cls < n_classes:
            bad["class id outside names"] += 1
            continue
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if min(x1, y1) < -EPS or max(x2, y2) > 1 + EPS:
            bad["box outside image (clipped)"] += 1
            x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x2 - x1 <= EPS or y2 - y1 <= EPS:
            bad["box with no area"] += 1
            continue
        key = (cls, round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5))
        if key in seen:
            bad["repeated box"] += 1
            continue
        seen.add(key)
        out.append(f"{cls} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    return out, bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--no-decode", action="store_true", help="skip decoding every image (faster)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    problems: Counter = Counter()
    notes: list[str] = []

    # data.yaml
    yml = root / "data.yaml"
    data = yaml.safe_load(yml.read_text()) if yml.is_file() else None
    if not data or not data.get("names"):
        raise SystemExit(f"{yml}: missing, or has no 'names'")
    names = data["names"]
    names = [str(names[k]) for k in sorted(names)] if isinstance(names, dict) else [str(n) for n in names]
    if data.get("path") and Path(str(data["path"])).is_absolute():
        problems["data.yaml has an absolute path"] += 1
    splits = [s for s in SPLITS if (root / "images" / s).is_dir()]
    if "train" not in splits or "val" not in splits:
        raise SystemExit(f"{root}: needs images/train and images/val (found: {splits})")

    images: dict[str, list[Path]] = {s: sorted(p for p in (root / "images" / s).iterdir() if p.suffix.lower() in IMG_EXT)
                                     for s in splits}
    # labels without an image
    for s in splits:
        stems = {p.stem for p in images[s]}
        ldir = root / "labels" / s
        for lab in sorted(ldir.glob("*.txt")) if ldir.is_dir() else []:
            if lab.stem not in stems:
                problems["label file without image"] += 1
                if args.fix:
                    lab.unlink()

    # image content: readable, and the same bytes in more than one place
    everything = [(s, p) for s in splits for p in images[s]]
    with ThreadPoolExecutor(8) as pool:
        hashes = list(pool.map(lambda sp: md5(sp[1]), everything))
    if not args.no_decode:
        from PIL import Image

        def broken(sp):
            try:
                with Image.open(sp[1]) as im:
                    im.load()
                return None
            except Exception as exc:  # noqa: BLE001 - any decoder error makes the image unusable
                return f"{sp[1].relative_to(root)}: {type(exc).__name__}"
        with ThreadPoolExecutor(8) as pool:
            for msg in pool.map(broken, everything):
                if msg:
                    problems["unreadable image"] += 1
                    notes.append(msg)
    by_hash: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for (s, p), h in zip(everything, hashes):
        by_hash[h].append((s, p))
    removed: set[Path] = set()
    for group in by_hash.values():
        if len(group) < 2:
            continue
        group.sort(key=lambda sp: (KEEP_ORDER[sp[0]], sp[1].name))
        kinds = {s for s, _ in group}
        problems["same image in two splits (leak)" if len(kinds) > 1 else "same image twice in one split"] += len(group) - 1
        if len(notes) < 40:
            notes.append("duplicate: " + " = ".join(str(p.relative_to(root)) for _, p in group))
        if args.fix:
            for s, p in group[1:]:
                p.unlink()
                (root / "labels" / s / (p.stem + ".txt")).unlink(missing_ok=True)
                removed.add(p)

    # label lines
    boxes: Counter = Counter()
    per_split = {}
    for s in splits:
        kept = [p for p in images[s] if p not in removed]
        background = 0
        for p in kept:
            lab = root / "labels" / s / (p.stem + ".txt")
            text = lab.read_text() if lab.is_file() else ""
            lines, bad = check_labels(text, len(names))
            problems.update(bad)
            background += not lines
            for ln in lines:
                boxes[(s, names[int(ln.split()[0])])] += 1
            new = "".join(l + "\n" for l in lines)
            if args.fix and bad and new != text:
                lab.write_text(new)
        per_split[s] = {"images": len(kept), "background": background,
                        "boxes": {n: boxes[(s, n)] for n in names}}

    if args.fix:
        head = yml.read_text().splitlines()[0] if yml.read_text().startswith("#") else None
        clean = {k: f"images/{k}" for k in splits} | {"names": dict(enumerate(names))}
        yml.write_text((head + "\n" if head else "") + yaml.safe_dump(clean, sort_keys=False, allow_unicode=True))
        for c in (root / "labels").glob("*.cache"):
            c.unlink()

    report = {"root": str(root), "classes": names, "splits": per_split, "problems": dict(problems),
              "fixed": bool(args.fix), "notes": notes}
    (root / "check.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for s, v in per_split.items():
        print(f"{s:5s} {v['images']:6d} images, {v['background']:5d} background | " + ", ".join(f"{n} {c}" for n, c in v["boxes"].items()))
    if problems:
        print(("fixed:" if args.fix else "problems:"))
        for k, v in problems.most_common():
            print(f"  {v:6d}  {k}")
    else:
        print("no problems: the dataset meets the standard")
    raise SystemExit(0 if args.fix or not problems else 1)


if __name__ == "__main__":
    main()
