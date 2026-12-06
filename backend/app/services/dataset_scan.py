"""Dataset inspection: format detection, indexing, integrity checks, statistics, splitting.

Read-only with respect to the dataset: everything derived is written elsewhere.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import yaml
from PIL import Image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                 "validation": "val", "test": "test", "testing": "test"}


class DatasetError(ValueError):
    pass


def _images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT)


def _subdirs(d: Path) -> list[Path]:
    return sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith("."))


def unwrap_single_dir(root: Path) -> Path:
    """ZIPs usually wrap everything in one folder; descend through such wrappers."""
    while True:
        entries = [p for p in root.iterdir() if not p.name.startswith((".", "__MACOSX"))]
        if len(entries) == 1 and entries[0].is_dir():
            root = entries[0]
        else:
            return root


def _coco_files(root: Path) -> list[Path]:
    found = []
    for p in sorted(root.rglob("*.json")):
        try:
            if p.stat().st_size > 512 * 2 ** 20:
                continue
            with p.open() as f:
                head = f.read(4096)
            if '"images"' in head or '"annotations"' in head or '"categories"' in head or p.stat().st_size > 4096:
                data = json.loads(p.read_text())
                if isinstance(data, dict) and {"images", "annotations", "categories"} <= set(data):
                    found.append(p)
        except (OSError, ValueError):
            continue
    return found


def detect_format(root: Path) -> tuple[str, str]:
    """Returns (format, task)."""
    if _coco_files(root):
        return "coco", "detection"
    names = {p.name.lower() for p in root.iterdir()}
    has_labels = any(p.is_dir() and p.name == "labels" for p in root.rglob("labels"))
    if has_labels and (any(n.endswith((".yaml", ".yml")) for n in names) or "images" in names
                       or any((d / "images").is_dir() for d in _subdirs(root))):
        return "yolo", "detection"
    subs = _subdirs(root)
    split_dirs = [d for d in subs if d.name.lower() in SPLIT_ALIASES]
    if split_dirs and len(split_dirs) == len(subs) and all(_subdirs(d) for d in split_dirs):
        return "imagefolder", "classification"
    if subs and any(_images(d) for d in subs):
        return "class_dirs", "classification"
    if any(p.is_file() and p.suffix.lower() in IMAGE_EXT for p in root.iterdir()):
        return "images", "unlabeled"   # a plain folder of images: nothing to train on yet, but it can be labelled
    raise DatasetError("unrecognised dataset layout: expected class folders, train/val/test folders of class "
                       "folders (ImageFolder), a COCO JSON file, a YOLO images/labels tree, or a folder of images")


# ---- indexing --------------------------------------------------------------

def _index_classification(root: Path, fmt: str) -> tuple[list[str], list[dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    if fmt == "imagefolder":
        classes = sorted({c.name for s in _subdirs(root) for c in _subdirs(s)})
        for s in _subdirs(root):
            for c in _subdirs(s):
                for img in _images(c):
                    items.append({"path": img.relative_to(root).as_posix(), "label": classes.index(c.name),
                                  "split": SPLIT_ALIASES[s.name.lower()]})
    else:
        class_dirs = [d for d in _subdirs(root) if _images(d)]
        classes = [d.name for d in class_dirs]
        for i, c in enumerate(class_dirs):
            for img in _images(c):
                items.append({"path": img.relative_to(root).as_posix(), "label": i, "split": None})
    return classes, items


def _split_from_name(name: str) -> Optional[str]:
    for token in re.split(r"[^a-z]+", name.lower()):
        if token in SPLIT_ALIASES:
            return SPLIT_ALIASES[token]
    return None


def _index_coco(root: Path) -> tuple[list[str], list[dict[str, Any]]]:
    by_name: dict[str, list[Path]] = defaultdict(list)
    for img in _images(root):
        by_name[img.name].append(img)
    classes: list[str] = []
    items: list[dict[str, Any]] = []
    for jf in _coco_files(root):
        data = json.loads(jf.read_text())
        cat_index = {}
        for cat in data["categories"]:
            if cat["name"] not in classes:
                classes.append(cat["name"])
            cat_index[cat["id"]] = classes.index(cat["name"])
        boxes: dict[Any, list[list[float]]] = defaultdict(list)
        for ann in data["annotations"]:
            if "bbox" in ann and ann.get("category_id") in cat_index:
                boxes[ann["image_id"]].append([*map(float, ann["bbox"]), cat_index[ann["category_id"]]])
        split = _split_from_name(jf.stem)
        for im in data["images"]:
            fname = str(im["file_name"])
            path = None
            for cand in (jf.parent / fname, root / fname, root / "images" / fname):
                if cand.is_file():
                    path = cand
                    break
            if path is None:
                matches = by_name.get(Path(fname).name, [])
                path = matches[0] if matches else None
            if path is None:
                continue  # counted later as missing
            items.append({"path": path.resolve().relative_to(root.resolve()).as_posix(), "label": None,
                          "split": split, "boxes": boxes.get(im["id"], [])})  # boxes: x, y, w, h (pixels), class
    return classes, items


def _index_yolo(root: Path) -> tuple[list[str], list[dict[str, Any]]]:
    classes: list[str] = []
    for y in sorted(list(root.glob("*.yaml")) + list(root.glob("*.yml"))):
        try:
            names = (yaml.safe_load(y.read_text()) or {}).get("names")
        except yaml.YAMLError:
            continue
        if isinstance(names, dict):
            classes = [str(names[k]) for k in sorted(names)]
        elif isinstance(names, list):
            classes = [str(n) for n in names]
        if classes:
            break
    if not classes and (root / "classes.txt").is_file():
        classes = [l.strip() for l in (root / "classes.txt").read_text().splitlines() if l.strip()]
    items: list[dict[str, Any]] = []
    max_cls = -1
    for img in _images(root):
        rel = img.relative_to(root)
        parts = list(rel.parts)
        if "images" not in parts:
            continue
        i = len(parts) - 1 - parts[::-1].index("images")
        label_file = root.joinpath(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        boxes = []
        if label_file.is_file():
            for line in label_file.read_text().splitlines():
                f = line.split()
                if len(f) >= 5:
                    try:
                        cls, cx, cy, w, h = int(float(f[0])), *map(float, f[1:5])
                    except ValueError:
                        continue
                    boxes.append([cx, cy, w, h, cls])  # normalised centre format
                    max_cls = max(max_cls, cls)
        split = next((SPLIT_ALIASES[p.lower()] for p in parts[:-1] if p.lower() in SPLIT_ALIASES), None)
        items.append({"path": rel.as_posix(), "label": None, "split": split, "boxes": boxes, "boxes_norm": True})
    if len(classes) <= max_cls:
        classes += [f"class_{i}" for i in range(len(classes), max_cls + 1)]
    return classes, items


def _inspect(root: Path, item: dict[str, Any]) -> None:
    """Adds size, hash and integrity to an index item."""
    path = root / item["path"]
    try:
        data = path.read_bytes()
        item["bytes"] = len(data)
        item["md5"] = hashlib.md5(data).hexdigest()
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:  # verify() does not decode pixel data; load() does
            im.load()
            item["width"], item["height"] = im.size
        item["ok"] = True
    except Exception as exc:
        item["ok"] = False
        item["error"] = f"{type(exc).__name__}: {exc}"[:200]


def build_index(root: Path) -> dict[str, Any]:
    fmt, task = detect_format(root)
    if fmt in ("imagefolder", "class_dirs"):
        classes, items = _index_classification(root, fmt)
    elif fmt == "images":
        classes, items = [], [{"path": p.relative_to(root).as_posix(), "label": None, "split": None} for p in _images(root)]
    elif fmt == "coco":
        classes, items = _index_coco(root)
    else:
        classes, items = _index_yolo(root)
    if not items:
        raise DatasetError("no images found in the dataset")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda it: _inspect(root, it), items))
    seen: dict[str, str] = {}
    for it in items:
        if it.get("md5"):
            if it["md5"] in seen:
                it["duplicate_of"] = seen[it["md5"]]
            else:
                seen[it["md5"]] = it["path"]
    return {"format": fmt, "task": task, "classes": classes, "items": items}


def summarize(index: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns (stats, validation)."""
    items, classes = index["items"], index["classes"]
    ok = [it for it in items if it["ok"]]
    widths = [it["width"] for it in ok]
    heights = [it["height"] for it in ok]
    if index["task"] == "classification":
        per_class = Counter(it["label"] for it in items)
        class_counts = [{"class": c, "count": per_class.get(i, 0)} for i, c in enumerate(classes)]
    else:
        per_class = Counter(int(b[4]) for it in items for b in it.get("boxes", []))
        class_counts = [{"class": c, "count": per_class.get(i, 0)} for i, c in enumerate(classes)]
    stats = {
        "num_images": len(items), "num_classes": len(classes), "class_counts": class_counts,
        "count_unit": "images" if index["task"] == "classification" else "boxes",
        "total_bytes": sum(it.get("bytes", 0) for it in items),
        "width": {"min": min(widths), "max": max(widths), "mean": round(sum(widths) / len(widths), 1)} if widths else None,
        "height": {"min": min(heights), "max": max(heights), "mean": round(sum(heights) / len(heights), 1)} if heights else None,
        "extensions": dict(Counter(Path(it["path"]).suffix.lower() for it in items)),
        "predefined_splits": dict(Counter(it["split"] for it in items if it.get("split"))),
    }
    if index["task"] == "detection":
        stats["num_boxes"] = sum(len(it.get("boxes", [])) for it in items)
        stats["images_without_boxes"] = sum(1 for it in items if not it.get("boxes"))
    corrupt = [{"path": it["path"], "error": it.get("error", "")} for it in items if not it["ok"]]
    dups = [{"path": it["path"], "duplicate_of": it["duplicate_of"]} for it in items if it.get("duplicate_of")]
    counts = [c["count"] for c in class_counts if c["count"]]
    warnings = []
    if corrupt:
        warnings.append(f"{len(corrupt)} corrupted image(s) - excluded from every version")
    if dups:
        warnings.append(f"{len(dups)} duplicate image(s) (identical bytes)")
    if index["task"] == "classification" and counts and max(counts) > 5 * min(counts):
        warnings.append(f"class imbalance: largest class has {max(counts)} images, smallest {min(counts)}")
    empty = [c["class"] for c in class_counts if c["count"] == 0]
    if empty:
        warnings.append(f"classes with no samples: {', '.join(empty[:10])}")
    validation = {"num_corrupt": len(corrupt), "corrupt": corrupt[:200], "num_duplicates": len(dups),
                  "duplicates": dups[:200], "warnings": warnings}
    return stats, validation


def make_splits(index: dict[str, Any], train: float, val: float, test: float, seed: int,
                use_predefined: bool, drop_duplicates: bool) -> dict[str, list[list[Any]]]:
    """Stratified (per class) split of the usable items. Corrupt images are always left out."""
    items = [it for it in index["items"] if it["ok"] and not (drop_duplicates and it.get("duplicate_of"))]
    splits: dict[str, list[list[Any]]] = {"train": [], "val": [], "test": []}
    if use_predefined:
        if not any(it.get("split") for it in items):
            raise DatasetError("this dataset has no predefined splits")
        for it in items:
            splits[it.get("split") or "train"].append([it["path"], it["label"]])
        return splits
    if abs(train + val + test - 1.0) > 1e-6:
        raise DatasetError("split ratios must sum to 1")
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        groups[it["label"]].append(it)
    rng = random.Random(seed)
    for label in sorted(groups, key=lambda k: (k is None, k)):
        g = sorted(groups[label], key=lambda it: it["path"])
        rng.shuffle(g)
        n = len(g)
        n_val, n_test = round(n * val), round(n * test)
        if val > 0 and n_val == 0 and n >= 3:
            n_val = 1
        if test > 0 and n_test == 0 and n >= 3:
            n_test = 1
        n_train = max(n - n_val - n_test, 0)
        for name, part in (("train", g[:n_train]), ("val", g[n_train:n_train + n_val]), ("test", g[n_train + n_val:])):
            splits[name] += [[it["path"], it["label"]] for it in part]
    return splits
