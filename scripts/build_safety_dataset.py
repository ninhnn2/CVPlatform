"""Builds ONE detection dataset for site safety out of the public datasets in
storage/imports/detection, and fills in the classes each source never labelled.

Classes: person, fire, smoke, phone, hardhat, no_hardhat

Why the filling-in ("cross-labelling") is needed: every source labels only its own classes.
Merged as they are, the hard-hat images would teach the model that a phone is background, the
D-Fire images that a person is background, and so on. So each missing class is filled in by a
teacher model, keeping only confident boxes:

  source            labelled by hand                    filled in by a teacher
  dfire_yolo        fire, smoke                         person, phone (COCO model);
                                                        hardhat, no_hardhat (hard-hat model)
  hardhat-yolo      hardhat, no_hardhat                 person, phone (COCO model)
  fpi-det           phone; head (any head)              person (COCO model); the hard-hat model
                                                        decides each head's class (below)
  construction-ppe  Person, helmet, no_helmet           phone (COCO model)

fire and smoke are filled in nowhere: the other sources are worksites, streets and offices where
fire practically never appears, and welding sparks taught as "not fire" is what we want.

Hard hats are where a teacher goes wrong in a harmful way: on FPI-Det's surveillance crops the
hard-hat model also calls baseball caps, berets and some bare heads "hardhat". Checked by eye
on 2026-12-06 (10 random heads per band): conf 0.5-0.7 ~1/10 real hard hats, 0.7-0.85 ~6/10,
0.85-0.9 10/10. Hence:
  - FPI-Det head: hardhat if the teacher's hardhat score >= --hardhat-sure (0.85); the WHOLE IMAGE
    is left out if the score is in [--hardhat-unsure, --hardhat-sure) (0.25-0.85: cannot tell);
    otherwise no_hardhat.
  - D-Fire: a teacher head box is kept only if its centre lies in the upper half of a teacher
    person box (smoke columns were called hard hats), and a hardhat box only if >= --hardhat-sure.
    Heads that fail are left unlabelled, not relabelled.

Teacher predictions are cached in storage/cache/safety-teachers, so changing a threshold and
rebuilding takes minutes, not half an hour. Images are hard-linked (same file system). Labels:
"class cx cy w h", normalised. Writes data.yaml, stats.json and README.md.

    python scripts/build_safety_dataset.py \
        --hardhat-teacher storage/runs/<job>/best.pt [--person-teacher yolo26x.pt] [--out ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

CLASSES = ["person", "fire", "smoke", "phone", "hardhat", "no_hardhat"]
C = {n: i for i, n in enumerate(CLASSES)}
COCO_PERSON, COCO_PHONE = 0, 67
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# source -> folder, layout, hand-label class map, what to fill in
SOURCES = {
    "dfire": dict(dir="dfire_yolo", layout="split/images", map={0: C["smoke"], 1: C["fire"]},
                  fill={"person", "phone", "hardhat"}),
    "hardhat": dict(dir="hardhat-yolo", layout="images/split", map={0: C["hardhat"], 1: C["no_hardhat"]},
                    fill={"person", "phone"}),
    "fpi": dict(dir="fpi-det", layout="split/images", map={0: C["phone"], 1: C["no_hardhat"]},
                fill={"person", "head-class"}),
    "ppe": dict(dir="construction-ppe", layout="images/split", map={5: C["person"], 0: C["hardhat"], 6: C["no_hardhat"]},
                fill={"phone"}),
}
SPLITS = ("train", "val", "test")


def iou(a, b) -> float:
    """a, b: (x1, y1, x2, y2) normalised."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def xyxy(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    if path.is_file():
        for line in path.read_text().splitlines():
            f = line.split()
            if len(f) >= 5:
                rows.append((int(float(f[0])), *map(float, f[1:5])))
    return rows


def list_images(root: Path, src: dict) -> list[tuple[str, Path, Path]]:
    out = []
    for split in SPLITS:
        img_dir = root / src["dir"] / (f"{split}/images" if src["layout"] == "split/images" else f"images/{split}")
        lab_dir = root / src["dir"] / (f"{split}/labels" if src["layout"] == "split/images" else f"labels/{split}")
        if not img_dir.is_dir():
            continue
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() in IMG_EXT:
                out.append((split, p, lab_dir / (p.stem + ".txt")))
    return out


def run_teacher(model, weights: Path, paths: list[Path], conf: float, classes, imgsz: int, device, batch: int,
                cache_dir: Path) -> dict[str, list]:
    """{path: [(cls, conf, x1, y1, x2, y2) normalised]}, cached per weights file, settings and image list."""
    st = weights.stat()
    key = json.dumps([str(weights.resolve()), st.st_size, int(st.st_mtime), conf, classes, imgsz, [str(p) for p in paths]])
    cache = cache_dir / f"{weights.stem}-{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
    if cache.is_file():
        print(f"    cached: {cache.name}", flush=True)
        return json.loads(cache.read_text())
    res: dict[str, list] = {}
    # A list source is loaded and run as ONE batch by Ultralytics (its `batch` argument applies
    # only to directories and videos), so the list is cut into batches here.
    for i in range(0, len(paths), batch):
        chunk = [str(p) for p in paths[i:i + batch]]
        for p, r in zip(chunk, model.predict(chunk, conf=conf, classes=classes, imgsz=imgsz, device=device,
                                             half=True, verbose=False)):
            res[p] = [(int(c), round(float(s), 4), *(round(float(v), 6) for v in b))
                      for b, s, c in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
        if (i // batch) % 50 == 0 or i + batch >= len(paths):
            print(f"    {min(i + batch, len(paths))}/{len(paths)}", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(cache)
    return res


def head_of_person(head, persons) -> bool:
    """Centre of the head box in the upper half of some person box."""
    cx, cy = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
    return any(p[0] <= cx <= p[2] and p[1] <= cy <= (p[1] + p[3]) / 2 for p in persons)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="storage/imports/detection")
    ap.add_argument("--out", default="storage/imports/detection/safety-unified")
    ap.add_argument("--cache", default="storage/cache/safety-teachers")
    ap.add_argument("--person-teacher", default="yolo26x.pt", help="COCO model for person and cell phone")
    ap.add_argument("--hardhat-teacher", default=None, help="hard-hat model (classes hardhat, no-hardhat); "
                    "without it D-Fire gets no hard-hat boxes and every FPI-Det head becomes no_hardhat")
    ap.add_argument("--conf-person", type=float, default=0.5)
    ap.add_argument("--conf-phone", type=float, default=0.5)
    ap.add_argument("--conf-hardhat", type=float, default=0.5, help="D-Fire: no_hardhat boxes")
    ap.add_argument("--hardhat-sure", type=float, default=0.85, help="hardhat score that is trusted")
    ap.add_argument("--hardhat-unsure", type=float, default=0.25,
                    help="FPI-Det: a head scoring in [unsure, sure) as hardhat drops the image")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0, help="images per source (0 = all); for a quick try")
    args = ap.parse_args()

    os.environ.setdefault("CNN_PLATFORM_WEIGHTS", str(Path("storage/weights").resolve()))
    from ultralytics import YOLO
    from training_engine.detection import in_weights_dir, weights_dir

    root, out, cache_dir = Path(args.root).resolve(), Path(args.out).resolve(), Path(args.cache).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; remove it first")
    t0 = time.time()
    images = {k: list_images(root, s) for k, s in SOURCES.items()}
    if args.limit:
        images = {k: v[:args.limit] for k, v in images.items()}
    for k, v in images.items():
        print(f"{k}: {len(v)} images", Counter(s for s, _, _ in v))

    pt = Path(args.person_teacher)
    coco_w = pt if pt.is_file() else weights_dir() / pt.name
    with in_weights_dir():
        coco = YOLO(str(coco_w))
    hh_w = Path(args.hardhat_teacher) if args.hardhat_teacher else None
    hh = YOLO(str(hh_w)) if hh_w else None
    if hh is not None:
        names = [hh.names[i].replace("-", "_") for i in sorted(hh.names)]
        if names != ["hardhat", "no_hardhat"]:
            raise SystemExit(f"hard-hat teacher has classes {names}, expected hardhat, no-hardhat")

    low = min(args.conf_person, args.conf_phone)
    coco_pred, hh_pred = {}, {}
    for k, src in SOURCES.items():
        paths = [p for _, p, _ in images[k]]
        want = [c for c, n in ((COCO_PERSON, "person"), (COCO_PHONE, "phone")) if n in src["fill"]]
        if want:
            print(f"COCO teacher on {k} (classes {want})", flush=True)
            coco_pred[k] = run_teacher(coco, coco_w, paths, low, want, args.imgsz, args.device, args.batch, cache_dir)
        if hh is not None and ({"hardhat", "head-class"} & src["fill"]):
            print(f"hard-hat teacher on {k}", flush=True)
            conf = min(args.hardhat_unsure, args.conf_hardhat)
            hh_pred[k] = run_teacher(hh, hh_w, paths, conf, None, args.imgsz, args.device, args.batch, cache_dir)

    stats: Counter = Counter()
    for k, src in SOURCES.items():
        for split, img, lab in images[k]:
            rows, skip = [], False
            persons = [tuple(d[2:]) for d in coco_pred.get(k, {}).get(str(img), [])
                       if d[0] == COCO_PERSON and d[1] >= args.conf_person]
            for cls, cx, cy, w, h in read_labels(lab):
                if cls not in src["map"]:
                    continue
                u = src["map"][cls]
                if "head-class" in src["fill"] and u == C["no_hardhat"] and hh is not None:
                    box = xyxy(cx, cy, w, h)
                    score = max((d[1] for d in hh_pred[k].get(str(img), []) if d[0] == 0 and iou(box, d[2:]) >= 0.3),
                                default=0.0)
                    if score >= args.hardhat_sure:
                        u = C["hardhat"]
                        stats[(k, "head->hardhat")] += 1
                    elif score >= args.hardhat_unsure:
                        skip = True
                rows.append((u, cx, cy, w, h))
            if skip:
                stats[(k, split, "skipped (unsure head)")] += 1
                continue
            for u, *_ in rows:
                stats[(k, CLASSES[u], "hand")] += 1
            for c, s, x1, y1, x2, y2 in coco_pred.get(k, {}).get(str(img), []):
                u, thr = (C["person"], args.conf_person) if c == COCO_PERSON else (C["phone"], args.conf_phone)
                if s >= thr:
                    rows.append((u, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
                    stats[(k, CLASSES[u], "teacher")] += 1
            if "hardhat" in src["fill"]:
                for c, s, x1, y1, x2, y2 in hh_pred.get(k, {}).get(str(img), []):
                    u = C["hardhat"] if c == 0 else C["no_hardhat"]
                    if s < (args.hardhat_sure if u == C["hardhat"] else args.conf_hardhat):
                        continue
                    if not head_of_person((x1, y1, x2, y2), persons):
                        stats[(k, "head without person (dropped)")] += 1
                        continue
                    rows.append((u, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
                    stats[(k, CLASSES[u], "teacher")] += 1
            name = f"{k}__{img.stem}"
            dst = out / "images" / split / (name + img.suffix.lower())
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(img, dst)
            lab_out = out / "labels" / split / (name + ".txt")
            lab_out.parent.mkdir(parents=True, exist_ok=True)
            lab_out.write_text("".join(f"{u} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for u, cx, cy, w, h in rows))
            stats[(k, split, "images")] += 1

    (out / "data.yaml").write_text("# Site safety: person, fire, smoke, phone, hard hat (scripts/build_safety_dataset.py)\n"
                                   f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
                                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    table = {"/".join(key): n for key, n in sorted(stats.items())}
    settings = dict(vars(args))
    (out / "stats.json").write_text(json.dumps({"classes": CLASSES, "settings": settings, "counts": table,
                                                "duration_s": round(time.time() - t0, 1)}, indent=2))
    lines = ["# safety-unified", "", "Built by `scripts/build_safety_dataset.py`. Classes: " + ", ".join(CLASSES) + ".", "",
             "*hand*: box drawn by a person (for FPI-Det heads the class hardhat/no_hardhat comes from the "
             "hard-hat teacher). *teacher*: box drawn by a model. See the script's docstring.", "",
             "| source | images train / val / test | left out (unsure head) |", "|---|---|---|"]
    for k in SOURCES:
        lines.append(f"| {k} | " + " / ".join(str(stats[(k, s, 'images')]) for s in SPLITS) + " | "
                     + str(sum(stats[(k, s, 'skipped (unsure head)')] for s in SPLITS)) + " |")
    lines += ["", "| source | class | hand | teacher |", "|---|---|---|---|"]
    for k in SOURCES:
        for n in CLASSES:
            hand, teach = stats[(k, n, "hand")], stats[(k, n, "teacher")]
            if hand or teach:
                lines.append(f"| {k} | {n} | {hand} | {teach} |")
    lines += ["", f"FPI-Det heads made hardhat (score >= {args.hardhat_sure}): {stats[('fpi', 'head->hardhat')]}",
              f"D-Fire teacher heads dropped (not on a person): {stats[('dfire', 'head without person (dropped)')]}",
              "", "Settings: `" + json.dumps(settings) + "`", ""]
    (out / "README.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
