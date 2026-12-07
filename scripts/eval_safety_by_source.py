"""Evaluates the site-safety model on each source's held-out split, against the boxes a PERSON
drew only. The merged validation set also holds teacher boxes, so its mAP partly measures
agreement with the teachers; this script gives the honest per-class numbers.

  source            split  classes judged (hand-labelled there)
  dfire_yolo        test   fire, smoke
  hardhat-yolo      test   hardhat, no_hardhat
  fpi-det           test   phone
  construction-ppe  val    person, hardhat, no_hardhat   (no test split; val also picked the best epoch)

Predictions of the other classes are dropped before matching (Ultralytics `classes=`), so an
unlabelled person in a D-Fire image is not counted as a false positive.

    python scripts/eval_safety_by_source.py --weights best.pt [--root storage/imports/detection]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_safety_dataset import CLASSES, SOURCES, list_images, read_labels  # noqa: E402

JUDGED = {"dfire": ("test", ["fire", "smoke"]), "hardhat": ("test", ["hardhat", "no_hardhat"]),
          "fpi": ("test", ["phone"]), "ppe": ("val", ["person", "hardhat", "no_hardhat"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", default="storage/imports/detection")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=None, help="write the table as JSON here")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    names = [model.names[i] for i in sorted(model.names)]
    if names != CLASSES:
        raise SystemExit(f"model classes {names} != {CLASSES}")
    root = Path(args.root).resolve()
    tmp = Path(tempfile.mkdtemp(prefix="safety-eval-", dir=root.parent))
    results = []
    try:
        for k, (split, judged) in JUDGED.items():
            src = SOURCES[k]
            ids = [CLASSES.index(n) for n in judged]
            d = tmp / k
            (d / "images" / split).mkdir(parents=True)
            (d / "labels" / split).mkdir(parents=True)
            n_img = 0
            for s, img, lab in list_images(root, src):
                if s != split:
                    continue
                (d / "images" / split / img.name).symlink_to(img)
                rows = [(src["map"][c], *b) for c, *b in read_labels(lab) if c in src["map"] and src["map"][c] in ids]
                (d / "labels" / split / (img.stem + ".txt")).write_text(
                    "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows))
                n_img += 1
            (d / "data.yaml").write_text(f"path: {d}\ntrain: images/{split}\nval: images/{split}\n{split}: images/{split}\nnames:\n"
                                         + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
            m = model.val(data=str(d / "data.yaml"), split=split, classes=ids, imgsz=args.imgsz, batch=args.batch,
                          device=args.device, plots=False, verbose=False, project=str(tmp / "runs"), name=k)
            for i, c in enumerate(m.box.ap_class_index.tolist()):
                p, r, ap50, ap = (float(v) for v in m.box.class_result(i))
                results.append({"source": k, "split": split, "images": n_img, "class": CLASSES[c], "precision": round(p, 3),
                                "recall": round(r, 3), "ap50": round(ap50, 3), "ap50_95": round(ap, 3),
                                "instances": int(m.nt_per_class[c]) if hasattr(m, "nt_per_class") else None})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("| source | split | class | instances | P | R | AP50 | AP50-95 |\n|---|---|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['source']} | {r['split']} ({r['images']} img) | {r['class']} | {r['instances']} | {r['precision']} | "
              f"{r['recall']} | {r['ap50']} | {r['ap50_95']} |")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
