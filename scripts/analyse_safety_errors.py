"""Error analysis of the site-safety detector, for deciding what a deployment still needs.

Judges only what a person labelled (same rule as eval_safety_by_source.py), on held-out images:
D-Fire test -> fire, smoke; Hard Hat Workers test -> hardhat, no_hardhat; FPI-Det test -> phone;
Construction-PPE val -> person, hardhat, no_hardhat.

For every judged class it reports
  - precision / recall at each confidence threshold, the threshold with the best F1, and the
    lowest threshold that reaches 90 % and 95 % precision (with the recall left at that point);
  - calibration: of the boxes the model scores 0.6-0.7, how many are right;
  - recall by object size (pixels in the network input);
  - what the false alarms are: a second box on an object already found, the wrong class on a
    real object, a box too loose to count, or nothing there at all;
  - what the misses are: called another class, or not seen;
  - per image: share of images that have the object and get at least one box (caught), and share
    of images without it that get one anyway (false alarm), at each threshold.
With --sheets it also writes contact sheets of the most confident false alarms and of the misses,
because the numbers do not say whether a "false" phone is an unlabelled real phone.

    python scripts/analyse_safety_errors.py --weights best.pt [--imgsz 640] [--sheets]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

CLASSES = ["person", "fire", "smoke", "phone", "hardhat", "no_hardhat"]
JUDGED = {"dfire": ("test", [1, 2]), "hardhat": ("test", [4, 5]), "fpi": ("test", [3]), "ppe": ("val", [0, 4, 5])}
SIZE_BINS = [(0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 1e9)]
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def judge_image(preds: np.ndarray, gts: np.ndarray, judged: list[int]):
    """preds: [cls, conf, x1, y1, x2, y2] sorted by conf desc; gts: [cls, x1, y1, x2, y2].
    Returns per prediction (kind) and per ground truth (conf of the box that found it, other class seen there)."""
    ious = iou_matrix(preds[:, 2:6], gts[:, 1:5])
    taken = np.zeros(len(gts), bool)
    kinds = []
    for i, p in enumerate(preds):
        c = int(p[0])
        if c not in judged:
            kinds.append(None)
            continue
        same = gts[:, 0] == c
        cand = np.where(same & ~taken & (ious[i] >= 0.5))[0]
        if len(cand):
            taken[cand[np.argmax(ious[i][cand])]] = True
            kinds.append("tp")
        elif (same & taken & (ious[i] >= 0.5)).any():
            kinds.append("duplicate")
        elif (~same & np.isin(gts[:, 0], judged) & (ious[i] >= 0.5)).any():
            kinds.append("wrong class")
        elif (same & (ious[i] >= 0.1)).any():
            kinds.append("loose box")
        else:
            kinds.append("nothing there")
    found = np.zeros(len(gts))          # confidence of the true positive on each ground truth
    other = [None] * len(gts)           # (class, conf) of the best other-class box on a ground truth
    order = [i for i, k in enumerate(kinds) if k == "tp"]
    taken2 = np.zeros(len(gts), bool)
    for i in order:
        c = int(preds[i, 0])
        cand = np.where((gts[:, 0] == c) & ~taken2 & (ious[i] >= 0.5))[0]
        j = cand[np.argmax(ious[i][cand])]
        taken2[j] = True
        found[j] = preds[i, 1]
    for j, g in enumerate(gts):
        cand = [i for i in range(len(preds)) if int(preds[i, 0]) != int(g[0]) and ious[i, j] >= 0.5]
        if cand:
            i = max(cand, key=lambda k: preds[k, 1])
            other[j] = (int(preds[i, 0]), float(preds[i, 1]))
    return kinds, found, other


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="storage/imports/detection/safety-unified")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.35, help="operating threshold for the size / error-kind tables")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="storage/artifacts/safety-analysis")
    ap.add_argument("--sheets", action="store_true")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    P = defaultdict(list)   # (src, cls) -> [(conf, kind, image, box)]
    G = defaultdict(list)   # (src, cls) -> [(found_conf, size_px, other, image, box)]
    I = defaultdict(list)   # (src, cls) -> [(image has it, best score)]
    n_images = {}
    for src, (split, judged) in JUDGED.items():
        imgs = sorted((root / "images" / split).glob(f"{src}__*"))
        n_images[src] = len(imgs)
        for k in range(0, len(imgs), args.batch):
            chunk = imgs[k:k + args.batch]
            for p, r in zip(chunk, model.predict([str(x) for x in chunk], conf=0.05, imgsz=args.imgsz,
                                                 device=args.device, verbose=False)):
                h, w = r.orig_shape
                b = r.boxes
                preds = np.concatenate([b.cls.cpu().numpy()[:, None], b.conf.cpu().numpy()[:, None], b.xyxy.cpu().numpy()], 1) \
                    if len(b) else np.zeros((0, 6))
                preds = preds[np.argsort(-preds[:, 1])]
                lab = root / "labels" / split / (p.stem + ".txt")
                rows = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.is_file() else []
                gts = np.array([[int(f[0]), (float(f[1]) - float(f[3]) / 2) * w, (float(f[2]) - float(f[4]) / 2) * h,
                                 (float(f[1]) + float(f[3]) / 2) * w, (float(f[2]) + float(f[4]) / 2) * h] for f in rows
                                if int(f[0]) in judged]).reshape(-1, 5)
                kinds, found, other = judge_image(preds, gts, judged)
                for c in judged:   # image level: is there such an object, and the best score for it
                    m = preds[:, 0] == c
                    I[(src, c)].append((bool((gts[:, 0] == c).any()), float(preds[m, 1].max()) if m.any() else 0.0))
                for pr, kind in zip(preds, kinds):
                    if kind:
                        P[(src, int(pr[0]))].append((float(pr[1]), kind, p.name, [round(float(v), 1) for v in pr[2:6]]))
                scale = args.imgsz / max(w, h)
                for g, f, o in zip(gts, found, other):
                    size = float(np.sqrt((g[3] - g[1]) * (g[4] - g[2])) * scale)
                    G[(src, int(g[0]))].append((float(f), size, o, p.name, [round(float(v), 1) for v in g[1:5]]))

    report = {"weights": args.weights, "imgsz": args.imgsz, "operating_conf": args.conf, "images": n_images, "classes": []}
    for (src, c) in sorted(G, key=lambda k: (list(JUDGED).index(k[0]), k[1])):
        preds, gts = P[(src, c)], G[(src, c)]
        conf = np.array([p[0] for p in preds]); tp = np.array([p[1] == "tp" for p in preds])
        found = np.array([g[0] for g in gts]); n = len(gts)
        curve = []
        for t in THRESHOLDS:
            a = int((tp & (conf >= t)).sum()); f = int((~tp & (conf >= t)).sum())
            pr, rc = a / max(1, a + f), a / max(1, n)
            curve.append({"conf": t, "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(2 * pr * rc / max(1e-9, pr + rc), 4),
                          "boxes": a + f})
        best = max(curve, key=lambda r: r["f1"])
        at = {f"p{int(q * 100)}": next((r for r in curve if r["precision"] >= q and r["boxes"] >= 20), None) for q in (0.90, 0.95)}
        calib, ece = [], 0.0
        for lo in np.arange(0.1, 1.0, 0.1):
            m = (conf >= lo) & (conf < lo + 0.1)
            if m.sum():
                acc = float(tp[m].mean())
                calib.append({"bin": f"{lo:.1f}-{lo + 0.1:.1f}", "boxes": int(m.sum()), "mean_conf": round(float(conf[m].mean()), 3),
                              "right": round(acc, 3)})
                ece += m.sum() * abs(acc - conf[m].mean())
        ece /= max(1, (conf >= 0.1).sum())
        op = args.conf
        sizes = []
        for lo, hi in SIZE_BINS:
            sel = [g for g in gts if lo <= g[1] < hi]
            if sel:
                sizes.append({"px": f"{lo}-{int(hi) if hi < 1e8 else 'up'}", "objects": len(sel),
                              "recall": round(sum(g[0] >= op for g in sel) / len(sel), 3)})
        fp_kinds = Counter(p[1] for p in preds if p[0] >= op and p[1] != "tp")
        miss = [g for g in gts if g[0] < op]
        miss_kinds = Counter(("called " + CLASSES[g[2][0]]) if g[2] and g[2][1] >= op else
                             ("seen, score below threshold" if g[0] >= 0.05 else "not seen at all") for g in miss)
        has = np.array([i[0] for i in I[(src, c)]]); top = np.array([i[1] for i in I[(src, c)]])
        image_level = [{"conf": t, "caught": round(float((top[has] >= t).mean()), 4) if has.any() else None,
                        "false_alarm": round(float((top[~has] >= t).mean()), 4) if (~has).any() else None,
                        "positives": int(has.sum()), "negatives": int((~has).sum())} for t in THRESHOLDS]
        report["classes"].append({"source": src, "class": CLASSES[c], "objects": n, "curve": curve, "best_f1": best,
                                  "image_level": image_level,
                                  "precision_targets": at, "calibration": calib, "ece": round(float(ece), 4),
                                  "recall_by_size": sizes, "false_alarms_at_op": dict(fp_kinds), "misses_at_op": dict(miss_kinds),
                                  "tp_at_op": int((tp & (conf >= op)).sum())})
    (out / f"analysis-{args.imgsz}.json").write_text(json.dumps(report, indent=1))

    for r in report["classes"]:
        op_row = next(x for x in r["curve"] if abs(x["conf"] - args.conf) < 1e-9)
        print(f"\n## {r['source']} / {r['class']}  ({r['objects']} objects)")
        print(f"at {args.conf}: P {op_row['precision']:.3f} R {op_row['recall']:.3f} | best F1 {r['best_f1']['f1']:.3f} at conf {r['best_f1']['conf']}"
              + "".join(f" | {k}: conf {v['conf']} R {v['recall']:.3f}" if v else f" | {k}: not reached" for k, v in r["precision_targets"].items()))
        print("size  : " + "  ".join(f"{s['px']}px {s['recall']:.2f} (n={s['objects']})" for s in r["recall_by_size"]))
        print("calib : " + "  ".join(f"{c['bin']}→{c['right']:.2f}" for c in r["calibration"]) + f"   ECE {r['ece']:.3f}")
        print("image : " + "  ".join(f"{x['conf']}: {x['caught']:.2f}/{x['false_alarm']:.3f}" for x in r["image_level"]
                                     if x["conf"] in (0.15, 0.2, 0.25, 0.3, 0.35, 0.5) and x["caught"] is not None and x["false_alarm"] is not None)
              + "   (caught / false alarm, per image)")
        print(f"false alarms: {r['false_alarms_at_op']}   (true positives {r['tp_at_op']})")
        print(f"misses      : {r['misses_at_op']}")

    if args.sheets:
        import cv2

        def sheet(items, name, title_of):
            tiles = []
            for split, image, box, text in items[:48]:
                im = cv2.imread(str(root / "images" / split / image))
                if im is None:
                    continue
                h, w = im.shape[:2]
                x1, y1, x2, y2 = box
                m = max(x2 - x1, y2 - y1) * 0.75 + 12
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                a, b, c2, d = int(max(0, cx - (x2 - x1) / 2 - m)), int(max(0, cy - (y2 - y1) / 2 - m)), \
                    int(min(w, cx + (x2 - x1) / 2 + m)), int(min(h, cy + (y2 - y1) / 2 + m))
                crop = im[b:d, a:c2].copy()
                cv2.rectangle(crop, (int(x1 - a), int(y1 - b)), (int(x2 - a), int(y2 - b)), (0, 0, 255), 1)
                s = 200 / max(crop.shape[:2])
                crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
                tile = np.zeros((220, 200, 3), np.uint8)
                tile[:crop.shape[0], :crop.shape[1]] = crop
                cv2.putText(tile, text, (2, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                tiles.append(tile)
            if not tiles:
                return
            while len(tiles) % 8:
                tiles.append(np.zeros((220, 200, 3), np.uint8))
            grid = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
            cv2.imwrite(str(out / name), grid)

        rng = np.random.default_rng(0)
        for (src, c), preds in P.items():
            split = JUDGED[src][0]
            fps = sorted([p for p in preds if p[1] in ("nothing there", "loose box") and p[0] >= args.conf], key=lambda p: -p[0])
            sheet([(split, p[2], p[3], f"{p[0]:.2f} {p[1]}") for p in fps], f"false-{src}-{CLASSES[c]}-{args.imgsz}.jpg", None)
            miss = [g for g in G[(src, c)] if g[0] < args.conf]
            pick = [miss[i] for i in rng.permutation(len(miss))[:48]]
            sheet([(split, g[3], g[4], f"{g[1]:.0f}px " + (CLASSES[g[2][0]] if g[2] else "missed")) for g in pick],
                  f"missed-{src}-{CLASSES[c]}-{args.imgsz}.jpg", None)
        print(f"\nsheets -> {out}")


if __name__ == "__main__":
    main()
