"""Runs the site-safety detector (classes person, fire, smoke, phone, hardhat, no_hardhat) on
images or a video and turns boxes into alerts:

  fire / smoke   any box above its threshold
  no_hardhat     a head without a hard hat
  using phone    a phone box that lies inside a person box, or next to a head
                 (centre distance < 1.5 x head height): "holding it to the ear or looking at it"

On video an alert fires only after the condition holds for --min-frames consecutive frames,
so a single wrong frame does not raise it. This is a demo of the rules, not a product: a real
deployment also tracks people (one alert per person) and limits alerts to zones.

    python scripts/safety_demo.py --weights best.pt --source images_dir_or_video [--out out_dir]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

COLORS = {"person": (0, 215, 255), "fire": (0, 0, 255), "smoke": (160, 160, 160), "phone": (255, 0, 255),
          "hardhat": (0, 200, 0), "no_hardhat": (255, 255, 0)}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def inside(p, box) -> bool:
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def analyse(dets: list[dict]) -> dict[str, list[dict]]:
    """dets: {"cls", "conf", "box": [x1, y1, x2, y2]} in pixels -> alerts by kind."""
    by = {}
    for d in dets:
        by.setdefault(d["cls"], []).append(d)
    heads = by.get("hardhat", []) + by.get("no_hardhat", [])
    alerts = {"fire": by.get("fire", []), "smoke": by.get("smoke", []), "no_hardhat": by.get("no_hardhat", []),
              "using_phone": []}
    for ph in by.get("phone", []):
        b = ph["box"]
        c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        near_head = any(((c[0] - (h["box"][0] + h["box"][2]) / 2) ** 2 + (c[1] - (h["box"][1] + h["box"][3]) / 2) ** 2) ** 0.5
                        < 1.5 * (h["box"][3] - h["box"][1]) for h in heads)
        if near_head or any(inside(c, p["box"]) for p in by.get("person", [])):
            alerts["using_phone"].append(ph)
    return alerts


def draw(frame, dets, active: list[str]):
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        col = COLORS.get(d["cls"], (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.putText(frame, f"{d['cls']} {d['conf']:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    for i, a in enumerate(active):
        cv2.putText(frame, f"ALERT: {a}", (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return frame


def detect(model, frame, conf: float, imgsz: int) -> list[dict]:
    r = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
    return [{"cls": model.names[int(c)], "conf": float(s), "box": [float(v) for v in b]}
            for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="image, folder of images, or video file")
    ap.add_argument("--out", default="storage/artifacts/safety-demo")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--min-frames", type=int, default=15, help="video: frames a condition must hold")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    src, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = []

    if src.suffix.lower() in VIDEO_EXT:
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(str(out / (src.stem + "_alerts.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        streak: Counter = Counter()
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = detect(model, frame, args.conf, args.imgsz)
            alerts = analyse(dets)
            for k, v in alerts.items():
                streak[k] = streak[k] + 1 if v else 0
            active = [k for k in alerts if streak[k] >= args.min_frames]
            if active:
                report.append({"frame": n, "time_s": round(n / fps, 2), "alerts": active})
            writer.write(draw(frame, dets, active))
            n += 1
        cap.release()
        writer.release()
        print(f"{n} frames, {len(report)} with an active alert -> {out}")
    else:
        files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
        for f in files:
            frame = cv2.imread(str(f))
            if frame is None:
                continue
            dets = detect(model, frame, args.conf, args.imgsz)
            alerts = analyse(dets)
            active = [k for k, v in alerts.items() if v]
            report.append({"image": f.name, "alerts": active, "counts": dict(Counter(d["cls"] for d in dets))})
            cv2.imwrite(str(out / f.name), draw(frame, dets, active))
        print(f"{len(files)} images -> {out}")
        print(Counter(a for r in report for a in r["alerts"]))
    (out / "alerts.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
