"""Builds storage/imports/detection/person-face: one detector for people and faces, meant for small
camera boards (docs/trien-khai-rockchip.md).

No public dataset labels both. COCO labels persons, WIDER FACE labels faces, and an object that is in
the picture without a box teaches the detector that it is background. So each half gets the other
class from a teacher model:

    COCO 2017   persons: human labels    faces: SCRFD-34G
    WIDER FACE  faces: human labels      persons: YOLO26-x; a picture is dropped when too many of its
                                         faces lie in no person box (the teacher missed those people)

Objects too small for a 640 px input are painted over instead of being left unlabelled.
Splits: COCO train2017 / WIDER train -> train; COCO val2017 / WIDER val -> val.

Downloads needed in storage/downloads (fetch them with --fetch):
    coco/ann/annotations/instances_{train,val}2017.json, wider_face/{train,val,split}.zip, scrfd_34g/model.onnx
WIDER FACE and the SCRFD weights are for non-commercial research use.

    python scripts/build_person_face_dataset.py --fetch
    python scripts/check_yolo_dataset.py storage/imports/detection/person-face
"""
from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import subprocess
import threading
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / "storage" / "downloads"
OUT = ROOT / "storage" / "imports" / "detection" / "person-face"
SIDE = 640                      # training size; everything below is measured at this size
MIN_PERSON, MIN_FACE = 10, 7    # px of the shorter side
HF = "https://huggingface.co"
FILES = {
    "coco/ann.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "wider_face/train.zip": f"{HF}/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_train.zip",
    "wider_face/val.zip": f"{HF}/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip",
    "wider_face/split.zip": f"{HF}/datasets/CUHK-CSE/wider_face/resolve/main/data/wider_face_split.zip",
    "scrfd_34g/model.onnx": f"{HF}/immich-app/scrfd_34g_gnkps/resolve/main/detection/model.onnx",
}


def fetch() -> None:
    for rel, url in FILES.items():
        path = DL / rel
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-o", f"{path}.part", url], check=True)
            Path(f"{path}.part").rename(path)
    if not (DL / "coco/ann/annotations/instances_train2017.json").is_file():
        with zipfile.ZipFile(DL / "coco/ann.zip") as z:
            for s in ("train", "val"):
                z.extract(f"annotations/instances_{s}2017.json", DL / "coco/ann")


# ---- the human labels: (name, loader of the picture, class, boxes x1 y1 x2 y2 in pixels) ----

def coco(split: str, n_person: int, n_empty: int, exclude: set[str], rng: random.Random, limit: int = 0):
    d = json.loads((DL / f"coco/ann/annotations/instances_{split}2017.json").read_text())
    boxes, crowd = defaultdict(list), set()
    for a in d["annotations"]:
        if a["category_id"] == 1:
            if a["iscrowd"]:
                crowd.add(a["image_id"])            # people without boxes of their own
            x, y, w, h = a["bbox"]
            boxes[a["image_id"]].append([x, y, x + w, y + h])
    images = [i for i in d["images"] if i["id"] not in crowd and i["file_name"] not in exclude]
    rng.shuffle(images)
    chosen = [i for i in images if i["id"] in boxes][:n_person] + [i for i in images if i["id"] not in boxes][:n_empty]
    chosen = chosen[:limit] if limit else chosen
    cache = DL / "coco" / split
    cache.mkdir(parents=True, exist_ok=True)

    def load(name):
        path = cache / name
        if not path.is_file():
            for attempt in range(4):
                try:
                    data = urllib.request.urlopen(f"http://images.cocodataset.org/{split}2017/{name}", timeout=30).read()
                    Image.open(io.BytesIO(data)).load()
                    part = path.with_suffix(".part")
                    part.write_bytes(data)
                    part.rename(path)
                    break
                except Exception:
                    if attempt == 3:
                        return None
        return Image.open(path).convert("RGB")
    with ThreadPoolExecutor(48) as pool:            # the server is far away: many at a time
        got = sum(im is not None for im in pool.map(lambda i: load(i["file_name"]), chosen))
    print(f"{split} coco: {got}/{len(chosen)} pictures here", flush=True)
    if got < 0.95 * len(chosen):
        raise SystemExit("too many COCO pictures could not be downloaded; run again with --resume when the network is back")
    return [(f"coco_{i['file_name']}", lambda n=i["file_name"]: load(n), 0, boxes.get(i["id"], [])) for i in chosen]


def wider(split: str):
    with zipfile.ZipFile(DL / "wider_face/split.zip") as z:
        lines = z.read(f"wider_face_split/wider_face_{split}_bbx_gt.txt").decode().splitlines()
    archive, local = DL / f"wider_face/{split}.zip", threading.local()
    out, k = [], 0
    while k < len(lines):
        name, n = lines[k], int(lines[k + 1])
        rows = [list(map(int, r.split())) for r in lines[k + 2:k + 2 + max(n, 1)]]
        k += 2 + max(n, 1)
        # x y w h blur expression illumination invalid occlusion pose
        boxes = [[x, y, x + w, y + h] for x, y, w, h, *_ in rows if w > 0 and h > 0]

        def load(name=name):
            if not hasattr(local, "zip"):            # one handle per thread: zipfile is not thread-safe
                local.zip = zipfile.ZipFile(archive)
            return Image.open(io.BytesIO(local.zip.read(f"WIDER_{split}/images/{name}"))).convert("RGB")
        out.append((f"wider_{Path(name).name}", load, 1, boxes))
    return out


# ---- the teachers -----------------------------------------------------------------

class FaceTeacher:
    def __init__(self):
        import onnxruntime as ort
        self.s = ort.InferenceSession(str(DL / "scrfd_34g/model.onnx"), providers=[
            ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": 1500 << 20}), "CPUExecutionProvider"])
        self.lock = threading.Lock()          # parallel runs would each keep their own GPU memory
        self.names = [o.name for o in self.s.get_outputs()]

    def __call__(self, im: Image.Image, conf: float) -> np.ndarray:
        r = 640 / max(im.size)
        small = im.resize((max(1, round(im.width * r)), max(1, round(im.height * r))), Image.BILINEAR)
        x = np.zeros((640, 640, 3), np.float32)
        x[:small.height, :small.width] = np.asarray(small)
        x = ((x - 127.5) / 128).transpose(2, 0, 1)[None]
        with self.lock:
            out = dict(zip(self.names, self.s.run(None, {"input.1": x})))
        rows = []
        for s in (8, 16, 32):
            score, box = out[f"score_{s}"][:, 0], out[f"bbox_{s}"] * s
            i = np.nonzero(score >= conf)[0]
            cx, cy = (i // 2 % (640 // s)) * s, (i // 2 // (640 // s)) * s          # two anchors per cell
            rows.append(np.stack([cx - box[i, 0], cy - box[i, 1], cx + box[i, 2], cy + box[i, 3], score[i]], 1))
        d = np.concatenate(rows)
        d, keep = d[np.argsort(-d[:, 4])], []
        while len(d):
            keep.append(d[0])
            d = d[1:][iou(d[0], d[1:]) < 0.4]
        d = np.array(keep).reshape(-1, 5)
        d[:, :4] /= r
        return d


def iou(a, b):
    wh = np.clip(np.minimum(a[2:4], b[:, 2:4]) - np.maximum(a[:2], b[:, :2]), 0, None).prod(1)
    return wh / np.maximum((a[2:4] - a[:2]).prod() + (b[:, 2:4] - b[:, :2]).prod(1) - wh, 1e-9)


def inside(face, persons, share=0.7) -> bool:
    if not len(persons):
        return False
    wh = np.clip(np.minimum(face[2:4], persons[:, 2:4]) - np.maximum(face[:2], persons[:, :2]), 0, None).prod(1)
    return bool((wh / max((face[2:4] - face[:2]).prod(), 1e-9)).max() >= share)


# ---- building ---------------------------------------------------------------------

def clip(boxes, im) -> np.ndarray:
    b = np.array(boxes, float).reshape(-1, 4)
    b[:, 0::2], b[:, 1::2] = b[:, 0::2].clip(0, im.width), b[:, 1::2].clip(0, im.height)
    return b[(b[:, 2] - b[:, 0] > 1) & (b[:, 3] - b[:, 1] > 1)]


def write(split: str, name: str, im: Image.Image, persons: np.ndarray, faces: np.ndarray) -> tuple[int, int]:
    r = min(1.0, SIDE / max(im.size))
    draw, lines, kept = ImageDraw.Draw(im), [], [0, 0]
    big = []
    for c, boxes, least in ((0, persons, MIN_PERSON), (1, faces, MIN_FACE)):
        for b in boxes:
            if min(b[2] - b[0], b[3] - b[1]) * r >= least:
                big.append((c, b))
    kept_boxes = np.array([b for _, b in big]).reshape(-1, 4)
    for c, boxes, least in ((0, persons, MIN_PERSON), (1, faces, MIN_FACE)):
        for b in boxes:
            if min(b[2] - b[0], b[3] - b[1]) * r < least and not inside(b, kept_boxes, 0.5):
                draw.rectangle([float(v) for v in b], fill=(114, 114, 114))
    for c, b in big:
        x1, x2, y1, y2 = b[0] / im.width, b[2] / im.width, b[1] / im.height, b[3] / im.height
        lines.append(f"{c} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        kept[c] += 1
    if max(im.size) > 800:
        k = 800 / max(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    im.save(OUT / "images" / split / f"{Path(name).stem}.jpg", quality=92)
    (OUT / "labels" / split / f"{Path(name).stem}.txt").write_text("\n".join(sorted(set(lines))) + ("\n" if lines else ""))
    return kept[0], kept[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download what is missing first")
    ap.add_argument("--coco-person", type=int, default=12000)
    ap.add_argument("--coco-empty", type=int, default=1500, help="pictures without people")
    ap.add_argument("--limit", type=int, default=0, help="per source and split; for a quick look")
    ap.add_argument("--resume", action="store_true", help="keep what an interrupted run has finished")
    ap.add_argument("--exclude", type=Path, help="text file of COCO file names to leave out, e.g. a test set of your own")
    args = ap.parse_args()
    if args.fetch:
        fetch()
    from ultralytics import YOLO
    persons_of = YOLO(str(ROOT / "storage/weights/yolo26x.pt"))
    faces_of = FaceTeacher()
    rng = random.Random(0)
    exclude = set(args.exclude.read_text().split()) if args.exclude else set()
    if OUT.exists() and not args.resume:
        shutil.rmtree(OUT)
    stats = {}
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (OUT / kind / split).mkdir(parents=True, exist_ok=True)
        share = 1 if split == "train" else 10
        for source, items in (("coco", coco(split, args.coco_person // share, args.coco_empty // share, exclude, rng, args.limit)),
                              ("wider", wider(split))):
            if source == "wider" and split == "val":
                rng.shuffle(items)
                items = items[:1200]
            items = items[:args.limit] if args.limit else items
            st = defaultdict(int)
            if args.resume:                          # a label file is written last: its picture is done
                done = {f.stem for f in (OUT / "labels" / split).glob("*.txt")}
                for name, *_ in items:
                    if (stem := Path(name).stem) in done:
                        classes = [ln[0] for ln in (OUT / "labels" / split / f"{stem}.txt").read_text().splitlines()]
                        st["images"] += 1
                        st["persons"] += classes.count("0")
                        st["faces"] += classes.count("1")
                items = [it for it in items if Path(it[0]).stem not in done]
            with ThreadPoolExecutor(12) as pool:
                for k in range(0, len(items), 32):
                    part = items[k:k + 32]
                    ims = list(pool.map(lambda it: it[1](), part))
                    part, ims = [p for p, i in zip(part, ims) if i is not None], [i for i in ims if i is not None]
                    jobs = []
                    if source == "wider":
                        res = persons_of.predict(ims, conf=0.3, imgsz=640, classes=[0], verbose=False, half=True, batch=8)
                        guess = [r.boxes.xyxy.cpu().numpy() for r in res]
                    else:
                        guess = list(pool.map(lambda i: faces_of(i, 0.5)[:, :4], ims))
                    for (name, _, cls, boxes), im, g in zip(part, ims, guess):
                        own, g = clip(boxes, im), clip(g, im)
                        persons, faces = (own, g) if cls == 0 else (g, own)
                        if source == "wider":
                            r = SIDE / max(im.size)
                            seen = [f for f in faces if min(f[2] - f[0], f[3] - f[1]) * r >= MIN_FACE]
                            if not seen or sum(not inside(f, persons) for f in seen) > 0.2 * len(seen):
                                st["dropped"] += 1
                                continue
                        jobs.append(pool.submit(write, split, name, im, persons, faces))
                    for j in jobs:
                        p, f = j.result()
                        st["images"] += 1
                        st["persons"] += p
                        st["faces"] += f
                    if k // 32 % 40 == 0:
                        print(f"{split} {source} {k + len(part)}/{len(items)} {dict(st)}", flush=True)
            stats[f"{split}/{source}"] = dict(st)
    (OUT / "data.yaml").write_text("train: images/train\nval: images/val\nnames:\n  0: person\n  1: face\n")
    (OUT / "sources.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
