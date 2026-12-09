"""Site-safety detector on a Jetson (or any machine) without PyTorch or Ultralytics.

One file, needs only numpy and OpenCV plus one runtime:
  --backend trt    TensorRT engine (Jetson). CUDA memory goes through libcudart with ctypes, so
                   neither pycuda nor cuda-python is needed.
  --backend onnx   ONNX Runtime on the CPU. Same pre- and post-processing: the reference to
                   compare an engine against.

The exported ONNX gives the raw head output [1, 4 + classes, anchors]: box centre x, centre y,
width, height in input pixels, then one score per class. This file does the rest: letterbox,
per-class thresholds, class-aware NMS, and the alert rules of scripts/safety_demo.py (kept in
step by hand: this file must stay standalone to be copied to a board).

    python3 safety_trt.py --model safety-640-fp16.engine --source images/ --report out.json
    python3 safety_trt.py --model safety-640-fp16.engine --source clip.mp4 --out out/
    python3 safety_trt.py --model safety-640-fp16.engine --source csi --frames 300      # CSI camera
"""
from __future__ import annotations

import argparse
import ctypes
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["person", "fire", "smoke", "phone", "hardhat", "no_hardhat"]
# Per-class thresholds from docs/phan-tich-production-an-toan.md (starting values; re-pick on site video).
CONF = {"person": 0.35, "fire": 0.20, "smoke": 0.25, "phone": 0.35, "hardhat": 0.35, "no_hardhat": 0.30}
COLORS = {"person": (0, 215, 255), "fire": (0, 0, 255), "smoke": (160, 160, 160), "phone": (255, 0, 255),
          "hardhat": (0, 200, 0), "no_hardhat": (255, 255, 0)}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".h264"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class OnnxBackend:
    name = "onnxruntime (CPU, FP32)"

    def __init__(self, path: str, size: int):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input: x})[0][0]


class TrtBackend:
    """TensorRT 10 engine with one input and one output; device memory through libcudart."""

    def __init__(self, path: str, size: int):
        import tensorrt as trt
        self.cuda = ctypes.CDLL("libcudart.so")
        self.cuda.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.cuda.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.cuda.cudaFree.argtypes = [ctypes.c_void_p]
        logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise SystemExit(f"{path}: not an engine this TensorRT ({trt.__version__}) can load; rebuild it on this machine")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.ctx.set_input_shape(self.inp, (1, 3, size, size))
        self.out_shape = tuple(self.ctx.get_tensor_shape(self.out))
        self.host_out = np.empty(self.out_shape, np.float32)
        self.d_in, self.d_out = ctypes.c_void_p(), ctypes.c_void_p()
        self._check(self.cuda.cudaMalloc(ctypes.byref(self.d_in), 3 * size * size * 4), "cudaMalloc")
        self._check(self.cuda.cudaMalloc(ctypes.byref(self.d_out), self.host_out.nbytes), "cudaMalloc")
        self.bindings = [int(self.d_in.value) if n == self.inp else int(self.d_out.value) for n in names]
        self.name = f"TensorRT {trt.__version__} ({Path(path).name})"

    @staticmethod
    def _check(code: int, what: str) -> None:
        if code:
            raise RuntimeError(f"{what} failed with CUDA error {code}")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, np.float32)
        self._check(self.cuda.cudaMemcpy(self.d_in, x.ctypes.data_as(ctypes.c_void_p), x.nbytes, 1), "copy to device")
        if not self.ctx.execute_v2(self.bindings):
            raise RuntimeError("TensorRT execute failed")
        self._check(self.cuda.cudaMemcpy(self.host_out.ctypes.data_as(ctypes.c_void_p), self.d_out, self.host_out.nbytes, 2),
                    "copy to host")
        return self.host_out[0]


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    px, py = (size - nw) / 2, (size - nh) / 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = round(py - 0.1), round(px - 0.1)
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)      # NCHW float32 RGB, done in C++
    return x, r, left, top


def decode(out: np.ndarray, r: float, left: float, top: float, shape, conf: dict[str, float], iou: float = 0.7) -> list[dict]:
    scores = out[4:]
    cls = scores.argmax(0)
    sc = scores[cls, np.arange(scores.shape[1])]
    keep = sc >= np.array([conf[c] for c in CLASSES], np.float32)[cls]
    if not keep.any():
        return []
    cx, cy, w, h = out[:4, keep]
    cls, sc = cls[keep], sc[keep]
    xywh = np.stack([cx - w / 2, cy - h / 2, w, h], 1)
    shifted = xywh.copy()
    shifted[:, :2] += cls[:, None] * 4096.0                      # class-aware NMS: boxes of two classes never overlap
    idx = np.array(cv2.dnn.NMSBoxes(shifted.tolist(), sc.tolist(), 0.0, iou)).reshape(-1)
    H, W = shape[:2]
    dets = []
    for i in idx:
        x1, y1 = (xywh[i, 0] - left) / r, (xywh[i, 1] - top) / r
        x2, y2 = x1 + xywh[i, 2] / r, y1 + xywh[i, 3] / r
        dets.append({"cls": CLASSES[int(cls[i])], "conf": float(sc[i]),
                     "box": [float(np.clip(x1, 0, W)), float(np.clip(y1, 0, H)), float(np.clip(x2, 0, W)), float(np.clip(y2, 0, H))]})
    return dets


def analyse(dets: list[dict]) -> dict[str, list[dict]]:
    """Alert rules, same as scripts/safety_demo.py."""
    by: dict[str, list[dict]] = {}
    for d in dets:
        by.setdefault(d["cls"], []).append(d)
    heads = by.get("hardhat", []) + by.get("no_hardhat", [])
    alerts = {"fire": by.get("fire", []), "smoke": by.get("smoke", []), "no_hardhat": by.get("no_hardhat", []), "using_phone": []}
    for ph in by.get("phone", []):
        b = ph["box"]
        c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        near_head = any(((c[0] - (h["box"][0] + h["box"][2]) / 2) ** 2 + (c[1] - (h["box"][1] + h["box"][3]) / 2) ** 2) ** 0.5
                        < 1.5 * (h["box"][3] - h["box"][1]) for h in heads)
        in_person = any(p["box"][0] <= c[0] <= p["box"][2] and p["box"][1] <= c[1] <= p["box"][3] for p in by.get("person", []))
        if near_head or in_person:
            alerts["using_phone"].append(ph)
    return alerts


def draw(frame, dets, active, fps=None):
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        col = COLORS[d["cls"]]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.putText(frame, f"{d['cls']} {d['conf']:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    for i, a in enumerate(active):
        cv2.putText(frame, f"ALERT: {a}", (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    if fps:
        cv2.putText(frame, f"{fps:.0f} fps", (frame.shape[1] - 110, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


def open_source(src: str, width: int, height: int):
    if src == "csi":
        pipe = (f"nvarguscamerasrc ! video/x-raw(memory:NVMM),width={width},height={height},framerate=30/1 ! "
                "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1 max-buffers=1")
        return cv2.VideoCapture(pipe, cv2.CAP_GSTREAMER)
    return cv2.VideoCapture(int(src) if src.isdigit() else src)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=".engine (TensorRT) or .onnx")
    ap.add_argument("--backend", choices=["trt", "onnx"], default=None, help="default: by the file extension")
    ap.add_argument("--source", required=True, help="image, folder of images, video file, camera index, or 'csi'")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=None, help="one threshold for every class (default: per-class table)")
    ap.add_argument("--min-frames", type=int, default=15, help="video: frames a condition must hold before the alert shows")
    ap.add_argument("--frames", type=int, default=0, help="video / camera: stop after this many frames")
    ap.add_argument("--out", default=None, help="folder for annotated images or video")
    ap.add_argument("--report", default=None, help="JSON with every detection and a summary")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()

    backend = args.backend or ("trt" if args.model.endswith((".engine", ".plan")) else "onnx")
    net = (TrtBackend if backend == "trt" else OnnxBackend)(args.model, args.imgsz)
    conf = {c: args.conf for c in CLASSES} if args.conf is not None else CONF
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    t_pre = t_net = t_post = 0.0
    n = 0
    items, alert_count, class_count, conf_sum = [], Counter(), Counter(), 0.0

    def run(frame):
        nonlocal t_pre, t_net, t_post, n, conf_sum
        a = time.perf_counter()
        x, r, left, top = letterbox(frame, args.imgsz)
        b = time.perf_counter()
        raw = net(x)
        c = time.perf_counter()
        dets = decode(raw, r, left, top, frame.shape, conf)
        d = time.perf_counter()
        if n >= 5:   # the first frames include warm-up
            t_pre += b - a; t_net += c - b; t_post += d - c
        n += 1
        class_count.update(x["cls"] for x in dets)
        conf_sum += sum(x["conf"] for x in dets)
        return dets

    src = Path(args.source)
    is_stream = args.source == "csi" or args.source.isdigit() or src.suffix.lower() in VIDEO_EXT
    start = time.perf_counter()
    if is_stream:
        cap = open_source(args.source, args.width, args.height)
        if not cap.isOpened():
            raise SystemExit(f"cannot open {args.source}")
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        writer, streak, last = None, Counter(), time.perf_counter()
        while not args.frames or n < args.frames:
            ok, frame = cap.read()
            if not ok:
                break
            dets = run(frame)
            alerts = analyse(dets)
            for k, v in alerts.items():
                streak[k] = streak[k] + 1 if v else 0
            active = [k for k in alerts if streak[k] >= args.min_frames]
            alert_count.update(active)
            if active:
                items.append({"frame": n - 1, "time_s": round((n - 1) / fps_in, 2), "alerts": active})
            if out:
                now = time.perf_counter()
                draw(frame, dets, active, 1 / max(1e-6, now - last)); last = now
                if writer is None:
                    writer = cv2.VideoWriter(str(out / "alerts.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, frame.shape[1::-1])
                writer.write(frame)
        cap.release()
        if writer is not None:
            writer.release()
    else:
        files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
        for f in files:
            frame = cv2.imread(str(f))
            if frame is None:
                continue
            dets = run(frame)
            active = [k for k, v in analyse(dets).items() if v]
            alert_count.update(active)
            items.append({"image": f.name, "alerts": active,
                          "dets": [{"cls": d["cls"], "conf": round(d["conf"], 4), "box": [round(v, 1) for v in d["box"]]} for d in dets]})
            if out:
                cv2.imwrite(str(out / f.name), draw(frame, dets, active))
    wall = time.perf_counter() - start
    m = max(1, n - 5)
    summary = {"backend": net.name, "imgsz": args.imgsz, "thresholds": conf, "frames": n,
               "boxes": int(sum(class_count.values())), "confidence_sum": round(conf_sum, 3),
               "boxes_by_class": {c: class_count[c] for c in CLASSES}, "alerts": dict(alert_count),
               "ms_per_frame": {"preprocess": round(t_pre / m * 1000, 2), "inference": round(t_net / m * 1000, 2),
                                "postprocess": round(t_post / m * 1000, 2)},
               "fps_model_pipeline": round(m / max(1e-9, t_pre + t_net + t_post), 1),
               "fps_wall_including_io": round(n / max(1e-9, wall), 1)}
    print(json.dumps(summary, indent=1))
    if args.report:
        Path(args.report).write_text(json.dumps({"summary": summary, "items": items}, indent=1))


if __name__ == "__main__":
    main()
