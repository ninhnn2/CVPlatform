"""RKNN export. The conversion itself needs rknn-toolkit2 (another Python) and is skipped without it."""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from training_engine import rockchip
from training_engine.datasets import Manifest
from training_engine.exporters import ExportOptions, export_model
from training_engine.registry import get_model


def _logit(p):
    return np.log(p / (1 - p))


def _raw(objects, nc=2, strides=(8, 16), size=(64, 96), reg_max=16):
    """Head outputs of a detector that sees exactly these: (stride index, cell x, cell y, class, score, (l, t, r, b) in cells)."""
    out = []
    for k, s in enumerate(strides):
        h, w = size[0] // s, size[1] // s
        box, cls = np.zeros((4 * reg_max, h, w), np.float32), np.full((nc, h, w), -9.0, np.float32)
        for si, x, y, c, score, ltrb in objects:
            if si == k:
                cls[c, y, x] = _logit(score)
                for side, d in enumerate(ltrb):
                    box[side * reg_max + int(d), y, x] = 40.0
        out += [box, cls]
    return out


def test_decode_boxes_scores_and_nms():
    d = rockchip.decode(_raw([(0, 4, 3, 1, .9, (2, 1, 2, 1)), (0, 5, 3, 1, .6, (3, 1, 1, 1)),   # the same thing twice
                              (0, 4, 4, 0, .8, (2, 2, 2, 0)), (1, 1, 1, 0, .2, (1, 1, 1, 1))]), [8, 16])
    assert len(d) == 2                                   # duplicate suppressed, other class kept, weak one dropped
    np.testing.assert_allclose(d[0], [20, 20, 52, 36, .9, 1], atol=1e-4)
    np.testing.assert_allclose(d[1], [20, 20, 52, 36, .8, 0], atol=1e-4)
    assert rockchip.decode(_raw([]), [8, 16]).shape == (0, 6)


def test_decode_matches_ultralytics():
    from ultralytics.nn.tasks import DetectionModel
    torch.manual_seed(0)
    net = DetectionModel("yolov8n.yaml", nc=3, verbose=False).eval()
    x = torch.rand(1, 3, 64, 96)
    with torch.no_grad():
        ref = net(x)[0][0].numpy()                       # cx, cy, w, h, scores per cell
        raw = [o[0].numpy() for o in rockchip._RawHead(net)(x)]
    d = rockchip.decode(raw, [8, 16, 32], conf=1e-6, iou=1.0)
    ref = ref[:, np.argsort(-ref[4:].max(0), kind="stable")]
    assert len(d) == ref.shape[1] == 12 * 8 + 6 * 4 + 3 * 2
    np.testing.assert_allclose(d[:, 4], ref[4:].max(0), atol=1e-5)
    xyxy = np.stack([ref[0] - ref[2] / 2, ref[1] - ref[3] / 2, ref[0] + ref[2] / 2, ref[1] + ref[3] / 2], 1)
    np.testing.assert_allclose(d[0, :4], xyxy[0], atol=1e-2)


def test_agreement_counts_both_directions():
    a, b = np.array([[0, 0, 10, 10, .9, 0], [50, 50, 60, 60, .8, 0]]), np.array([[0, 0, 10, 11, .5, 0]])
    r = rockchip.agreement([a], [b])
    assert (r["kept"], r["confirmed"], r["boxes_float"], r["boxes_rknn"]) == (.5, 1.0, 2, 1)
    assert rockchip.agreement([a], [b * [1, 1, 1, 1, 1, 0] + [0, 0, 0, 0, 0, 1]])["kept"] == 0      # another class
    assert rockchip.agreement([a[:0]], [b[:0]])["kept"] is None


def test_letterbox_keeps_the_shape():
    im = rockchip.letterbox(Image.new("RGB", (1920, 1080), (255, 0, 0)), 384, 640)
    assert im.shape == (384, 640, 3) and im.dtype == np.uint8
    assert (im[:12] == 114).all() and (im[-12:] == 114).all() and (im[12:-12] == [255, 0, 0]).all()


def test_what_can_be_exported(monkeypatch):
    det = {"task": "detection"}
    assert rockchip.unsupported_reason({**det, "architecture": "yolov8n"}) is None
    assert "yolo26n" in rockchip.unsupported_reason({**det, "architecture": "yolo26n"})
    assert "detection" in rockchip.unsupported_reason({"task": "classification", "architecture": "resnet18"})
    monkeypatch.setenv("CNN_PLATFORM_RKNN_PYTHON", "/nowhere/python")
    assert rockchip.info()["available"] is False and "/nowhere/python" in rockchip.info()["reason"]
    assert get_model("yolov8n").tags == ("yolov8n",)


@pytest.fixture(scope="module")
def detector(tmp_path_factory):
    """An untrained YOLOv8n with two classes, stored like a finished training job, and its dataset."""
    from ultralytics import YOLO
    d = tmp_path_factory.mktemp("rk")
    rng = np.random.default_rng(0)
    splits = {}
    for split, n in (("train", 6), ("val", 2)):
        (d / "images" / split).mkdir(parents=True)
        splits[split] = []
        for i in range(n):
            cv2.imwrite(str(d / "images" / split / f"{i}.png"), rng.integers(0, 255, (90, 160, 3), np.uint8))
            splits[split].append([f"images/{split}/{i}.png", 0])
    (d / "manifest.json").write_text(json.dumps({"root": str(d), "task": "detection", "format": "yolo",
                                                 "classes": ["person", "face"], "splits": splits}))
    from ultralytics.nn.tasks import DetectionModel
    y = YOLO("yolov8n.yaml")
    y.model = DetectionModel("yolov8n.yaml", nc=2, verbose=False)
    y.save(str(d / "best.pt"))
    torch.save({"weights_file": "best.pt", "metadata": {"task": "detection", "architecture": "yolov8n", "num_classes": 2,
                                                        "class_names": ["person", "face"], "input_size": [3, 160, 160]}}, d / "best.pth")
    assert Manifest.load(d / "manifest.json").counts()["train"] == 6
    return d


def test_export_refuses_what_cannot_work(detector, tmp_path):
    def export(**kw):
        return export_model(detector / "best.pth", tmp_path, ExportOptions(format="rknn", **kw), manifest_path=detector / "manifest.json")
    with pytest.raises(ValueError, match="multiples of 32"):
        export(image_size=100)
    with pytest.raises(ValueError, match="INT8 only"):
        export(quantize=False)
    with pytest.raises(ValueError, match="unknown Rockchip platform"):
        export(target_platform="rk9999")


def test_onnx_export_of_a_rectangle(detector, tmp_path):
    r = export_model(detector / "best.pth", tmp_path, ExportOptions(format="onnx", image_size=160, image_height=96, dynamic_batch=False))
    assert r["validation"]["passed"], r["validation"]
    assert r["metadata"]["input_size"] == [3, 96, 160] and r["validation"]["output_shape"] == [1, 6, 20 * 12 + 10 * 6 + 5 * 3]


@pytest.mark.skipif(not rockchip.info()["available"], reason="rknn-toolkit2 is not installed")
def test_rknn_export(detector, tmp_path):
    r = export_model(detector / "best.pth", tmp_path, ExportOptions(format="rknn", image_size=160, image_height=96, calibration_images=4),
                     name="cam", manifest_path=detector / "manifest.json")
    assert os.path.basename(r["path"]) == "cam-rv1106.rknn" and r["size_bytes"] > 1_000_000
    assert r["validation"]["passed"] and r["validation"]["max_abs_diff"] < 1e-3 and not r["validation"]["enough_boxes"]
    e = json.loads((tmp_path / "cam-rv1106.rknn.metadata.json").read_text())["export"]
    assert [(o["name"], o["channels"], o["height"], o["width"]) for o in e["outputs"]][:2] == [("box0", 64, 12, 20), ("cls0", 2, 12, 20)]
    assert e["calibration_images"] == 4 and not [p for p in tmp_path.iterdir() if p.is_dir()]     # no leftovers
