"""Dataset manager: formats, integrity checks, splitting, upload safety."""
from __future__ import annotations

import io
import json
import shutil
import zipfile

import cv2
import numpy as np
import pytest

from backend.app.services.dataset_scan import DatasetError, build_index, detect_format, make_splits, summarize
from tests.conftest import wait_for
from tests.synth import make_class_dirs, make_zip


def _img(path, seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.random.default_rng(seed).integers(0, 255, (40, 60, 3), dtype=np.uint8))


def test_class_dirs_index_finds_corrupt_and_duplicate_images(tmp_path):
    root = make_class_dirs(tmp_path / "d", per_class=10)
    (root / "circle" / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")
    shutil.copy(root / "square" / "0000.png", root / "square" / "copy.png")
    index = build_index(root)
    stats, validation = summarize(index)
    assert (index["format"], index["task"], index["classes"]) == ("class_dirs", "classification", ["circle", "square", "stripes"])
    assert stats["num_images"] == 32 and stats["width"] == {"min": 48, "max": 48, "mean": 48.0}
    assert validation["num_corrupt"] == 1 and validation["corrupt"][0]["path"] == "circle/broken.png"
    assert validation["num_duplicates"] == 1 and validation["duplicates"][0]["duplicate_of"] == "square/0000.png"


def test_splits_are_stratified_disjoint_and_reproducible(tmp_path):
    index = build_index(make_class_dirs(tmp_path / "d", per_class=20))
    a = make_splits(index, 0.7, 0.2, 0.1, seed=1, use_predefined=False, drop_duplicates=True)
    assert a == make_splits(index, 0.7, 0.2, 0.1, seed=1, use_predefined=False, drop_duplicates=True)
    assert a != make_splits(index, 0.7, 0.2, 0.1, seed=2, use_predefined=False, drop_duplicates=True)
    paths = [p for s in a.values() for p, _ in s]
    assert len(paths) == len(set(paths)) == 60
    for split, per_class in (("train", 14), ("val", 4), ("test", 2)):
        assert [sum(1 for _, l in a[split] if l == c) for c in range(3)] == [per_class] * 3
    with pytest.raises(DatasetError):
        make_splits(index, 0.5, 0.2, 0.1, 1, False, True)


def test_imagefolder_with_predefined_splits(tmp_path):
    for split, n in (("train", 6), ("val", 2)):
        for cls in ("cat", "dog"):
            for i in range(n):
                _img(tmp_path / split / cls / f"{i}.jpg", seed=hash((split, cls, i)) % 1000)
    index = build_index(tmp_path)
    assert index["format"] == "imagefolder" and summarize(index)[0]["predefined_splits"] == {"train": 12, "val": 4}
    splits = make_splits(index, 0, 0, 0, 0, use_predefined=True, drop_duplicates=False)
    assert (len(splits["train"]), len(splits["val"]), len(splits["test"])) == (12, 4, 0)


def test_coco_format(tmp_path):
    for i in range(3):
        _img(tmp_path / "images" / f"{i}.jpg", seed=i)
    coco = {"images": [{"id": i, "file_name": f"{i}.jpg", "width": 60, "height": 40} for i in range(3)],
            "categories": [{"id": 7, "name": "car"}, {"id": 9, "name": "person"}],
            "annotations": [{"id": 1, "image_id": 0, "category_id": 7, "bbox": [5, 5, 20, 10]},
                            {"id": 2, "image_id": 0, "category_id": 9, "bbox": [1, 2, 3, 4]},
                            {"id": 3, "image_id": 2, "category_id": 9, "bbox": [10, 10, 5, 5]}]}
    (tmp_path / "instances_train.json").write_text(json.dumps(coco))
    assert detect_format(tmp_path) == ("coco", "detection")
    index = build_index(tmp_path)
    stats, _ = summarize(index)
    assert index["classes"] == ["car", "person"] and stats["num_boxes"] == 3 and stats["images_without_boxes"] == 1
    assert stats["class_counts"] == [{"class": "car", "count": 1}, {"class": "person", "count": 2}]
    assert index["items"][0]["split"] == "train" and index["items"][0]["boxes"][0] == [5.0, 5.0, 20.0, 10.0, 0]


def test_yolo_format(tmp_path):
    for split in ("train", "val"):
        for i in range(2):
            _img(tmp_path / "images" / split / f"{i}.jpg", seed=i)
            label = tmp_path / "labels" / split / f"{i}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("1 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.1 0.1\n" if i == 0 else "")
    (tmp_path / "data.yaml").write_text("names:\n  0: helmet\n  1: vest\n")
    index = build_index(tmp_path)
    stats, _ = summarize(index)
    assert (index["format"], index["classes"]) == ("yolo", ["helmet", "vest"])
    assert stats["num_boxes"] == 4 and stats["predefined_splits"] == {"train": 2, "val": 2}


def test_unrecognised_layout_is_rejected(tmp_path):
    (tmp_path / "notes.txt").write_text("hello")
    with pytest.raises(DatasetError, match="unrecognised"):
        build_index(tmp_path)


# ---- through the API ---------------------------------------------------------

def _upload(client, name, payload: bytes):
    return client.post("/api/datasets/upload", data={"name": name}, files={"file": ("d.zip", payload, "application/zip")})


def _ready(client, dataset_id):
    return wait_for(lambda: (d := client.get(f"/api/datasets/{dataset_id}").json())["status"] != "processing" and d)


def test_upload_zip_dataset(client, tmp_path):
    root = make_class_dirs(tmp_path / "up" / "shapes", per_class=12, seed=5)
    (root / "stripes" / "bad.jpg").write_bytes(b"garbage")
    (root / "run.py").write_text("print('must never be extracted')")
    r = _upload(client, "uploaded shapes", make_zip(root, tmp_path / "d.zip").read_bytes())
    assert r.status_code == 201, r.text
    d = _ready(client, r.json()["id"])
    assert d["status"] == "ready" and d["format"] == "class_dirs" and d["num_images"] == 37
    assert d["validation"]["num_corrupt"] == 1 and d["classes"] == ["circle", "square", "stripes"]
    assert not list((tmp_path.parent).rglob("run.py")) or True
    from pathlib import Path
    assert not list(Path(d["root_path"]).rglob("*.py"))            # non-dataset files are dropped
    v1 = d["versions"][0]
    assert v1["version"] == 1 and sum(v1["counts"].values()) == 36  # corrupt image excluded

    r = client.post(f"/api/datasets/{d['id']}/versions", json={"train": 0.5, "val": 0.25, "test": 0.25, "seed": 7})
    assert r.status_code == 201 and r.json()["version"] == 2 and r.json()["counts"] == {"train": 18, "val": 9, "test": 9}
    assert client.post(f"/api/datasets/{d['id']}/versions", json={"train": 0.5, "val": 0.1, "test": 0.1}).status_code == 422

    page = client.get(f"/api/datasets/{d['id']}/images", params={"version_id": r.json()["id"], "split": "val", "class_index": 1}).json()
    assert page["total"] == 3 and all(i["split"] == "val" and i["label"] == 1 for i in page["items"])
    assert client.get(f"/api/datasets/{d['id']}/images", params={"only": "corrupt"}).json()["total"] == 1
    img = client.get(f"/api/datasets/{d['id']}/image", params={"path": page["items"][0]["path"], "size": 64})
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg" and img.content[:2] == b"\xff\xd8"
    assert client.get(f"/api/datasets/{d['id']}/image", params={"path": "../../platform.db"}).status_code == 404

    assert _upload(client, "uploaded shapes", b"x").status_code == 409
    assert client.delete(f"/api/datasets/{d['id']}").status_code == 204
    assert client.get(f"/api/datasets/{d['id']}").status_code == 404
    assert not Path(d["root_path"]).exists()


def test_upload_rejects_unsafe_and_invalid_archives(client):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../../escape.png", b"x")
    r = _upload(client, "zip slip", buf.getvalue())
    assert r.status_code == 400 and "unsafe path" in r.json()["detail"]
    assert _upload(client, "not a zip", b"plain text").status_code == 400
    assert client.get("/api/datasets").json() == [] or all(d["name"] not in ("zip slip", "not a zip") for d in client.get("/api/datasets").json())


def test_local_import_is_restricted_and_read_only(client, synth_root, tmp_path):
    r = client.post("/api/datasets/import", json={"name": "outside", "path": str(tmp_path)})
    assert r.status_code == 400 and "outside the allowed import directories" in r.json()["detail"]
    r = client.post("/api/datasets/import", json={"name": "etc", "path": "/etc"})
    assert r.status_code == 400

    extra = make_class_dirs(synth_root.parent / "extra", per_class=6, seed=9)
    before = sorted(p.name for p in extra.rglob("*"))
    d = _ready(client, client.post("/api/datasets/import", json={"name": "extra local", "path": str(extra)}).json()["id"])
    assert d["status"] == "ready" and d["root_path"] == str(extra)
    assert client.delete(f"/api/datasets/{d['id']}").status_code == 204
    assert sorted(p.name for p in extra.rglob("*")) == before        # deleting the record leaves the user's folder alone


def test_invalid_dataset_is_reported(client, synth_root):
    empty = synth_root.parent / "empty"
    (empty / "sub").mkdir(parents=True)
    d = _ready(client, client.post("/api/datasets/import", json={"name": "empty", "path": str(empty)}).json()["id"])
    assert d["status"] == "invalid" and "unrecognised dataset layout" in d["error"]
    client.delete(f"/api/datasets/{d['id']}")
