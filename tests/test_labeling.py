"""Auto labelling and label QA: import images -> run a model -> review, correct, approve -> export a YOLO dataset.

The model is tests/fake_provider.py, loaded through the same plugin hook and run by the same worker
process as a real detector."""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_providers import ProviderError, create_provider, list_providers
from ai_providers.base import Detection, clip_box, nms
from backend.app.services.labeling import iou
from tests.conftest import train_body, wait_for

N = 12
# the bright rectangle of image i, in pixels of a 160x120 image: x1, y1, x2, y2
RECT = [(20 + 5 * i, 30 + 2 * i, 80 + 5 * i, 90 + 2 * i) for i in range(N)]
W, H = 160, 120


@pytest.fixture(scope="module")
def images_root(workdir) -> Path:
    root = workdir / "imports" / "parts"
    root.mkdir(parents=True)
    rng = np.random.default_rng(3)
    for i, (x1, y1, x2, y2) in enumerate(RECT):
        img = rng.integers(0, 90, (H, W, 3), dtype=np.uint8)
        img[y1:y2, x1:x2] = 255
        cv2.imwrite(str(root / f"part_{i:02d}.png"), img)
    return root


@pytest.fixture(scope="module")
def raw_dataset(client, images_root):
    os.environ["CNN_PLATFORM_PROVIDER_PLUGINS"] = "tests.fake_provider"
    r = client.post("/api/datasets/import", json={"name": "parts-raw", "path": str(images_root)})
    assert r.status_code == 201, r.text
    d = wait_for(lambda: (x := client.get(f"/api/datasets/{r.json()['id']}").json())["status"] != "processing" and x)
    assert (d["status"], d["format"], d["task"], d["num_images"]) == ("ready", "images", "unlabeled", N), d
    return d


@pytest.fixture(scope="module")
def project(client, raw_dataset):
    r = client.post("/api/labeling/projects", json={"name": "parts", "dataset_id": raw_dataset["id"], "classes": ["part"]})
    assert r.status_code == 201, r.text
    assert r.json()["images"]["total"] == N
    return r.json()


def _run(client, project, checkpoint, classes, **kw):
    r = client.post(f"/api/labeling/projects/{project['id']}/autolabel",
                    json={"provider": "fake", "checkpoint": checkpoint, "classes": classes, "device": "cpu", **kw})
    assert r.status_code == 202, r.text
    assert r.json()["status"] == "queued"            # inference never runs inside the request
    return wait_for(lambda: (j := client.get(f"/api/labeling/jobs/{r.json()['id']}").json())["status"]
                    in ("completed", "failed", "stopped") and j)


def _images(client, project, **params):
    return client.get(f"/api/labeling/projects/{project['id']}/images", params={"limit": 500, **params}).json()


def _image(client, image_id):
    return client.get(f"/api/labeling/images/{image_id}").json()


# ---- pieces --------------------------------------------------------------------

def test_box_helpers():
    assert iou((0, 0, 1, 1), (0, 0, 1, 1)) == pytest.approx(1)
    assert iou((0, 0, .5, .5), (.5, .5, 1, 1)) == 0
    assert iou((0, 0, .5, 1), (.25, 0, .75, 1)) == pytest.approx(1 / 3)
    assert clip_box(-0.2, 0.1, 1.4, 0.9) == (0.0, 0.1, 1.0, 0.9)
    kept = nms([Detection("a", .9, (0, 0, .5, .5)), Detection("a", .6, (.01, 0, .5, .5)), Detection("a", .5, (.6, .6, 1, 1))], 0.5)
    assert [d.score for d in kept] == [.9, .5]


def test_provider_registry(raw_dataset):
    infos = {p.key: p for p in list_providers()}
    assert {"yolo26", "yolo11", "yolov8", "rtdetr", "fasterrcnn", "grounding_dino", "owl", "trained", "fake"} <= set(infos)
    assert infos["grounding_dino"].vocabulary == "open" and infos["yolo26"].vocabulary == "fixed"
    assert all(p.license and p.weights_source for p in infos.values())   # licence is always stated
    assert infos["yolo26"].classes[0] == "person" and len(infos["yolo26"].classes) == 80 and infos["owl"].classes == []
    assert all(isinstance(p.classes, list) and isinstance(p.notes, str) and p.checkpoints is not None for p in infos.values())
    for p in infos.values():                                             # unavailable ones say why
        assert p.available or p.unavailable_reason
    with pytest.raises(ProviderError, match="unknown model provider"):
        create_provider("nope")
    fake = create_provider("fake")
    fake.load_model("exact")
    assert fake.get_model_info()["num_classes"] == 2


def test_unlabeled_dataset_cannot_be_trained_on(client, raw_dataset):
    body = train_body(raw_dataset["versions"][0]["id"], "x") if raw_dataset["versions"] else None
    if body:
        r = client.post("/api/training/start", json=body)
        assert r.status_code == 422 and "no labels yet" in str(r.json())


# ---- the workflow --------------------------------------------------------------

def test_providers_endpoint_lists_models_with_availability(client, project):
    provs = {p["key"]: p for p in client.get("/api/labeling/providers").json()}
    assert provs["fake"]["available"] and provs["fake"]["classes"] == ["blob", "speck"]
    assert not provs["trained"]["available"] and "trained" in provs["trained"]["unavailable_reason"]


def test_autolabel_writes_auto_generated_boxes(client, project):
    job = _run(client, project, "exact", [{"source": "blob", "target": "part"}])
    assert (job["status"], job["processed"], job["total"], job["num_boxes"], job["num_failed"]) == ("completed", N, N, N, 0)
    listed = _images(client, project)
    assert listed["total"] == N and all(i["num_boxes"] == 1 and i["status"] == "unreviewed" for i in listed["items"])
    for item in listed["items"]:
        img = _image(client, item["id"])
        (a,) = img["annotations"]
        i = int(Path(img["path"]).stem.split("_")[1])
        x1, y1, x2, y2 = RECT[i]
        assert a["box"] == pytest.approx([x1 / W, y1 / H, x2 / W, y2 / H], abs=1e-6)
        assert (a["status"], a["source"], a["model_name"], a["model_version"]) == ("AUTO_GENERATED", "model", "fake", "exact")
        assert a["confidence"] == pytest.approx(0.9)


def test_a_second_model_confirms_instead_of_duplicating(client, project):
    job = _run(client, project, "shifted", [{"source": "blob", "target": "part"}], scope="all")
    assert job["status"] == "completed" and job["num_boxes"] == 0     # every box matched an existing one
    img = _image(client, _images(client, project)["items"][0]["id"])
    (a,) = img["annotations"]
    assert a["model_version"] == "exact" and a["agreed_by"] == ["fake:shifted"]
    cmp = {m["model"]: m for m in client.get(f"/api/labeling/projects/{project['id']}/compare").json()["models"]}
    assert cmp["fake:exact"]["proposed"] == N and cmp["fake:exact"]["confirmed_by_other"] == N
    assert cmp["fake:shifted"]["proposed"] == 0 and cmp["fake:shifted"]["confirms_others"] == N


def test_low_confidence_boxes_are_flagged_and_put_first(client, project):
    job = _run(client, project, "noisy", [{"source": "blob", "target": "part"}, {"source": "speck", "target": "speck"}],
               scope="all", conf=0.1, limit=4)
    assert job["status"] == "completed" and job["total"] == 4 and job["num_boxes"] == 4
    assert client.get(f"/api/labeling/projects/{project['id']}").json()["classes"] == ["part", "speck"]   # appended
    flagged = _images(client, project, flag="low_confidence")
    assert flagged["total"] == 4
    queue = _images(client, project, status="unreviewed")["items"]
    assert [i["id"] for i in queue[:4]] != [] and {i["id"] for i in queue[:4]} == {i["id"] for i in flagged["items"]}
    assert queue[0]["priority"] >= queue[-1]["priority"]


def test_a_model_without_the_class_fails_with_the_reason(client, project):
    job = _run(client, project, "exact", [{"source": "forklift", "target": "part"}])
    assert job["status"] == "failed" and "forklift" in job["error"]
    r = client.post(f"/api/labeling/projects/{project['id']}/autolabel",
                    json={"provider": "nope", "checkpoint": "x", "classes": [{"source": "a", "target": "b"}]})
    assert r.status_code == 422


def test_bulk_reject_by_confidence_and_rejected_boxes_do_not_come_back(client, project):
    r = client.post(f"/api/labeling/projects/{project['id']}/annotations/bulk", json={"action": "REJECTED", "max_confidence": 0.3})
    assert r.status_code == 200 and r.json()["changed"] == 4
    assert _images(client, project, flag="low_confidence")["total"] == 0
    job = _run(client, project, "noisy", [{"source": "speck", "target": "speck"}], scope="all", conf=0.1)
    assert job["status"] == "completed"
    # the 4 images where a human rejected that box keep it rejected; only the other 8 get the proposal
    assert job["num_boxes"] == N - 4


def test_edit_approve_and_audit(client, project):
    item = _images(client, project, status="unreviewed", flag="low_confidence")["items"][0]
    img = _image(client, item["id"])
    part = next(a for a in img["annotations"] if a["class_index"] == 0)
    speck = next(a for a in img["annotations"] if a["class_index"] == 1 and a["status"] != "REJECTED")
    moved = [part["box"][0] + 0.03, part["box"][1], part["box"][2] + 0.03, part["box"][3]]
    body = {"annotations": [{"id": part["id"], "class_index": 0, "box": moved},        # corrected
                            {"class_index": 1, "box": [0.7, 0.7, 0.9, 0.95]}],         # drawn by hand; speck deleted
            "image_status": "approved"}
    r = client.put(f"/api/labeling/images/{img['id']}/annotations", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["status"] == "approved"
    live = [a for a in out["annotations"] if a["status"] != "REJECTED"]
    assert len(live) == 2 and all(a["status"] == "APPROVED" for a in live)
    drawn = next(a for a in live if a["class_index"] == 1)
    assert drawn["source"] == "human" and drawn["model_name"] is None
    kept = next(a for a in live if a["id"] == part["id"])
    assert kept["box"] == pytest.approx(moved) and kept["model_name"] == "fake"         # the origin is not rewritten
    actions = [h["action"] for h in out["history"]]
    assert {"create", "modify", "delete", "image_approved"} <= set(actions), actions
    assert out["changes"] == {"created": 1, "modified": 1, "deleted": 1}
    # a deleted model box stays on record as REJECTED, so the model's next run does not propose it again
    assert next(a for a in out["annotations"] if a["id"] == speck["id"])["status"] == "REJECTED"

    # nothing changed -> nothing logged
    before = client.get(f"/api/labeling/projects/{project['id']}/audit").json()["total"]
    same = {"annotations": [{"id": a["id"], "class_index": a["class_index"], "box": a["box"]} for a in live]}
    assert client.put(f"/api/labeling/images/{img['id']}/annotations", json=same).json()["changes"] == {}
    assert client.get(f"/api/labeling/projects/{project['id']}/audit").json()["total"] == before

    # an editor that still holds the state from before those edits cannot overwrite them
    stale = {"annotations": [{"id": part["id"], "class_index": 0, "box": part["box"]}], "revision": img["revision"]}
    r = client.put(f"/api/labeling/images/{img['id']}/annotations", json=stale)
    assert r.status_code == 409 and "changed somewhere else" in r.json()["detail"]
    now = _image(client, img["id"])
    assert now["revision"] != img["revision"] and next(a for a in now["annotations"] if a["id"] == part["id"])["box"] == pytest.approx(moved)
    fresh = {**same, "revision": now["revision"]}
    assert client.put(f"/api/labeling/images/{img['id']}/annotations", json=fresh).status_code == 200

    bad = {"annotations": [{"class_index": 9, "box": [0.1, 0.1, 0.2, 0.2]}]}
    assert client.put(f"/api/labeling/images/{img['id']}/annotations", json=bad).status_code in (400, 422)
    bad = {"annotations": [{"class_index": 0, "box": [0.5, 0.1, 0.5, 0.2]}]}             # no width
    assert client.put(f"/api/labeling/images/{img['id']}/annotations", json=bad).status_code in (400, 422)
    assert len([a for a in _image(client, img["id"])["annotations"] if a["status"] != "REJECTED"]) == 2   # refused edits change nothing


def test_an_approved_image_is_not_relabelled_by_default(client, project):
    approved = _images(client, project, status="approved")["items"]
    assert len(approved) == 1
    before = _image(client, approved[0]["id"])["annotations"]
    job = _run(client, project, "exact", [{"source": "blob", "target": "part"}])      # scope defaults to unreviewed
    assert job["total"] == N - 1
    assert _image(client, approved[0]["id"])["annotations"] == before


def test_export_writes_a_new_yolo_dataset_each_time(client, project):
    ids = [i["id"] for i in _images(client, project, status="unreviewed")["items"]]
    r = client.post(f"/api/labeling/projects/{project['id']}/review", json={"image_ids": ids[:7], "action": "approved"})
    assert r.status_code == 200
    r = client.post(f"/api/labeling/projects/{project['id']}/review", json={"image_ids": ids[7:8], "action": "rejected"})
    assert r.status_code == 200

    e1 = client.post(f"/api/labeling/projects/{project['id']}/export", json={"train": 0.75, "val": 0.25, "test": 0})
    assert e1.status_code == 201, e1.text
    e1 = e1.json()
    root = Path(e1["path"])
    assert root.name == "v1" and (root / "data.yaml").is_file()
    assert "names:" in (root / "data.yaml").read_text() and "part" in (root / "data.yaml").read_text()
    imgs = sorted(p for p in root.rglob("*.png"))
    labels = sorted(p for p in root.rglob("*.txt"))
    assert len(imgs) == 8 and len(labels) == 8                      # only approved images, never the rejected one
    for lab in labels:
        for line in lab.read_text().splitlines():
            cls, cx, cy, bw, bh = line.split()
            assert cls in ("0", "1") and all(0 <= float(v) <= 1 for v in (cx, cy, bw, bh))
    i = int(imgs[0].stem.split("_")[1])
    x1, y1, x2, y2 = RECT[i]
    rows = [l.split() for l in next(p for p in labels if p.stem == imgs[0].stem).read_text().splitlines()]
    part = next(r for r in rows if r[0] == "0")
    if float(part[1]) == pytest.approx((x1 + x2) / 2 / W, abs=1e-4):            # not the image that was hand-corrected
        assert [float(v) for v in part[1:]] == pytest.approx([(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H], abs=1e-4)

    ds = wait_for(lambda: (x := client.get(f"/api/datasets/{e1['dataset_id']}").json())["status"] != "processing" and x)
    assert (ds["status"], ds["format"], ds["task"], ds["num_images"], ds["classes"]) == ("ready", "yolo", "detection", 8, ["part", "speck"])
    assert ds["versions"][0]["counts"]["train"] == 6 and ds["versions"][0]["counts"]["val"] == 2

    stamp = {p: p.stat().st_mtime_ns for p in labels}
    e2 = client.post(f"/api/labeling/projects/{project['id']}/export", json={"train": 0.75, "val": 0.25, "test": 0,
                                                                              "include_unreviewed": True}).json()
    assert Path(e2["path"]).name == "v2" and e2["dataset_id"] != e1["dataset_id"]
    assert {p: p.stat().st_mtime_ns for p in labels} == stamp            # the first export is untouched
    assert len(list(Path(e2["path"]).rglob("*.png"))) == N - 1           # unreviewed included, rejected still out
    assert [e["number"] for e in client.get(f"/api/labeling/projects/{project['id']}/exports").json()] == [2, 1]

    z = client.get(f"/api/labeling/exports/{e1['id']}/download")
    assert z.status_code == 200
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert any(n.endswith("data.yaml") for n in names) and sum(n.endswith(".png") for n in names) == 8


def test_source_dataset_of_a_project_cannot_be_deleted(client, project, raw_dataset):
    assert client.delete(f"/api/datasets/{raw_dataset['id']}").status_code == 409


def test_detector_trains_on_the_exported_labels(client, project):
    """The last step of the loop: the exported dataset trains a real detector (needs local YOLO weights)."""
    src = Path(__file__).resolve().parents[1] / "storage" / "weights" / "yolo26n.pt"
    if not src.is_file():
        pytest.skip("yolo26n.pt is not in storage/weights (run an auto-label job with YOLO26 once to download it)")
    from backend.app.core.config import get_settings
    dst = get_settings().subdir("weights") / "yolo26n.pt"
    if not dst.exists():
        os.link(src, dst) if src.stat().st_dev == dst.parent.stat().st_dev else dst.write_bytes(src.read_bytes())
    export = client.get(f"/api/labeling/projects/{project['id']}/exports").json()[0]
    ds = client.get(f"/api/datasets/{export['dataset_id']}").json()
    body = {"dataset_version_id": ds["versions"][0]["id"],
            "config": {"experiment_name": "parts-det", "task": "detection", "monitor": "val_map50_95",
                       "model": {"architecture": "yolo26n", "pretrained": True}, "data": {"image_size": 160},
                       "epochs": 3, "batch_size": 4, "num_workers": 0, "device": "auto"}}
    r = client.post("/api/training/start", json=body)
    assert r.status_code == 201, r.text
    job = wait_for(lambda: (j := client.get(f"/api/training/jobs/{r.json()['id']}").json())["status"]
                   in ("completed", "failed", "stopped") and j, timeout=600)
    assert job["status"] == "completed", job["error"]
    assert [h["epoch"] for h in job["history"]] == [1, 2, 3]            # one record per epoch, no extra one
    assert all("val_map50_95" in h and "train_loss" in h for h in job["history"])
    provs = {p["key"]: p for p in client.get("/api/labeling/providers").json()}
    assert provs["trained"]["available"] and provs["trained"]["checkpoints"][0]["id"] == job["id"]   # usable as a labeller
