"""Integration and end-to-end tests through the HTTP API with real background training jobs."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import train_body, wait_for
from tests.synth import make_class_dirs, make_zip

TERMINAL = ("completed", "failed", "stopped")


def _job(client, job_id):
    return client.get(f"/api/training/jobs/{job_id}").json()


def _finished(client, job_id, timeout=240):
    return wait_for(lambda: (j := _job(client, job_id))["status"] in TERMINAL and j, timeout)


def _auto_evaluation(client, job_id):
    """The held-out evaluation of the best checkpoint starts right after a job completes."""
    def done():
        evs = client.get("/api/evaluation", params={"job_id": job_id}).json()
        return evs and evs[-1]["status"] in ("completed", "failed") and evs[-1]
    return wait_for(done)


@pytest.fixture(scope="module")
def dataset(client, synth_root):
    r = client.post("/api/datasets/import", json={"name": "shapes", "path": str(synth_root)})
    assert r.status_code == 201, r.text
    d = wait_for(lambda: (x := client.get(f"/api/datasets/{r.json()['id']}").json())["status"] != "processing" and x)
    assert d["status"] == "ready", d
    return d


@pytest.fixture(scope="module")
def version_id(dataset):
    return dataset["versions"][0]["id"]


@pytest.fixture(scope="module")
def completed_job(client, version_id):
    r = client.post("/api/training/start", json=train_body(version_id, "baseline", epochs=4))
    assert r.status_code == 201, r.text
    assert r.json()["status"] == "queued"          # the request returns before any training happens
    job = _finished(client, r.json()["id"])
    assert job["status"] == "completed", job["error"]
    return job


def test_system_endpoints(client):
    health = client.get("/api/system/health").json()
    assert health["status"] == "ok" and health["checks"]["database"]["ok"]
    res = client.get("/api/system/resources").json()
    assert res["ram_total_mb"] > 0 and res["cpu_count"] > 0 and 0 < res["disk_percent"] < 100
    assert "gpus" in client.get("/api/system/gpu").json()
    info = client.get("/api/system/info").json()
    assert info["capabilities"] == {"trainable_tasks": ["classification", "detection"], "export_formats": ["onnx", "pth", "rknn", "torchscript"]}


def test_model_zoo(client):
    zoo = client.get("/api/models").json()
    names = {m["name"] for m in zoo["models"]}
    assert {"lenet", "alexnet", "vgg16", "resnet18", "resnet34", "resnet50", "mobilenet_v2",
            "mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0", "simple_cnn"} <= names
    detail = client.get("/api/models/mobilenet_v2").json()
    assert detail["pretrained_available"] and client.get(f"/api/models/{detail['id']}").json() == detail
    stats = client.get("/api/models/mobilenet_v2/stats", params={"num_classes": 3, "image_size": 96, "freeze_backbone": True}).json()
    assert stats["trainable_params"] == 1280 * 3 + 3 < stats["total_params"] and stats["flops"] > 0
    assert client.get("/api/models/lenet/stats", params={"image_size": 16}).status_code == 422
    assert client.get("/api/models/nope").status_code == 404


def test_configuration_is_validated_before_launch(client, version_id):
    def errors(**overrides):
        r = client.post("/api/training/start", json=train_body(version_id, "bad", **overrides))
        assert r.status_code == 422, r.text
        d = r.json()["detail"]
        return " | ".join(d["errors"]) if isinstance(d, dict) else json.dumps(d)

    assert "unknown model architecture" in errors(model={"architecture": "resnet9000"})
    assert "val_map50_95" in errors(task="detection")
    assert "cannot be trained yet" in errors(task="segmentation")
    # a classification dataset cannot feed a detector
    assert "is a classification dataset" in errors(task="detection", monitor="val_map50_95", model={"architecture": "yolo26n"},
                            data={"image_size": 320})
    assert "image size >= 32" in errors(model={"architecture": "lenet"}, data={"image_size": 16})
    assert "no pretrained weights" in errors(model={"architecture": "simple_cnn", "pretrained": True})
    assert "FP16" in errors(amp="fp16")
    assert "greater than or equal to 1" in errors(epochs=0)
    assert "milestone" in errors(scheduler={"name": "multistep"})
    assert client.post("/api/training/validate", json=train_body(version_id, "ok")).json() == {"valid": True, "errors": []}
    assert all(j["name"] != "bad" for j in client.get("/api/training/jobs").json())


def test_training_job_runs_in_background_and_is_tracked(client, completed_job):
    job = completed_job
    h = job["history"]
    assert [r["epoch"] for r in h] == [1, 2, 3, 4] and job["progress"] == 1
    assert h[-1]["train_loss"] < h[0]["train_loss"]
    for key in ("train_loss", "val_loss", "val_accuracy", "val_precision", "val_recall", "val_f1", "lr", "epoch_time_s"):
        assert isinstance(h[0][key], float), key
    best = max(h, key=lambda r: r["val_accuracy"])
    assert job["best_metrics"]["val_accuracy"] == best["val_accuracy"]
    assert job["environment"]["torch"] and job["config"]["seed"] == 42
    out = Path(job["output_dir"])
    assert (out / "best.pth").exists() and (out / "last.pth").exists() and (out / "config.json").exists()
    assert list((out / "tensorboard").glob("events.out.tfevents.*"))


def test_realtime_events_over_websocket(client, completed_job):
    with client.websocket_connect(f"/ws/jobs/{completed_job['id']}") as ws:
        events = ws.receive_json()["events"]
    types = [e["type"] for e in events]
    assert types.count("epoch") == 4 and "progress" in types and "log" in types
    assert [e["status"] for e in events if e["type"] == "status"] == ["running", "completed"]
    polled = client.get(f"/api/training/jobs/{completed_job['id']}/events").json()
    assert polled["events"] == events and polled["offset"] > 0
    with client.websocket_connect("/ws/system") as ws:
        assert "cpu_percent" in ws.receive_json()


def test_mlflow_tracking(client, completed_job):
    import mlflow
    from backend.app.core.config import get_settings

    assert completed_job["mlflow_run_id"]
    mlflow.set_tracking_uri(get_settings().mlflow_uri)
    api = mlflow.MlflowClient()
    run = api.get_run(completed_job["mlflow_run_id"])
    assert run.info.status == "FINISHED" and run.data.params["model.architecture"] == "simple_cnn"
    assert run.data.params["optimizer.lr"] == "0.003" and run.data.tags["experiment_id"] == completed_job["experiment_id"]
    logged = api.get_metric_history(run.info.run_id, "val_accuracy")
    assert [m.value for m in sorted(logged, key=lambda m: m.step)] == [r["val_accuracy"] for r in completed_job["history"]]
    assert "training_duration_s" in run.data.metrics


def test_evaluation(client, completed_job):
    auto = _auto_evaluation(client, completed_job["id"])
    assert auto["status"] == "completed" and auto["split"] == "test"  # held-out report after training
    r = client.post("/api/evaluation/run", json={"job_id": completed_job["id"], "split": "val"})
    assert r.status_code == 202
    ev = wait_for(lambda: (e := client.get(f"/api/evaluation/{r.json()['id']}").json())["status"] in ("completed", "failed") and e)
    assert ev["status"] == "completed", ev["error"]
    m = ev["metrics"]
    cm = np.array(m["confusion_matrix"])
    assert cm.shape == (3, 3) and cm.sum() == m["num_samples"] == 24
    assert m["accuracy"] == pytest.approx(np.trace(cm) / 24)
    best = max(completed_job["history"], key=lambda r: r["val_accuracy"])
    assert m["accuracy"] == pytest.approx(best["val_accuracy"])      # best checkpoint reproduces its validation score
    assert len(m["roc_curves"]) == 3 and len(m["pr_curves"]) == 3 and len(m["per_class"]) == 3


def test_inference_on_uploaded_image(client, completed_job, synth_root):
    hits = 0
    for cls in ("circle", "square", "stripes"):
        data = (synth_root / cls / "0000.png").read_bytes()
        r = client.post("/api/evaluation/predict", data={"job_id": completed_job["id"], "top_k": "3"},
                        files={"file": ("x.png", data, "image/png")})
        assert r.status_code == 200, r.text
        preds = r.json()["predictions"]
        assert len(preds) == 3 and sum(p["probability"] for p in preds) == pytest.approx(1, abs=1e-4)
        hits += preds[0]["class"] == cls
    assert hits >= 2
    r = client.post("/api/evaluation/predict", data={"job_id": completed_job["id"]}, files={"file": ("x.png", b"nope", "image/png")})
    assert r.status_code == 422


def test_end_to_end_upload_train_evaluate_export_onnx_inference(client, tmp_path):
    """Upload -> configure -> train -> monitor -> evaluate -> register -> export ONNX -> ONNX Runtime inference."""
    import onnxruntime as ort

    root = make_class_dirs(tmp_path / "e2e" / "shapes2", per_class=30, seed=3)
    r = client.post("/api/datasets/upload", data={"name": "e2e shapes"},
                    files={"file": ("shapes.zip", make_zip(root, tmp_path / "s.zip").read_bytes(), "application/zip")})
    assert r.status_code == 201
    ds = wait_for(lambda: (d := client.get(f"/api/datasets/{r.json()['id']}").json())["status"] != "processing" and d)
    assert ds["status"] == "ready"

    body = train_body(ds["versions"][0]["id"], "e2e run", epochs=5)
    job_id = client.post("/api/training/start", json=body).json()["id"]
    seen = wait_for(lambda: _job(client, job_id)["current_epoch"] >= 1 and _job(client, job_id))
    assert seen["status"] in ("running", "completed")               # progress is visible while it trains
    job = _finished(client, job_id)
    assert job["status"] == "completed", job["error"]

    ev = _auto_evaluation(client, job_id)
    assert ev["status"] == "completed" and ev["summary"]["accuracy"] > 0.6

    reg = client.post("/api/models/register", json={"job_id": job_id, "name": "shape-classifier"})
    assert reg.status_code == 201 and reg.json()["version"] == 1
    model_id = reg.json()["id"]
    assert client.post("/api/models/register", json={"job_id": job_id, "name": "shape-classifier"}).json()["version"] == 2

    r = client.post(f"/api/models/{model_id}/export", json={"format": "onnx", "opset": 17, "dynamic_batch": True})
    assert r.status_code == 202
    art = wait_for(lambda: (a := client.get(f"/api/artifacts/{r.json()['id']}").json())["status"] in ("completed", "failed") and a)
    assert art["status"] == "completed", art["error"]
    assert art["validation"]["passed"] and art["validation"]["runtime"].startswith("onnxruntime")
    meta = art["metadata"]
    assert meta["class_names"] == ["circle", "square", "stripes"] and meta["num_classes"] == 3
    assert meta["experiment_id"] == job["experiment_id"] and meta["dataset_version"] == "e2e shapes v1"
    assert meta["input_size"] == [3, 48, 48] and meta["normalization"]["mean"]

    onnx_bytes = client.get(f"/api/artifacts/{art['id']}/download").content
    assert len(onnx_bytes) == art["size_bytes"]
    session = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    import cv2
    mean, std = np.array(meta["normalization"]["mean"], np.float32), np.array(meta["normalization"]["std"], np.float32)
    correct = 0
    samples = [(cls, root / cls / f"{i:04d}.png") for cls in meta["class_names"] for i in range(5)]
    for cls, path in samples:   # preprocessing rebuilt from the exported metadata alone
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        x = ((cv2.resize(img, (48, 48)).astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)[None]
        top = meta["class_names"][int(session.run(None, {"input": x})[0].argmax())]
        api_top = client.post("/api/evaluation/predict", data={"model_id": model_id},
                              files={"file": (path.name, path.read_bytes(), "image/png")}).json()["predictions"][0]["class"]
        assert top == api_top
        correct += top == cls
    assert correct / len(samples) > 0.6

    for fmt in ("torchscript", "pth"):
        a = client.post(f"/api/models/{model_id}/export", json={"format": fmt}).json()
        a = wait_for(lambda: (x := client.get(f"/api/artifacts/{a['id']}").json())["status"] in ("completed", "failed") and x)
        assert a["status"] == "completed" and a["validation"]["passed"], a
    assert len(client.get(f"/api/models/{model_id}/artifacts").json()) == 3
    assert client.patch(f"/api/registry/{model_id}", json={"stage": "production"}).json()["stage"] == "production"
    assert client.delete(f"/api/training/jobs/{job_id}").status_code == 409   # registry still depends on it


def test_stop_and_resume(client, version_id):
    job_id = client.post("/api/training/start", json=train_body(version_id, "long run", epochs=400)).json()["id"]
    wait_for(lambda: _job(client, job_id)["current_epoch"] >= 2)
    assert client.post(f"/api/training/jobs/{job_id}/stop").json()["status"] == "stopping"
    stopped = _finished(client, job_id)
    assert stopped["status"] == "stopped" and 2 <= stopped["current_epoch"] < 400
    assert client.post(f"/api/training/jobs/{job_id}/stop").status_code == 409

    assert client.post(f"/api/training/jobs/{job_id}/resume").json()["status"] == "queued"
    wait_for(lambda: _job(client, job_id)["current_epoch"] >= stopped["current_epoch"] + 2)
    client.post(f"/api/training/jobs/{job_id}/stop")
    final = _finished(client, job_id)
    epochs = [r["epoch"] for r in final["history"]]
    assert epochs == list(range(1, len(epochs) + 1))                 # continued, not restarted
    assert final["history"][:len(stopped["history"])] == stopped["history"]
    events = client.get(f"/api/training/jobs/{job_id}/events").json()["events"]
    assert any(e["type"] == "log" and "Resumed from checkpoint" in e["message"] for e in events)
    assert client.delete(f"/api/training/jobs/{job_id}").status_code == 204
    assert not Path(final["output_dir"]).exists()


def test_queued_job_can_be_cancelled(client, version_id):
    first = client.post("/api/training/start", json=train_body(version_id, "blocker", epochs=400)).json()["id"]
    second = client.post("/api/training/start", json=train_body(version_id, "waiting", epochs=2)).json()["id"]
    wait_for(lambda: _job(client, first)["status"] == "running")
    assert _job(client, second)["status"] == "queued"                # one job at a time; the rest wait
    assert client.post(f"/api/training/jobs/{second}/stop").json()["status"] == "stopped"
    client.post(f"/api/training/jobs/{first}/stop")
    assert _finished(client, first)["status"] == "stopped"
    assert _job(client, second)["status"] == "stopped" and _job(client, second)["history"] == []


def test_failed_job_is_reported_not_hidden(client, tmp_path, synth_root):
    root = make_class_dirs(synth_root.parent / "fragile", per_class=10, seed=4)
    r = client.post("/api/datasets/import", json={"name": "fragile", "path": str(root)})
    ds = wait_for(lambda: (d := client.get(f"/api/datasets/{r.json()['id']}").json())["status"] != "processing" and d)
    for f in (root / "circle").iterdir():       # the data disappears after the version was made
        f.unlink()
    job_id = client.post("/api/training/start", json=train_body(ds["versions"][0]["id"], "doomed")).json()["id"]
    job = _finished(client, job_id)
    assert job["status"] == "failed" and "No such file or directory" in job["error"] and "circle" in job["error"]
    events = client.get(f"/api/training/jobs/{job_id}/events").json()["events"]
    assert events[-1]["type"] == "status" and events[-1]["status"] == "failed"
    assert any(e["type"] == "log" and e["level"] == "error" for e in events)
    assert client.get("/api/system/summary").json()["jobs"]["failed"] >= 1


def test_crashed_worker_process_marks_job_failed(client, version_id, monkeypatch):
    """A worker that dies without reporting (OOM kill, segfault) must not leave the job 'running'."""
    from workers import supervisor
    job_id = client.post("/api/training/start", json=train_body(version_id, "crash", epochs=400)).json()["id"]
    wait_for(lambda: _job(client, job_id)["status"] == "running" and supervisor._children)
    for proc in list(supervisor._children):
        proc.kill()
    job = _finished(client, job_id)
    assert job["status"] == "failed" and "exited with code -9" in job["error"]


def test_experiment_comparison(client, completed_job, version_id):
    other = client.post("/api/training/start", json=train_body(
        version_id, "sgd variant", epochs=2, optimizer={"name": "sgd", "lr": 0.01}, scheduler={"name": "step", "step_size": 1})).json()
    assert _finished(client, other["id"])["status"] == "completed"
    ids = f"{completed_job['experiment_id']},{other['experiment_id']}"
    cmp = client.get("/api/experiments/compare", params={"ids": ids}).json()
    assert [e["name"] for e in cmp["experiments"]] == ["baseline", "sgd variant"]
    assert {"optimizer.name", "optimizer.lr", "scheduler.name", "epochs"} <= set(cmp["differing_keys"])
    assert "seed" not in cmp["differing_keys"] and len(cmp["experiments"][1]["history"]) == 2
    assert client.get("/api/experiments/compare", params={"ids": completed_job["experiment_id"]}).status_code == 422
    listed = client.get("/api/experiments").json()
    assert {"baseline", "sgd variant"} <= {e["name"] for e in listed}
    assert client.get(f"/api/experiments/{other['experiment_id']}").json()["config"]["optimizer"]["name"] == "sgd"


def test_dashboard_summary(client, completed_job):
    s = client.get("/api/system/summary").json()
    assert s["datasets"] >= 1 and s["architectures"] == 21 and s["experiments"] >= 1
    assert s["jobs"]["completed"] >= 1 and s["jobs"]["running"] == 0 and s["recent"]


def test_dataset_in_use_cannot_be_deleted(client, dataset, completed_job):
    assert client.delete(f"/api/datasets/{dataset['id']}").status_code == 409


@pytest.mark.gpu
def test_gpu_job_through_the_platform(client, version_id):
    if not client.get("/api/system/gpu").json()["available"]:
        pytest.skip("no CUDA GPU")
    body = train_body(version_id, "gpu resnet18", epochs=3, device="cuda", amp="fp16", num_workers=2,
                      model={"architecture": "resnet18"}, data={"image_size": 64})
    job = _finished(client, client.post("/api/training/start", json=body).json()["id"])
    assert job["status"] == "completed", job["error"]
    assert job["environment"]["device"] == "cuda" and job["history"][-1]["gpu_mem_mb"] > 0
