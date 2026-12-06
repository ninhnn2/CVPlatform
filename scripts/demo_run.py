"""Drives a running platform through its API: two experiments on a dataset, then
evaluation, registration and ONNX export of the better one.

    python scripts/demo_run.py --dataset cifar10-mini [--api http://localhost:8000]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request


def call(api: str, path: str, body: dict | None = None) -> dict | list:
    req = urllib.request.Request(api + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{path}: HTTP {e.code} {e.read().decode()}")


def wait(api: str, path: str, done=("completed", "failed", "stopped")) -> dict:
    last = -1
    while True:
        row = call(api, path)
        if row.get("current_epoch", last) != last:
            last = row["current_epoch"]
            h = row["history"][-1] if row.get("history") else None
            if h:
                print(f"  epoch {h['epoch']:2d}/{row['total_epochs']}  train_loss {h['train_loss']:.4f}  "
                      f"val_loss {h['val_loss']:.4f}  val_acc {h['val_accuracy']:.4f}  {h['epoch_time_s']}s", flush=True)
        if row["status"] in done:
            return row
        time.sleep(1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--dataset", required=True)
    a = p.parse_args()
    ds = next(d for d in call(a.api, "/api/datasets") if d["name"] == a.dataset)
    version = call(a.api, f"/api/datasets/{ds['id']}")["versions"][-1]
    print(f"dataset {ds['name']} v{version['version']}: {version['counts']}")
    common = {"batch_size": 64, "num_workers": 4, "device": "auto", "amp": "fp16"}
    runs = [
        {"experiment_name": "resnet18 pretrained", "model": {"architecture": "resnet18", "pretrained": True},
         "data": {"image_size": 96, "augment": {"horizontal_flip": True, "random_crop": True, "color_jitter": 0.2}},
         "epochs": 8, "optimizer": {"name": "adamw", "lr": 0.001}, "scheduler": {"name": "onecycle", "max_lr": 0.002}, **common},
        {"experiment_name": "simple cnn from scratch", "model": {"architecture": "simple_cnn"},
         "data": {"image_size": 32, "augment": {"horizontal_flip": True}},
         "epochs": 12, "optimizer": {"name": "sgd", "lr": 0.05}, "scheduler": {"name": "cosine"}, **common},
    ]
    jobs = []
    for cfg in runs:
        job = call(a.api, "/api/training/start", {"dataset_version_id": version["id"], "config": cfg})
        print(f"started '{cfg['experiment_name']}' -> job {job['id']}")
        jobs.append(job["id"])
    results = []
    for jid in jobs:
        job = wait(a.api, f"/api/training/jobs/{jid}")
        print(f"'{job['name']}': {job['status']}  best {job['best_metrics']}  {job['duration_s']:.0f}s  error={job['error']}")
        results.append(job)
    best = max((j for j in results if j["status"] == "completed"), key=lambda j: j["best_metrics"]["val_accuracy"])
    while True:
        evs = call(a.api, f"/api/evaluation?job_id={best['id']}")
        if evs and evs[-1]["status"] in ("completed", "failed"):
            break
        time.sleep(1)
    print("held-out test:", evs[-1]["summary"])
    model = call(a.api, "/api/models/register", {"job_id": best["id"], "name": f"{a.dataset}-classifier"})
    art = call(a.api, f"/api/models/{model['id']}/export", {"format": "onnx"})
    art = wait(a.api, f"/api/artifacts/{art['id']}")
    print(f"registered {model['name']} v{model['version']}; ONNX {art['status']} {art['size_bytes']} bytes; validation {art['validation']}")
    print("compare:", f"{a.api}/compare?ids={','.join(j['experiment_id'] for j in results)}")


if __name__ == "__main__":
    main()
