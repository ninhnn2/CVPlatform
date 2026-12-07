"""Model debugger (layers, feature maps, Grad-CAM, gradients, training diagnostics) and the learning lab."""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
import pytest
import torch

from tests.conftest import train_body, wait_for
from training_engine import debugger
from training_engine.models.classification import SimpleCNN


def _hist(train_loss, val_loss, train_acc=None, val_acc=None, **extra):
    n = len(train_loss)
    train_acc = train_acc or [0.5] * n
    val_acc = val_acc or [0.5] * n
    return [{"epoch": i + 1, "train_loss": train_loss[i], "val_loss": val_loss[i], "train_accuracy": train_acc[i],
             "val_accuracy": val_acc[i], "lr": 0.01, **{k: v[i] for k, v in extra.items()}} for i in range(n)]


def _ids(history, **kw):
    return {f["id"] for f in debugger.diagnose(history, {}, **kw)["findings"]}


# ---- training diagnostics: each rule fires on its own signature, and stays quiet otherwise ----

def test_diagnose_overfitting():
    h = _hist([1.0, 0.6, 0.3, 0.15, 0.08, 0.04], [0.9, 0.7, 0.6, 0.7, 0.85, 1.0], [.6, .8, .9, .95, .98, .99], [.6, .7, .75, .74, .73, .72])
    out = debugger.diagnose(h, {})
    f = next(f for f in out["findings"] if f["id"] == "overfitting")
    assert "epoch 3" in f["evidence"] and f["next_steps"]            # the finding quotes the numbers it rests on
    assert "do not establish a cause" in out["disclaimer"]


def test_diagnose_healthy_run_reports_nothing_alarming():
    h = _hist([1.0, 0.5, 0.3, 0.22, 0.2, 0.2], [1.0, 0.55, 0.35, 0.27, 0.25, 0.25], [.6, .8, .9, .93, .94, .94], [.6, .78, .88, .91, .92, .92])
    assert not {"overfitting", "generalisation_gap", "unstable", "lr_high", "non_finite", "not_learning"} & _ids(h, num_classes=3)


def test_diagnose_other_signatures():
    assert _ids(_hist([1.0, float("nan")], [1.0, 1.0])) == {"non_finite"}
    assert "lr_high" in _ids(_hist([1.0, 1.4, 1.8, 2.0], [1.0, 1.5, 1.9, 2.2]))
    assert "generalisation_gap" in _ids(_hist([1, .5, .2], [1, .9, .9], [.5, .8, .99], [.5, .6, .62]))
    assert "not_learning" in _ids(_hist([2.3] * 5, [2.3] * 5, [.1] * 5, [.1] * 5), num_classes=10)
    assert "unstable" in _ids(_hist([1, .9, .8, .7, .6, .5], [1, 1.5, 0.8, 1.4, 0.7, 1.2]))
    assert "imbalance" in _ids(_hist([1, .5], [1, .5]), class_counts=[500, 40])
    assert "grad_spike" in _ids(_hist([1, .9, .8], [1, .9, .8], grad_norm=[1.0, 1.1, 0.9], grad_norm_max=[2.0, 300.0, 2.0]))
    assert debugger.diagnose(_hist([1.0], [1.0]), {})["findings"] == []          # one epoch: nothing can be said


def test_diagnose_ignores_loss_wiggles_near_zero():
    # A real run (ResNet18, 99.3 % validation accuracy): +25 % validation loss, but 0.004 nats per image.
    tl = [0.1306, 0.035, 0.0174, 0.0143, 0.0065, 0.0053, 0.0029, 0.0014]
    vl = [0.0537, 0.0264, 0.0238, 0.0177, 0.034, 0.0293, 0.0223, 0.0221]
    assert not {"overfitting", "unstable"} & _ids(_hist(tl, vl))
    assert "overfitting" in _ids(_hist([t * 20 for t in tl], [v * 20 for v in vl]))   # same shape, real size
    assert "unstable" not in _ids(_hist([.1, .09, .08, .07, .06, .05], [.02, .03, .02, .031, .02, .03]))


# ---- engine-level: maps and gradients on a known network --------------------------------------

def _loaded():
    torch.manual_seed(0)
    from training_engine.config import DataConfig
    return debugger.LoadedModel(SimpleCNN(3).eval(), ["a", "b", "c"], DataConfig(image_size=48), "simple_cnn", "test")


def _png(seed=0, size=48) -> bytes:
    img = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def test_layer_table_counts_parameters_exactly():
    lm = _loaded()
    t = debugger.layer_table(lm)
    assert t["total_params"] == sum(p.numel() for p in lm.model.parameters())
    first = next(r for r in t["layers"] if r["type"] == "Conv2d")
    assert first["params"] == 3 * 32 * 9 and first["output_shape"] == [1, 32, 48, 48]
    assert first["macs"] == 3 * 32 * 9 * 48 * 48                     # multiply-accumulates of a 3x3 conv, no bias
    assert t["default_cam_layer"] == [r["name"] for r in t["layers"] if r["type"] == "Conv2d"][-1]


@pytest.mark.parametrize("method", ["gradcam", "gradcam++", "saliency"])
def test_explain_methods(method):
    lm = _loaded()
    out = debugger.explain(lm, _png(), method, None, 1)
    assert out["target_index"] == 1 and out["target_class"] == "b"
    assert sum(p["probability"] for p in out["predictions"]) == pytest.approx(1, abs=1e-3)
    raw = base64.b64decode(out["overlay"].split(",", 1)[1])
    assert cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (48, 48)
    assert "not a proof" in out["note"]
    with pytest.raises(ValueError):
        debugger.explain(lm, _png(), method, None, 7)                 # no such class
    with pytest.raises(ValueError):
        debugger.explain(lm, b"not an image", method, None, 0)


def test_explain_flags_a_coarse_map_and_names_a_finer_layer():
    lm = _loaded()                                                    # SimpleCNN at 48 px: last conv is 6x6
    out = debugger.explain(lm, _png(), "gradcam")
    assert out["heatmap_shape"] == [6, 6] and "8×8 pixels" in out["resolution_hint"]
    assert out["finer_layer"] == "features.10"                        # ReLU of the 12x12 stage, the deepest that fine
    finer = debugger.explain(lm, _png(), "gradcam", out["finer_layer"])
    assert finer["heatmap_shape"] == [12, 12] and finer["resolution_hint"] is None and finer["finer_layer"] is None
    assert debugger.explain(lm, _png(), "saliency")["resolution_hint"] is None


def test_gradient_report_matches_autograd_and_finds_a_dead_layer():
    lm = _loaded()
    x, y = torch.randn(8, 3, 48, 48), torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    torch.manual_seed(1)
    rep = debugger.gradient_report(lm, x, y)
    assert not lm.model.training                                     # the report leaves the model as it found it
    lm.model.zero_grad()
    lm.model.train()                                                 # the report measures the training-mode pass
    torch.manual_seed(1)
    loss = torch.nn.functional.cross_entropy(lm.model(x), y)
    loss.backward()
    lm.model.eval()
    want = float(torch.sqrt(sum((p.grad ** 2).sum() for p in lm.model.parameters())))
    assert rep["loss"] == pytest.approx(float(loss), rel=1e-4) and rep["global_grad_norm"] == pytest.approx(want, rel=1e-3)
    # cut the head: nothing before it receives a gradient, and the report has to say so
    with torch.no_grad():
        lm.model.classifier[2].weight.zero_()
    rep = debugger.gradient_report(lm, x, y)
    assert rep["findings"], "a network whose head passes no signal back should be reported"


# ---- through the API on a trained job ----------------------------------------------------------

@pytest.fixture(scope="module")
def job(client, synth_root):
    r = client.post("/api/datasets/import", json={"name": "shapes-debug", "path": str(synth_root)})
    assert r.status_code == 201, r.text
    ds = r.json()
    ds = wait_for(lambda: (x := client.get(f"/api/datasets/{ds['id']}").json())["status"] != "processing" and x)
    r = client.post("/api/training/start", json=train_body(ds["versions"][0]["id"], "debug-me", epochs=3))
    assert r.status_code == 201, r.text
    j = wait_for(lambda: (x := client.get(f"/api/training/jobs/{r.json()['id']}").json())["status"] in ("completed", "failed") and x)
    assert j["status"] == "completed", j["error"]
    return j


def test_history_records_gradient_norms(job):
    assert all(h["grad_norm"] > 0 and h["grad_norm_max"] >= h["grad_norm"] and h["grad_skipped_steps"] == 0 for h in job["history"])


def test_debugger_endpoints(client, job):
    src = f"job:{job['id']}"
    sources = client.get("/api/debug/sources").json()
    assert any(s["source"] == src for s in sources["jobs"]) and any(z["source"] == "zoo:resnet18" for z in sources["zoo"])

    layers = client.get("/api/debug/layers", params={"source": src}).json()
    assert layers["architecture"] == "simple_cnn" and layers["num_classes"] == 3 and layers["classes"] == ["circle", "square", "stripes"]
    conv = layers["default_cam_layer"]

    samples = client.get("/api/debug/samples", params={"source": src, "split": "val", "limit": 6}).json()
    assert 1 <= len(samples["items"]) <= 6
    path = samples["items"][0]["path"]

    act = client.post("/api/debug/activations", data={"source": src, "layer": conv, "dataset_path": path, "max_channels": "16"})
    assert act.status_code == 200, act.text
    assert act.json()["channels"] == 256 and len(act.json()["shown_channels"]) == 16 and act.json()["output_shape"][1] == 256
    assert act.json()["stats"]["nan"] == 0 and sum(act.json()["histogram"]["counts"]) > 0

    for method in ("gradcam", "gradcam++", "saliency"):
        r = client.post("/api/debug/explain", data={"source": src, "method": method, "dataset_path": path})
        assert r.status_code == 200, r.text
        assert r.json()["target_class"] in layers["classes"]
    up = client.post("/api/debug/explain", data={"source": src}, files={"file": ("x.png", io.BytesIO(_png()), "image/png")})
    assert up.status_code == 200
    assert client.post("/api/debug/explain", data={"source": src, "dataset_path": "../../etc/passwd"}).status_code == 404
    assert client.post("/api/debug/explain", data={"source": src, "layer": "nope", "dataset_path": path}).status_code == 422
    assert client.get("/api/debug/layers", params={"source": "zoo:resnet9000"}).status_code == 422

    g = client.post("/api/debug/gradients", json={"source": src, "batch_size": 16})
    assert g.status_code == 200, g.text
    assert g.json()["batch_size"] == 16 and g.json()["global_grad_norm"] > 0 and g.json()["layers"]
    assert client.post("/api/debug/gradients", json={"source": "zoo:resnet18"}).status_code == 422   # needs labels

    d = client.get(f"/api/debug/diagnostics/{job['id']}").json()
    assert "findings" in d and "heuristics" in d["disclaimer"]


def test_pretrained_zoo_model_keeps_its_imagenet_head():
    """The debugger's ImageNet models must predict with the trained 1000-class head, not a re-initialised one."""
    from torchvision.models import ResNet18_Weights, resnet18
    try:
        lm = debugger.load_pretrained("resnet18")
    except Exception as exc:   # no cached weights and no network
        pytest.skip(f"ImageNet weights unavailable: {exc}")
    ref = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    assert torch.equal(lm.model.fc.weight, ref.fc.weight) and len(lm.class_names) == 1000
    from training_engine.registry import get_model
    assert get_model("resnet18").build(5, pretrained=True).fc.out_features == 5      # training still gets a new head


# ---- learning lab ------------------------------------------------------------------------------

def test_overfit_playground_trains_for_real(client):
    small = client.post("/api/learn/overfit", json={"train_size": 30, "epochs": 30, "width": 16, "depth": 2, "seed": 0})
    assert small.status_code == 200, small.text
    big = client.post("/api/learn/overfit", json={"train_size": 800, "epochs": 30, "width": 16, "depth": 2, "seed": 0}).json()
    small = small.json()
    assert len(small["history"]) == 30 and small["train_size"] == 30 and big["train_size"] == 800
    assert small["final"]["train_accuracy"] > 0.95                 # 30 images are memorised...
    assert small["gap"] > big["gap"] + 0.03                        # ...and generalise worse than 800 do
    assert big["final"]["val_accuracy"] > small["final"]["val_accuracy"]
    assert client.post("/api/learn/overfit", json={"train_size": 5}).status_code == 422


def test_learning_progress_is_stored(client):
    client.delete("/api/learn/progress")
    assert client.get("/api/learn/progress").json() == {}
    assert client.put("/api/learn/progress/convolution", json={"read": True}).status_code == 200
    r = client.put("/api/learn/progress/convolution", json={"quiz_score": 2, "quiz_total": 3}).json()
    assert r["convolution"]["read"] is True and r["convolution"]["quiz"] == {"score": 2, "total": 3, "best": 2}
    r = client.put("/api/learn/progress/convolution", json={"quiz_score": 1, "quiz_total": 3}).json()
    assert r["convolution"]["quiz"]["best"] == 2                    # the best attempt is kept
    assert client.put("/api/learn/progress/a.b", json={"read": True}).status_code == 422
    assert client.delete("/api/learn/progress").status_code == 204 and client.get("/api/learn/progress").json() == {}
