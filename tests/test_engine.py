"""Unit tests for the training engine (no web backend involved)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import torch

from training_engine import TrainConfig, create_trainer, list_models
from training_engine.config import DataConfig, LossConfig, OptimizerConfig, SchedulerConfig
from training_engine.datasets import ClassificationDataset, Manifest, build_transforms
from training_engine.exporters import ExportOptions, export_model
from training_engine.inference import Predictor, evaluate_checkpoint
from training_engine.losses import build_loss
from training_engine.metrics import classification_report, confusion_matrix, summary_from_confusion
from training_engine.optimizers import build_optimizer, build_scheduler
from training_engine.stats import model_stats


def _cfg(**kw) -> TrainConfig:
    base = dict(experiment_name="unit", model={"architecture": "simple_cnn"}, data={"image_size": 48},
                epochs=2, batch_size=16, num_workers=0, device="cpu", optimizer={"lr": 0.003})
    base.update(kw)
    return TrainConfig(**base)


def _tree_hash(root) -> str:
    h = hashlib.md5()
    for f in sorted(root.rglob("*")):
        if f.is_file():
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


# ---- dataset loading and preprocessing -------------------------------------

def test_dataset_loading(manifest_path):
    m = Manifest.load(manifest_path)
    assert m.counts() == {"train": 84, "val": 18, "test": 18}
    ds = ClassificationDataset(m, "train", build_transforms(DataConfig(image_size=48), train=False))
    x, y = ds[0]
    assert x.shape == (3, 48, 48) and x.dtype == torch.float32 and 0 <= y < 3


def test_preprocessing_resize_and_normalization():
    img = np.full((20, 30, 3), 255, dtype=np.uint8)
    plain = build_transforms(DataConfig(image_size=32, normalize=False), train=False)(image=img)["image"]
    assert plain.shape == (3, 32, 32) and torch.allclose(plain, torch.ones_like(plain))
    cfg = DataConfig(image_size=32)
    norm = build_transforms(cfg, train=False)(image=img)["image"]
    expected = torch.tensor([(1 - m) / s for m, s in zip(cfg.mean, cfg.std)])
    assert torch.allclose(norm.mean(dim=(1, 2)), expected, atol=1e-4)


def test_augmentation_changes_images_but_eval_is_deterministic(manifest_path):
    m = Manifest.load(manifest_path)
    aug = DataConfig(image_size=48, augment={"rotation_deg": 30, "color_jitter": 0.5, "random_crop": True})
    train = ClassificationDataset(m, "train", build_transforms(aug, train=True))
    val = ClassificationDataset(m, "train", build_transforms(aug, train=False))
    assert any(not torch.equal(train[0][0], train[0][0]) for _ in range(5))
    assert torch.equal(val[0][0], val[0][0])


# ---- models -----------------------------------------------------------------

@pytest.mark.parametrize("spec", list_models("classification"), ids=lambda s: s.name)
def test_model_initialization_and_forward(spec):
    model = spec.build(num_classes=7, pretrained=False).eval()
    size = max(spec.min_image_size, 64)
    with torch.no_grad():
        out = model(torch.zeros(2, 3, size, size))
    assert out.shape == (2, 7)
    total = sum(p.numel() for p in model.parameters())
    trainable = spec.freeze_backbone(model)
    assert 0 < trainable < total
    assert all(p.requires_grad == any(n.startswith(h) for h in spec.head_prefixes) for n, p in model.named_parameters())


def test_model_stats_counts_parameters_and_flops():
    s = model_stats("resnet18", num_classes=10, image_size=64)
    assert s["total_params"] == 11_181_642 and s["flops"] > 0 and s["layers"][0]["type"] == "Conv2d"
    assert model_stats("resnet18", 10, 64, freeze_backbone=True)["trainable_params"] == 512 * 10 + 10


# ---- losses, optimizers, schedulers, metrics --------------------------------

def test_losses():
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 3.0]])
    target = torch.tensor([0, 2])
    ce = build_loss(LossConfig(name="cross_entropy"))(logits, target)
    assert torch.isclose(ce, torch.nn.functional.cross_entropy(logits, target))
    assert torch.isclose(build_loss(LossConfig(name="focal", focal_gamma=0))(logits, target), ce)  # gamma 0 == CE
    assert build_loss(LossConfig(name="focal", focal_gamma=2))(logits, target) < ce                # down-weights easy samples
    bce = build_loss(LossConfig(name="bce_with_logits"))(logits, target)
    onehot = torch.tensor([[1.0, 0, 0], [0, 0, 1.0]])
    assert torch.isclose(bce, torch.nn.functional.binary_cross_entropy_with_logits(logits, onehot))


@pytest.mark.parametrize("opt", ["sgd", "adam", "adamw", "rmsprop"])
@pytest.mark.parametrize("sched", ["none", "step", "multistep", "cosine", "plateau", "onecycle"])
def test_optimizers_and_schedulers(opt, sched):
    w = torch.nn.Parameter(torch.ones(3))
    optimizer = build_optimizer(OptimizerConfig(name=opt, lr=0.1), [w])
    scheduler, when = build_scheduler(SchedulerConfig(name=sched, step_size=1, milestones=[1], patience=0),
                                      optimizer, epochs=4, steps_per_epoch=2, base_lr=0.1, monitor_mode="max")
    lrs = []
    for _epoch in range(4):
        for _ in range(2):
            (w ** 2).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
            if when == "batch":
                scheduler.step()
        if when == "epoch" and scheduler:
            scheduler.step()
        if when == "metric":
            scheduler.step(0.5)  # never improves
        lrs.append(optimizer.param_groups[0]["lr"])
    assert (w.detach() < 1).all()
    assert (lrs[-1] == pytest.approx(0.1)) if sched == "none" else (lrs[-1] < 0.1)


def test_metrics_against_hand_computed_values():
    targets = np.array([0, 0, 0, 1, 1, 2])
    preds = np.array([0, 0, 1, 1, 2, 2])
    cm = confusion_matrix(targets, preds, 3)
    assert cm.tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]
    s = summary_from_confusion(cm)
    assert s["accuracy"] == pytest.approx(4 / 6)
    assert s["precision"] == pytest.approx((1 + 0.5 + 0.5) / 3)
    assert s["recall"] == pytest.approx((2 / 3 + 0.5 + 1) / 3)
    probs = np.eye(3)[preds] * 0.8 + 0.1
    r = classification_report(probs, targets, ["a", "b", "c"])
    assert r["per_class"][0] == {"class": "a", "precision": 1.0, "recall": pytest.approx(2 / 3), "f1": pytest.approx(0.8), "support": 3}
    assert len(r["roc_curves"]) == 3 and 0.5 < r["macro_auc"] <= 1


def test_config_validation():
    with pytest.raises(ValueError, match="milestone"):
        _cfg(scheduler={"name": "multistep", "milestones": [5]})
    with pytest.raises(ValueError):
        _cfg(optimizer={"lr": -1})
    with pytest.raises(ValueError):
        _cfg(unknown_field=1)
    with pytest.raises(ValueError, match="val_map50_95"):
        _cfg(task="detection")                      # a detection run cannot be judged by classification accuracy
    with pytest.raises(ValueError, match="multiple of 32"):
        _cfg(task="detection", monitor="val_map50_95", data={"image_size": 100})
    with pytest.raises(ValueError):
        _cfg(monitor="val_map50")                   # ...and the reverse
    assert _cfg(task="detection", monitor="val_map50_95", data={"image_size": 320}).task == "detection"
    with pytest.raises(NotImplementedError, match="segmentation"):
        create_trainer(_cfg(task="segmentation"), "x", "y")


# ---- training, checkpoints, export ------------------------------------------

@pytest.fixture(scope="module")
def trained(manifest_path, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    trainer = create_trainer(_cfg(epochs=4, grad_accum_steps=2), manifest_path, out, metadata={"experiment_id": "exp-1"})
    summary = trainer.fit()
    return trainer, summary, out


def test_training_learns_and_never_touches_the_dataset(manifest_path, synth_root, tmp_path):
    before = _tree_hash(synth_root)
    trainer = create_trainer(_cfg(epochs=6), manifest_path, tmp_path)
    summary = trainer.fit()
    h = trainer.history
    assert summary["status"] == "completed" and len(h) == 6
    assert h[-1]["train_loss"] < h[0]["train_loss"]
    assert summary["best_value"] > 0.6            # 3 balanced classes: chance is 0.33
    assert _tree_hash(synth_root) == before


def test_checkpoint_save_and_resume(manifest_path, tmp_path):
    cfg = _cfg(epochs=4)
    first = create_trainer(cfg, manifest_path, tmp_path, should_stop=lambda: len(first.history) >= 2)
    assert first.fit()["status"] == "stopped" and len(first.history) == 2
    second = create_trainer(cfg, manifest_path, tmp_path)
    second.resume_checkpoint(second.last_path)
    assert second.start_epoch == 2 and second.history == first.history
    for a, b in zip(first.model.state_dict().values(), second.model.state_dict().values()):
        assert torch.equal(a, b)
    summary = second.fit()
    assert summary["status"] == "completed" and [r["epoch"] for r in second.history] == [1, 2, 3, 4]


def test_early_stopping(manifest_path, tmp_path):
    cfg = _cfg(epochs=30, early_stopping_patience=2, optimizer={"name": "sgd", "lr": 1e-9}, scheduler={"name": "none"})
    trainer = create_trainer(cfg, manifest_path, tmp_path)
    assert trainer.fit()["epochs_run"] < 30


def test_best_checkpoint_is_the_best_epoch(trained):
    trainer, summary, out = trained
    best = max(trainer.history, key=lambda r: r["val_accuracy"])
    ckpt = torch.load(out / "best.pth", weights_only=True)
    assert summary["best_value"] == best["val_accuracy"] and ckpt["epoch"] == summary["best_epoch"]
    assert ckpt["metadata"]["class_names"] == ["circle", "square", "stripes"]
    assert ckpt["metadata"]["experiment_id"] == "exp-1"


def test_evaluation_report(trained, manifest_path):
    _, _, out = trained
    r = evaluate_checkpoint(out / "best.pth", manifest_path, "test", num_workers=0, device="cpu")
    cm = np.array(r["confusion_matrix"])
    assert r["num_samples"] == 18 == cm.sum() and r["accuracy"] == pytest.approx(np.trace(cm) / 18)
    assert len(r["pr_curves"]) == 3


@pytest.mark.parametrize("fmt", ["pth", "torchscript", "onnx"])
def test_export(trained, tmp_path, fmt):
    _, _, out = trained
    res = export_model(out / "best.pth", tmp_path, ExportOptions(format=fmt))
    assert res["validation"]["passed"] and res["size_bytes"] > 0
    side = json.loads(open(res["path"] + ".metadata.json").read())
    for key in ("architecture", "input_size", "num_classes", "class_names", "normalization", "experiment_id"):
        assert key in side


def test_onnx_runtime_matches_pytorch_predictions(trained, tmp_path, synth_root):
    import onnx
    import onnxruntime as ort

    _, _, out = trained
    res = export_model(out / "best.pth", tmp_path, ExportOptions(format="onnx", opset=17, dynamic_batch=True,
                                                                 input_name="image", output_name="scores"))
    props = {p.key: p.value for p in onnx.load(res["path"]).metadata_props}
    assert json.loads(props["class_names"]) == ["circle", "square", "stripes"]
    session = ort.InferenceSession(res["path"], providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].name == "image" and session.get_inputs()[0].shape[0] == "batch"
    predictor = Predictor(out / "best.pth", device="cpu")
    for cls in ("circle", "square", "stripes"):
        data = (synth_root / cls / "0003.png").read_bytes()
        from training_engine.datasets.classification import decode_rgb
        x = predictor.transform(image=decode_rgb(data))["image"].unsqueeze(0).numpy()
        onnx_top = int(session.run(None, {"image": x})[0].argmax())
        assert onnx_top == predictor.predict(data, 1)[0]["index"]


@pytest.mark.gpu
def test_gpu_training_with_mixed_precision(manifest_path, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    trainer = create_trainer(_cfg(epochs=3, device="cuda", amp="fp16", num_workers=2), manifest_path, tmp_path)
    summary = trainer.fit()
    assert trainer.device.type == "cuda" and trainer.scaler is not None
    assert summary["status"] == "completed" and trainer.history[-1]["gpu_mem_mb"] > 0


def test_plugin_registers_a_new_architecture_without_touching_the_engine(tmp_path, manifest_path):
    """A module named in CNN_PLATFORM_PLUGINS adds a trainable architecture (fresh process: the registry loads once)."""
    import os
    import subprocess
    import sys

    (tmp_path / "my_plugin.py").write_text(
        "import torch.nn as nn\n"
        "from training_engine import ModelSpec, register_model\n"
        "class Tiny(nn.Module):\n"
        "    def __init__(self, n):\n"
        "        super().__init__()\n"
        "        self.body = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())\n"
        "        self.classifier = nn.Linear(8, n)\n"
        "    def forward(self, x):\n"
        "        return self.classifier(self.body(x))\n"
        "register_model(ModelSpec(name='tiny_plugin', task='classification', display_name='Tiny', family='Plugin',\n"
        "    description='test', builder=lambda n, p: Tiny(n), head_prefixes=('classifier',), default_image_size=32, min_image_size=16))\n")
    code = (
        "import json, sys\n"
        "from training_engine import TrainConfig, create_trainer, get_model\n"
        "spec = get_model('tiny_plugin')\n"
        "cfg = TrainConfig(experiment_name='p', model={'architecture': 'tiny_plugin'}, data={'image_size': 32}, epochs=1,\n"
        "                  batch_size=16, num_workers=0, device='cpu')\n"
        "s = create_trainer(cfg, sys.argv[1], sys.argv[2]).fit()\n"
        "print(json.dumps({'source': spec.source, 'status': s['status']}))\n")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "CNN_PLATFORM_PLUGINS": "my_plugin", "PYTHONPATH": f"{tmp_path}{os.pathsep}{root}"}
    out = subprocess.run([sys.executable, "-c", code, str(manifest_path), str(tmp_path / "run")],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.strip().splitlines()[-1]) == {"source": "plugin:my_plugin", "status": "completed"}
