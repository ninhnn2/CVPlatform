"""Run the engine without the platform:

    python -m training_engine.cli train --config cfg.json --manifest manifest.json --out runs/x
    python -m training_engine.cli evaluate --checkpoint runs/x/best.pth --manifest manifest.json
    python -m training_engine.cli export --checkpoint runs/x/best.pth --out exports --format onnx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .callbacks import Callback
from .config import TrainConfig


class _Print(Callback):
    def on_log(self, level, message): print(f"[{level}] {message}", flush=True)

    def on_epoch_end(self, r):
        print(f"epoch {r['epoch']:3d}  train_loss {r['train_loss']:.4f}  val_loss {r['val_loss']:.4f}  "
              f"val_acc {r['val_accuracy']:.4f}  lr {r['lr']:.2e}{'  *' if r['is_best'] else ''}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(prog="training_engine")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True); t.add_argument("--manifest", required=True)
    t.add_argument("--out", required=True); t.add_argument("--resume", action="store_true")
    e = sub.add_parser("evaluate")
    e.add_argument("--checkpoint", required=True); e.add_argument("--manifest", required=True)
    e.add_argument("--split", default="test")
    x = sub.add_parser("export")
    x.add_argument("--checkpoint", required=True); x.add_argument("--out", required=True)
    x.add_argument("--format", default="onnx")
    a = p.parse_args()

    if a.cmd == "train":
        from .trainers import create_trainer
        cfg = TrainConfig.model_validate_json(Path(a.config).read_text())
        trainer = create_trainer(cfg, a.manifest, a.out, [_Print()])
        if a.resume and trainer.last_path.exists():
            trainer.resume_checkpoint(trainer.last_path)
        print(json.dumps(trainer.fit(), indent=2))
    elif a.cmd == "evaluate":
        from .inference import evaluate_checkpoint
        r = evaluate_checkpoint(a.checkpoint, a.manifest, a.split)
        print(json.dumps({k: r[k] for k in ("split", "num_samples", "accuracy", "precision", "recall", "f1")}, indent=2))
    else:
        from .exporters import ExportOptions, export_model
        r = export_model(a.checkpoint, a.out, ExportOptions(format=a.format))
        print(json.dumps({"path": r["path"], "validation": r["validation"]}, indent=2))


if __name__ == "__main__":
    main()
