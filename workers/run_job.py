"""Job process: glue between the database and the training engine.

    python -m workers.run_job train|evaluate|export <uuid>
"""
from __future__ import annotations

import sys
import traceback
import uuid
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings
from backend.app.database.session import init_db, session_scope
from backend.app.models import (AutoLabelJob, EvaluationResult, Experiment, LabelImage, LabelProject, ModelArtifact,
                                RegisteredModel, TrainingJob, utcnow)
from training_engine.callbacks import Callback, JsonlEventWriter, MLflowCallback, TensorBoardCallback
from training_engine.config import TrainConfig

BEST_KEYS = ("val_accuracy", "val_loss", "val_precision", "val_recall", "val_f1", "train_loss", "train_accuracy",
             "val_map50", "val_map50_95")


class DbCallback(Callback):
    """Mirrors progress into the TrainingJob / Experiment rows."""

    def __init__(self, job_id: uuid.UUID):
        self.job_id = job_id

    def on_train_start(self, info):
        with session_scope() as db:
            job = db.get(TrainingJob, self.job_id)
            job.experiment.environment = info["environment"]

    def on_epoch_end(self, record):
        with session_scope() as db:
            job = db.get(TrainingJob, self.job_id)
            job.history = [*job.history, record]
            job.current_epoch = record["epoch"]
            if record.get("is_best"):
                job.experiment.best_metrics = {"epoch": record["epoch"], **{k: record[k] for k in BEST_KEYS if k in record}}


def run_train(job_id: uuid.UUID) -> None:
    import os
    settings = get_settings()
    os.environ.setdefault("CNN_PLATFORM_WEIGHTS", str(settings.subdir("weights")))
    with session_scope() as db:
        job = db.get(TrainingJob, job_id)
        if job is None or job.status != "queued":
            return  # cancelled while it waited in the queue
        exp: Experiment = job.experiment
        cfg = TrainConfig.model_validate(exp.configuration.config)
        out = Path(job.output_dir)
        manifest_path = exp.dataset_version.manifest_path
        resume = job.resume_count > 0 and (out / "last.pth").exists()
        if not resume:
            job.history, job.current_epoch = [], 0
        job.status, job.error, job.finished_at = "running", None, None
        job.started_at = job.started_at or utcnow()
        metadata = {"experiment_id": str(exp.id), "experiment_name": exp.name,
                    "dataset_version_id": str(exp.dataset_version_id),
                    "dataset_version": f"{exp.dataset_version.dataset.name} v{exp.dataset_version.version}"}
        run_id, exp_id, prior = exp.mlflow_run_id, exp.id, job.duration_s

    stop_flag = out / "STOP"
    events = JsonlEventWriter(out / "events.jsonl")
    events.write("status", status="running")
    callbacks: list[Callback] = [events, DbCallback(job_id), TensorBoardCallback(str(out / "tensorboard"))]
    mlflow_cb = None
    if settings.mlflow_uri:
        mlflow_cb = MLflowCallback(settings.mlflow_uri, settings.mlflow_experiment, cfg.experiment_name,
                                   params=cfg.model_dump(mode="json"),
                                   tags={k: str(v) for k, v in metadata.items()},
                                   run_id=run_id if resume else None,
                                   report=lambda msg: events.write("log", level="warning", message=msg))
        callbacks.append(mlflow_cb)

    status, error, summary = "failed", None, {}
    try:
        from training_engine.trainers import create_trainer
        events.write("log", level="info", message=f"Preparing {cfg.model.architecture} on {metadata['dataset_version']}")
        trainer = create_trainer(cfg, manifest_path, out, callbacks, stop_flag.exists, metadata)
        events.write("log", level="info", message=f"Device: {trainer.device}; "
                     f"{sum(p.numel() for p in trainer.model.parameters()):,} parameters; "
                     f"{len(trainer.train_loader.dataset)} training images")
        if resume:
            trainer.resume_checkpoint(trainer.last_path)
        summary = trainer.fit()
        status = summary["status"]
        if mlflow_cb and mlflow_cb.run_id:
            with session_scope() as db:
                db.get(Experiment, exp_id).mlflow_run_id = mlflow_cb.run_id
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        events.write("log", level="error", message=error)
        traceback.print_exc()
        if mlflow_cb:
            mlflow_cb.fail()

    with session_scope() as db:
        job = db.get(TrainingJob, job_id)
        job.status, job.error, job.finished_at = status, error, utcnow()
        job.duration_s = prior + float(summary.get("duration_s") or 0)
        if status == "completed" and (out / "best.pth").exists():
            # The held-out report comes from the best checkpoint, not the last epoch.
            db.add(EvaluationResult(job_id=job_id, checkpoint="best", split="auto", status="queued"))
            db.flush()
            pending = db.query(EvaluationResult).filter_by(job_id=job_id, status="queued").all()
            eval_ids = [e.id for e in pending]
        else:
            eval_ids = []
    stop_flag.unlink(missing_ok=True)
    events.write("status", status=status, error=error)
    for eid in eval_ids:
        run_evaluate(eid)
        events.write("log", level="info", message="Held-out evaluation of the best checkpoint finished")
    if status == "failed":
        sys.exit(1)


def run_evaluate(evaluation_id: uuid.UUID) -> None:
    with session_scope() as db:
        ev = db.get(EvaluationResult, evaluation_id)
        if ev is None or ev.status != "queued":
            return
        ev.status = "running"
        job = ev.job
        ckpt = Path(job.output_dir) / f"{ev.checkpoint}.pth"
        manifest_path = job.experiment.dataset_version.manifest_path
        counts = job.experiment.dataset_version.counts
        split = ev.split if ev.split != "auto" else ("test" if counts.get("test") else "val")
        cfg = job.experiment.configuration.config
    try:
        import os

        from training_engine.inference import evaluate_checkpoint
        os.environ.setdefault("CNN_PLATFORM_WEIGHTS", str(get_settings().subdir("weights")))
        if not ckpt.exists():
            raise FileNotFoundError(f"checkpoint '{ckpt.name}' does not exist for this job")
        if cfg.get("task") == "detection":
            from training_engine.detection import evaluate_detection
            metrics: dict[str, Any] = evaluate_detection(ckpt, manifest_path, split, batch_size=cfg["batch_size"],
                                                         num_workers=min(cfg["num_workers"], 4), device=cfg["device"],
                                                         work_dir=ckpt.parent / "eval" / str(evaluation_id))
        else:
            metrics = evaluate_checkpoint(ckpt, manifest_path, split, batch_size=cfg["batch_size"],
                                          num_workers=min(cfg["num_workers"], 4), device=cfg["device"])
        result = ("completed", metrics, None)
    except Exception as exc:
        traceback.print_exc()
        result = ("failed", {}, f"{type(exc).__name__}: {exc}")
    with session_scope() as db:
        ev = db.get(EvaluationResult, evaluation_id)
        ev.status, ev.metrics, ev.error, ev.split = result[0], result[1], result[2], split


def run_export(artifact_id: uuid.UUID) -> None:
    with session_scope() as db:
        art = db.get(ModelArtifact, artifact_id)
        if art is None or art.status != "queued":
            return
        art.status = "running"
        model: RegisteredModel = art.model
        ckpt, options = model.checkpoint_path, dict(art.options)
        out_dir = get_settings().subdir("artifacts", str(model.id), str(art.id))
        name = f"{model.name}-v{model.version}".replace("/", "_").replace(" ", "_")
        manifest_path = model.job.experiment.dataset_version.manifest_path
        extra = {"registered_model": model.name, "registered_version": model.version}
    try:
        import os

        from training_engine.exporters import ExportOptions, export_model
        os.environ.setdefault("CNN_PLATFORM_WEIGHTS", str(get_settings().subdir("weights")))
        res = export_model(ckpt, out_dir, ExportOptions(**options), name=name, extra_metadata=extra,
                           manifest_path=manifest_path if Path(manifest_path).is_file() else None)
        if res["validation"].get("checked") and not res["validation"].get("passed"):
            raise RuntimeError(f"exported model does not reproduce PyTorch outputs: {res['validation']}")
        result = ("completed", res, None)
    except Exception as exc:
        traceback.print_exc()
        result = ("failed", {}, f"{type(exc).__name__}: {exc}")
    with session_scope() as db:
        art = db.get(ModelArtifact, artifact_id)
        art.status, art.error = result[0], result[2]
        if result[1]:
            art.path, art.size_bytes = result[1]["path"], result[1]["size_bytes"]
            art.artifact_metadata, art.validation = result[1]["metadata"], result[1]["validation"]


def run_autolabel(job_id: uuid.UUID) -> None:
    """Run a detection model over a label project's images and merge its boxes into the project."""
    import time

    from PIL import Image
    from sqlalchemy import select

    from ai_providers import create_provider
    from backend.app.services import labeling as svc

    with session_scope() as db:
        job = db.get(AutoLabelJob, job_id)
        if job is None or job.status != "queued":
            return
        project: LabelProject = job.project
        params, provider_key, version = dict(job.params), job.provider, job.checkpoint
        root = Path(project.dataset.root_path)
        class_map = {c["source"].strip().lower(): project.classes.index(c["target"].strip()) for c in params["classes"]}
        merge_iou = svc.settings_of(project)["merge_iou"]
        done_file = svc.job_dir(job) / "done.txt"   # one image id per line: what a resumed job skips
        done = set(done_file.read_text().split()) if done_file.exists() else set()
        q = select(LabelImage.id).where(LabelImage.project_id == project.id).order_by(LabelImage.path)
        if params["scope"] == "unreviewed":
            q = q.where(LabelImage.status == "unreviewed")
        elif params["scope"] == "without_boxes":
            q = q.where(LabelImage.status == "unreviewed", LabelImage.num_boxes == 0)
        ids = [i for i in db.scalars(q)]
        if params.get("limit"):
            ids = ids[: params["limit"]]
        todo = [i for i in ids if str(i) not in done]
        job.status, job.error, job.total = "running", None, len(ids)
        job.processed = len(ids) - len(todo)
        job.started_at = job.started_at or utcnow()
        project_id = project.id

    status, error = "completed", None
    t0, seen = time.time(), 0
    try:
        provider = create_provider(provider_key)
        provider.load_model(params["checkpoint_path"], params["device"], get_settings().subdir("weights"))
        known = {c.lower() for c in provider.get_supported_classes()}
        unknown = sorted(set(class_map) - known) if known else []
        if unknown:
            raise ValueError(f"the model has no class named: {', '.join(unknown)}")
        prompts = list(class_map) if not known else None
        with session_scope() as db:
            db.get(AutoLabelJob, job_id).info = {"model": provider.get_model_info(), "runtime": provider.get_runtime_info()}
        bs = params["batch_size"]
        for start in range(0, len(todo), bs):
            chunk = todo[start:start + bs]
            with session_scope() as db:
                job = db.get(AutoLabelJob, job_id)
                if job.status == "stopping":
                    status = "stopped"
                    break
                images = [db.get(LabelImage, i) for i in chunk]
                loaded, failed = [], []
                for image in images:
                    try:
                        with Image.open(root / image.path) as im:
                            loaded.append((image, im.convert("RGB")))
                    except Exception as exc:
                        failed.append({"path": image.path, "error": f"{type(exc).__name__}: {exc}"[:200]})
                results: list = []
                if loaded:
                    try:
                        results = provider.predict([im for _, im in loaded], conf=params["conf"], iou=params["iou"], prompts=prompts)
                    except Exception as exc:   # one bad batch must not lose the whole run
                        traceback.print_exc()
                        failed += [{"path": image.path, "error": f"{type(exc).__name__}: {exc}"[:200]} for image, _ in loaded]
                        loaded = []
                added = 0
                for (image, _), dets in zip(loaded, results):
                    mapped = [(class_map[d.label.lower()], d.score, d.box) for d in dets if d.label.lower() in class_map]
                    added += svc.apply_detections(db, image, mapped, provider_key, version, job_id, merge_iou)
                    svc.refresh_image(image, svc.settings_of(job.project))
                seen += len(chunk)
                job.processed += len(chunk)
                job.num_boxes += added
                if failed:
                    job.failed = [*(job.failed or []), *failed]
                job.info = {**(job.info or {}), "images_per_second": round(seen / max(time.time() - t0, 1e-6), 2)}
            with done_file.open("a") as f:   # after the commit: a crash repeats a batch rather than skipping one
                f.write("".join(f"{i}\n" for i in chunk))
        provider.unload_model()
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    with session_scope() as db:
        job = db.get(AutoLabelJob, job_id)
        job.status, job.error, job.finished_at = status, error, utcnow()
        svc.refresh_project(db, db.get(LabelProject, project_id))   # rare classes and flags over the whole project
    if status == "failed":
        sys.exit(1)


def main() -> None:
    kind, id_ = sys.argv[1], uuid.UUID(sys.argv[2])
    init_db()
    {"train": run_train, "evaluate": run_evaluate, "export": run_export, "autolabel": run_autolabel}[kind](id_)


if __name__ == "__main__":
    main()
