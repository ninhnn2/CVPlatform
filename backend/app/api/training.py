from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from training_engine.registry import get_model
from training_engine.trainers import supported_tasks

from ..core.config import get_settings
from ..database.session import get_db
from ..models import (TERMINAL_JOB_STATES, DatasetVersion, Experiment, ModelArchitecture, RegisteredModel,
                      TrainingConfiguration, TrainingJob, utcnow)
from ..schemas import TrainingStartIn, job_out
from ..services import launcher
from ..services.system import gpu_info
from .deps import get_or_404

router = APIRouter(prefix="/api/training", tags=["training"])


def check_config(db: Session, body: TrainingStartIn) -> tuple[list[str], Optional[DatasetVersion], Optional[ModelArchitecture]]:
    """Everything that can be known to be wrong before a job is queued."""
    cfg = body.config
    errors: list[str] = []
    version = db.get(DatasetVersion, body.dataset_version_id)
    arch = db.scalar(select(ModelArchitecture).where(ModelArchitecture.name == cfg.model.architecture,
                                                     ModelArchitecture.available))
    if cfg.task not in supported_tasks():
        errors.append(f"task '{cfg.task}' cannot be trained yet (supported: {', '.join(supported_tasks())})")
    if version is None:
        errors.append("dataset version not found")
    else:
        ds = version.dataset
        if ds.status != "ready":
            errors.append(f"dataset is {ds.status}")
        if ds.task != cfg.task:
            errors.append(f"dataset '{ds.name}' is a {ds.task} dataset, but the task is {cfg.task}")
        if not version.counts.get("train") or not version.counts.get("val"):
            errors.append("the dataset version needs non-empty train and val splits")
        if ds.task == "classification" and len(ds.classes) < 2:
            errors.append("classification needs at least 2 classes")
        if cfg.task == "detection" and ds.task == "detection" and ds.format != "yolo":
            errors.append(f"detection training needs a YOLO-format dataset; '{ds.name}' is {ds.format}. "
                          "Create a label project from it and export to get a YOLO dataset.")
        if ds.task == "unlabeled":
            errors.append(f"'{ds.name}' has no labels yet; label it in Auto Labeling first")
    if arch is None:
        errors.append(f"unknown model architecture '{cfg.model.architecture}'")
    else:
        spec = get_model(arch.name)
        if spec.task != cfg.task:
            errors.append(f"{spec.display_name} is a {spec.task} model")
        if cfg.model.pretrained and not spec.pretrained_available:
            errors.append(f"{spec.display_name} has no pretrained weights")
        if cfg.model.freeze_backbone and not cfg.model.pretrained:
            errors.append("freezing the backbone only makes sense with pretrained weights")
        if cfg.data.image_size < spec.min_image_size:
            errors.append(f"{spec.display_name} needs image size >= {spec.min_image_size}")
    has_gpu = gpu_info()["available"]
    if cfg.device == "cuda" and not has_gpu:
        errors.append("device 'cuda' selected but no NVIDIA GPU is available")
    if cfg.amp == "fp16" and (cfg.device == "cpu" or (cfg.device == "auto" and not has_gpu)):
        errors.append("FP16 mixed precision needs a CUDA device (use BF16 or turn AMP off for CPU)")
    return errors, version, arch


@router.post("/validate")
def validate(body: TrainingStartIn, db: Session = Depends(get_db)):
    errors, _, _ = check_config(db, body)
    return {"valid": not errors, "errors": errors}


@router.post("/start", status_code=201)
def start(body: TrainingStartIn, db: Session = Depends(get_db)):
    errors, version, arch = check_config(db, body)
    if errors:
        raise HTTPException(422, {"message": "invalid training configuration", "errors": errors})
    conf = TrainingConfiguration(config=body.config.model_dump(mode="json"))
    exp = Experiment(name=body.config.experiment_name, description=body.description, architecture=arch,
                     dataset_version=version, configuration=conf)
    db.add(exp)
    db.flush()
    job = TrainingJob(experiment_id=exp.id, total_epochs=body.config.epochs, output_dir="")
    db.add(job)
    db.flush()
    job.output_dir = str(get_settings().subdir("runs", str(job.id)))
    (Path(job.output_dir) / "config.json").write_text(json.dumps(conf.config, indent=2))
    db.commit()
    launcher.submit("train", job.id)
    db.refresh(job)
    return job_out(job)


@router.get("/jobs")
def list_jobs(status: Optional[str] = None, limit: int = Query(200, ge=1, le=1000), db: Session = Depends(get_db)):
    q = select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(limit)
    if status:
        q = q.where(TrainingJob.status.in_(status.split(",")))
    return [job_out(j) for j in db.scalars(q)]


@router.get("/jobs/{job_id}")
def get_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    return job_out(get_or_404(db, TrainingJob, job_id, "training job"), detail=True)


@router.get("/jobs/{job_id}/events")
def job_events(job_id: uuid.UUID, offset: int = Query(0, ge=0), db: Session = Depends(get_db)):
    """Event log from a byte offset (polling alternative to the WebSocket)."""
    job = get_or_404(db, TrainingJob, job_id, "training job")
    events, new_offset = read_events(Path(job.output_dir) / "events.jsonl", offset)
    return {"events": events, "offset": new_offset}


def read_events(path: Path, offset: int) -> tuple[list[dict], int]:
    if not path.exists():
        return [], offset
    with path.open("rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n") + 1  # ignore a line that is still being written
    events = [json.loads(line) for line in data[:end].splitlines() if line.strip()]
    return events, offset + end


@router.post("/jobs/{job_id}/stop")
def stop_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    job = get_or_404(db, TrainingJob, job_id, "training job")
    if job.status == "queued":
        job.status, job.finished_at = "stopped", utcnow()
    elif job.status == "running":
        (Path(job.output_dir) / "STOP").touch()  # the trainer checks this flag every batch
        job.status = "stopping"
    elif job.status != "stopping":
        raise HTTPException(409, f"job is already {job.status}")
    db.commit()
    return job_out(job)


@router.post("/jobs/{job_id}/resume")
def resume_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    """Continue a stopped or failed job from its last checkpoint (from scratch if it never finished an epoch)."""
    job = get_or_404(db, TrainingJob, job_id, "training job")
    if job.status not in ("stopped", "failed"):
        raise HTTPException(409, f"only stopped or failed jobs can be resumed (job is {job.status})")
    (Path(job.output_dir) / "STOP").unlink(missing_ok=True)
    job.status, job.error, job.finished_at = "queued", None, None
    job.resume_count += 1
    db.commit()
    launcher.submit("train", job.id)
    return job_out(job)


@router.delete("/jobs/{job_id}", status_code=204)
def delete_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    job = get_or_404(db, TrainingJob, job_id, "training job")
    if job.status not in TERMINAL_JOB_STATES:
        raise HTTPException(409, "stop the job before deleting it")
    if db.scalar(select(RegisteredModel).where(RegisteredModel.job_id == job.id)):
        raise HTTPException(409, "a registered model was created from this job; delete it from the registry first")
    out = job.output_dir
    db.delete(job.experiment)
    db.commit()
    shutil.rmtree(out, ignore_errors=True)
    return Response(status_code=204)
