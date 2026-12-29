"""Model Zoo (architectures), Model Registry (trained models) and export."""
from __future__ import annotations

import shutil
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from training_engine import rockchip
from training_engine.exporters import ExportOptions, export_formats
from training_engine.registry import list_models
from training_engine.trainers import supported_tasks

from ..core.config import get_settings
from ..database.session import get_db
from ..models import ModelArchitecture, ModelArtifact, RegisteredModel, TrainingJob
from ..schemas import RegisterIn, StageIn, architecture_out, artifact_out, registered_out
from ..services import launcher
from .deps import get_or_404

router = APIRouter(prefix="/api", tags=["models"])


def sync_architectures(db: Session) -> None:
    """Mirror the engine's plugin registry into the ModelArchitecture table."""
    specs = {s.name: s for s in list_models()}
    rows = {r.name: r for r in db.scalars(select(ModelArchitecture))}
    for name, s in specs.items():
        row = rows.get(name) or ModelArchitecture(name=name)
        row.display_name, row.task, row.family, row.description = s.display_name, s.task, s.family, s.description
        row.pretrained_available, row.pretrained_source = s.pretrained_available, s.pretrained_source
        row.default_image_size, row.min_image_size, row.source, row.available = s.default_image_size, s.min_image_size, s.source, True
        db.add(row)
    for name, row in rows.items():
        if name not in specs:
            row.available = False  # plugin was removed; keep the row for old experiments


def _architecture(db: Session, key: str) -> ModelArchitecture:
    try:
        row = db.get(ModelArchitecture, uuid.UUID(key))
    except ValueError:
        row = db.scalar(select(ModelArchitecture).where(ModelArchitecture.name == key))
    if row is None:
        raise HTTPException(404, "model architecture not found")
    return row


@lru_cache(maxsize=64)
def _stats(name: str, num_classes: int, image_size: int, freeze: bool):
    from training_engine.stats import model_stats
    return model_stats(name, num_classes, image_size, freeze)


@router.get("/models")
def list_architectures(task: Optional[str] = None, db: Session = Depends(get_db)):
    q = select(ModelArchitecture).where(ModelArchitecture.available).order_by(ModelArchitecture.task, ModelArchitecture.family, ModelArchitecture.name)
    return {"trainable_tasks": supported_tasks(),
            "models": [architecture_out(a) for a in db.scalars(q) if task is None or a.task == task]}


@router.post("/models/register", status_code=201)
def register_model(body: RegisterIn, db: Session = Depends(get_db)):
    """Promote a checkpoint of a finished training job into the model registry (as a new version of `name`)."""
    job = get_or_404(db, TrainingJob, body.job_id, "training job")
    src = Path(job.output_dir) / f"{body.checkpoint}.pth"
    if not src.exists():
        raise HTTPException(409, f"job has no '{body.checkpoint}' checkpoint yet")
    from training_engine.inference import load_checkpoint
    ckpt = load_checkpoint(src)
    version = (db.scalar(select(func.max(RegisteredModel.version)).where(RegisteredModel.name == body.name)) or 0) + 1
    model = RegisteredModel(name=body.name, version=version, description=body.description, job_id=job.id,
                            checkpoint_path="", model_metadata=ckpt["metadata"])
    epoch = ckpt.get("epoch")
    record = next((r for r in ckpt.get("history", []) if r["epoch"] == (ckpt.get("best_epoch") if body.checkpoint == "best" else epoch)), {})
    model.metrics = {"checkpoint": body.checkpoint, "epoch": epoch,
                     **{k: v for k, v in record.items() if k.startswith(("val_", "train_"))}}
    db.add(model)
    db.flush()
    dest = get_settings().subdir("registry", str(model.id)) / "model.pth"
    shutil.copy2(src, dest)  # the registry keeps its own copy, independent of the experiment's files
    if ckpt.get("weights_file"):   # detection: the Ultralytics weights travel with their description
        import torch
        shutil.copy2(src.parent / ckpt["weights_file"], dest.with_name("model.pt"))
        torch.save({**ckpt, "weights_file": "model.pt"}, dest)
    model.checkpoint_path = str(dest)
    db.commit()
    return registered_out(model, detail=True)


@router.get("/models/{model_id}")
def get_architecture(model_id: str, db: Session = Depends(get_db)):
    return architecture_out(_architecture(db, model_id))


@router.get("/models/{model_id}/stats")
def architecture_stats(model_id: str, num_classes: int = Query(1000, ge=2, le=100000),
                       image_size: Optional[int] = Query(None, ge=16, le=1024), freeze_backbone: bool = False,
                       db: Session = Depends(get_db)):
    """Parameter counts, FLOPs estimate and per-layer summary for a given head size and input resolution."""
    a = _architecture(db, model_id)
    try:
        return _stats(a.name, num_classes, image_size or a.default_image_size, freeze_backbone)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, str(exc))


@router.get("/registry")
def list_registered(db: Session = Depends(get_db)):
    q = select(RegisteredModel).order_by(RegisteredModel.name, RegisteredModel.version.desc())
    return {"export_formats": export_formats(), "rknn": rockchip.info(), "models": [registered_out(m) for m in db.scalars(q)]}


@router.get("/registry/{model_id}")
def get_registered(model_id: uuid.UUID, db: Session = Depends(get_db)):
    return registered_out(get_or_404(db, RegisteredModel, model_id, "registered model"), detail=True)


@router.patch("/registry/{model_id}")
def set_stage(model_id: uuid.UUID, body: StageIn, db: Session = Depends(get_db)):
    m = get_or_404(db, RegisteredModel, model_id, "registered model")
    if body.stage == "production":  # one production version per model name
        for other in db.scalars(select(RegisteredModel).where(RegisteredModel.name == m.name, RegisteredModel.stage == "production")):
            other.stage = "archived"
    m.stage = body.stage
    db.commit()
    return registered_out(m, detail=True)


@router.delete("/registry/{model_id}", status_code=204)
def delete_registered(model_id: uuid.UUID, db: Session = Depends(get_db)):
    m = get_or_404(db, RegisteredModel, model_id, "registered model")
    db.delete(m)
    db.commit()
    s = get_settings().storage_dir
    shutil.rmtree(s / "registry" / str(model_id), ignore_errors=True)
    shutil.rmtree(s / "artifacts" / str(model_id), ignore_errors=True)
    return Response(status_code=204)


@router.post("/models/{model_id}/export", status_code=202)
def export_registered(model_id: uuid.UUID, body: ExportOptions, db: Session = Depends(get_db)):
    """Queue an export of a registered model (pth / torchscript / onnx / rknn). Poll the artifact for the result."""
    m = get_or_404(db, RegisteredModel, model_id, "registered model")
    if body.format not in export_formats():
        raise HTTPException(422, f"unknown format '{body.format}'; available: {export_formats()}")
    if body.format == "rknn":
        if reason := rockchip.unsupported_reason(m.model_metadata) or rockchip.info()["reason"]:
            raise HTTPException(422, reason)
        if body.target_platform not in rockchip.PLATFORMS:
            raise HTTPException(422, f"unknown Rockchip platform '{body.target_platform}'; available: {list(rockchip.PLATFORMS)}")
    art = ModelArtifact(model_id=m.id, format=body.format, options=body.model_dump())
    db.add(art)
    db.commit()
    launcher.submit("export", art.id)
    return artifact_out(art)


@router.get("/models/{model_id}/artifacts")
def list_artifacts(model_id: uuid.UUID, db: Session = Depends(get_db)):
    m = get_or_404(db, RegisteredModel, model_id, "registered model")
    return [artifact_out(a) for a in sorted(m.artifacts, key=lambda a: a.created_at, reverse=True)]


@router.get("/artifacts/{artifact_id}")
def get_artifact(artifact_id: uuid.UUID, db: Session = Depends(get_db)):
    return artifact_out(get_or_404(db, ModelArtifact, artifact_id, "artifact"))


@router.get("/artifacts/{artifact_id}/download")
def download_artifact(artifact_id: uuid.UUID, metadata: bool = False, db: Session = Depends(get_db)):
    a = get_or_404(db, ModelArtifact, artifact_id, "artifact")
    if a.status != "completed" or not a.path:
        raise HTTPException(409, f"artifact is {a.status}")
    path = Path(a.path + ".metadata.json") if metadata else Path(a.path)
    if not path.is_file() or not path.resolve().is_relative_to(get_settings().storage_dir):
        raise HTTPException(404, "artifact file is missing")
    return FileResponse(path, filename=path.name)
