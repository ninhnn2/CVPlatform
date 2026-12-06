"""Model Debugger: layer inspector, feature maps, Grad-CAM / saliency, gradient health, training diagnostics."""
from __future__ import annotations

import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database.session import get_db
from ..models import ModelArchitecture, TrainingJob
from ..services import datasets as dataset_svc
from .deps import get_or_404

router = APIRouter(prefix="/api/debug", tags=["debugger"])
MAX_IMAGE_BYTES = 20 * 2 ** 20


@lru_cache(maxsize=3)
def _load(kind: str, key: str, mtime: float):
    from training_engine import debugger
    return debugger.load_pretrained(key) if kind == "zoo" else debugger.load_from_checkpoint(key)


def _model(db: Session, source: str):
    """source: "job:<uuid>" (best checkpoint of a classification job) or "zoo:<architecture>" (ImageNet weights)."""
    kind, _, key = source.partition(":")
    try:
        if kind == "zoo":
            return _load("zoo", key, 0.0)
        if kind == "job":
            job = get_or_404(db, TrainingJob, uuid.UUID(key), "training job")
            path = Path(job.output_dir) / "best.pth"
            if not path.exists():
                raise HTTPException(409, "this job has no checkpoint yet")
            return _load("job", str(path), path.stat().st_mtime)
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc))
    raise HTTPException(422, "source must be job:<id> or zoo:<architecture>")


def _job(db: Session, source: str) -> Optional[TrainingJob]:
    kind, _, key = source.partition(":")
    return db.get(TrainingJob, uuid.UUID(key)) if kind == "job" else None


def _image_bytes(db: Session, source: str, file: Optional[UploadFile], dataset_path: Optional[str]) -> bytes:
    if file is not None:
        data = file.file.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image is larger than 20 MB")
        return data
    job = _job(db, source)
    if job is None or not dataset_path:
        raise HTTPException(422, "upload an image, or pick one from the job's dataset")
    root = Path(job.experiment.dataset_version.dataset.root_path).resolve()
    path = (root / dataset_path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "image not found in the dataset")
    return path.read_bytes()


@router.get("/sources")
def sources(db: Session = Depends(get_db)):
    """Models that can be opened: classification jobs with a checkpoint, and pretrained zoo architectures."""
    jobs = []
    for j in db.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc())):
        if j.experiment.configuration.config.get("task", "classification") == "classification" and (Path(j.output_dir) / "best.pth").exists():
            jobs.append({"source": f"job:{j.id}", "label": f"{j.experiment.name} - {j.experiment.architecture.display_name}",
                         "dataset": j.experiment.dataset_version.dataset.name, "status": j.status})
    zoo = [{"source": f"zoo:{a.name}", "label": f"{a.display_name} (ImageNet pretrained)"}
           for a in db.scalars(select(ModelArchitecture).where(ModelArchitecture.available, ModelArchitecture.task == "classification",
                                                               ModelArchitecture.pretrained_available).order_by(ModelArchitecture.name))]
    return {"jobs": jobs, "zoo": zoo}


@router.get("/layers")
def layers(source: str, db: Session = Depends(get_db)):
    from training_engine import debugger
    lm = _model(db, source)
    return {**debugger.layer_table(lm), "classes": lm.class_names if len(lm.class_names) <= 200 else None}


@router.get("/samples")
def samples(source: str, split: str = Query("val", pattern="^(train|val|test)$"), limit: int = Query(24, ge=1, le=100),
            class_index: Optional[int] = Query(None, ge=0), db: Session = Depends(get_db)):
    """Images from the dataset a job was trained on, with their true class, to feed the debugger."""
    from training_engine.datasets import Manifest
    job = _job(db, source)
    if job is None:
        return {"dataset_id": None, "items": []}
    dv = job.experiment.dataset_version
    items = Manifest.load(dv.manifest_path).items(split)
    if class_index is not None:
        items = [it for it in items if it[1] == class_index]
    step = max(1, len(items) // limit)
    return {"dataset_id": str(dv.dataset_id), "classes": dv.dataset.classes,
            "items": [{"path": p, "label": l} for p, l in items[::step][:limit]]}


@router.post("/activations")
def activations(source: str = Form(...), layer: str = Form(...), file: Optional[UploadFile] = File(None),
                dataset_path: Optional[str] = Form(None), max_channels: int = Form(64, ge=1, le=256),
                order: str = Form("strongest", pattern="^(strongest|index)$"), db: Session = Depends(get_db)):
    """Feature maps, activation histogram and dead channels of one layer for one image."""
    from training_engine import debugger
    lm = _model(db, source)
    try:
        return debugger.activations(lm, _image_bytes(db, source, file, dataset_path), layer, max_channels, order)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("/explain")
def explain(source: str = Form(...), method: str = Form("gradcam", pattern=r"^(gradcam|gradcam\+\+|saliency)$"),
            layer: Optional[str] = Form(None), target: Optional[int] = Form(None, ge=0),
            file: Optional[UploadFile] = File(None), dataset_path: Optional[str] = Form(None), db: Session = Depends(get_db)):
    """Grad-CAM, Grad-CAM++ or saliency heat map over the image for one class."""
    from training_engine import debugger
    lm = _model(db, source)
    try:
        return debugger.explain(lm, _image_bytes(db, source, file, dataset_path), method, layer or None, target)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


class GradientsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    split: Literal["train", "val", "test"] = "train"
    batch_size: int = Field(32, ge=2, le=128)
    seed: int = 0


@router.post("/gradients")
def gradients(body: GradientsIn, db: Session = Depends(get_db)):
    """One forward/backward pass on a real batch from the job's dataset: weights, gradients, dead units per layer."""
    import random

    import torch

    from training_engine import debugger
    from training_engine.datasets import ClassificationDataset, Manifest
    job = _job(db, body.source)
    if job is None:
        raise HTTPException(422, "gradient analysis needs labelled data, so it works on training jobs (job:<id>)")
    lm = _model(db, body.source)
    manifest = Manifest.load(job.experiment.dataset_version.manifest_path)
    n = manifest.counts().get(body.split, 0)
    if n < 2:
        raise HTTPException(422, f"split '{body.split}' has too few images")
    ds = ClassificationDataset(manifest, body.split, lm.transform)
    idx = random.Random(body.seed).sample(range(n), min(body.batch_size, n))
    batch = [ds[i] for i in idx]
    images = torch.stack([b[0] for b in batch])
    targets = torch.tensor([int(b[1]) for b in batch])
    return debugger.gradient_report(lm, images, targets)


@router.get("/diagnostics/{job_id}")
def diagnostics(job_id: uuid.UUID, db: Session = Depends(get_db)):
    """Heuristic reading of a job's training curves (overfitting, instability, learning-rate problems, imbalance, ...)."""
    from training_engine import debugger
    from training_engine.datasets import Manifest
    job = get_or_404(db, TrainingJob, job_id, "training job")
    dv = job.experiment.dataset_version
    counts = None
    if dv.dataset.task == "classification":
        per = [0] * len(dv.dataset.classes)
        for _, label in Manifest.load(dv.manifest_path).items("train"):
            per[label] += 1
        counts = per
    else:
        try:
            stats = dataset_svc.load_index(dv.dataset_id)
            per = [0] * len(dv.dataset.classes)
            for it in stats["items"]:
                for b in it.get("boxes", []):
                    per[int(b[4])] += 1
            counts = per
        except OSError:
            counts = None
    return {"job": job.experiment.name, "epochs": len(job.history), "status": job.status,
            **debugger.diagnose(job.history, job.experiment.configuration.config, counts, len(dv.dataset.classes))}
