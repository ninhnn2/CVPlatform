from __future__ import annotations

import uuid
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database.session import get_db
from ..models import EvaluationResult, RegisteredModel, TrainingJob
from ..schemas import EvaluationRunIn, evaluation_out
from ..services import launcher
from .deps import get_or_404

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])
MAX_IMAGE_BYTES = 20 * 2 ** 20


@router.post("/run", status_code=202)
def run_evaluation(body: EvaluationRunIn, db: Session = Depends(get_db)):
    job = get_or_404(db, TrainingJob, body.job_id, "training job")
    if not (Path(job.output_dir) / f"{body.checkpoint}.pth").exists():
        raise HTTPException(409, f"job has no '{body.checkpoint}' checkpoint yet")
    if not job.experiment.dataset_version.counts.get(body.split):
        raise HTTPException(422, f"split '{body.split}' is empty in this dataset version")
    ev = EvaluationResult(job_id=job.id, checkpoint=body.checkpoint, split=body.split)
    db.add(ev)
    db.commit()
    launcher.submit("evaluate", ev.id)
    return evaluation_out(ev)


@router.get("")
def list_evaluations(job_id: Optional[uuid.UUID] = None, db: Session = Depends(get_db)):
    q = select(EvaluationResult).order_by(EvaluationResult.created_at.desc())
    if job_id:
        q = q.where(EvaluationResult.job_id == job_id)
    return [evaluation_out(e, detail=False) for e in db.scalars(q)]


@lru_cache(maxsize=2)
def _predictor(path: str, mtime: float):
    from training_engine.inference import Predictor, load_checkpoint
    if load_checkpoint(path).get("metadata", {}).get("task") == "detection":
        from training_engine.detection import DetectionPredictor
        return DetectionPredictor(path, device="cpu")
    return Predictor(path, device="cpu")  # one image: CPU is fast enough and never competes with training for VRAM


@router.post("/predict")
def predict(file: UploadFile = File(...), job_id: Optional[uuid.UUID] = Form(None),
            model_id: Optional[uuid.UUID] = Form(None), top_k: int = Form(5, ge=1, le=20),
            conf: float = Form(0.25, ge=0.01, le=0.99),
            db: Session = Depends(get_db)):
    """Run one uploaded image through a trained model (a job's best checkpoint, or a registered model)."""
    if (job_id is None) == (model_id is None):
        raise HTTPException(422, "give exactly one of job_id or model_id")
    if model_id:
        path = Path(get_or_404(db, RegisteredModel, model_id, "registered model").checkpoint_path)
    else:
        path = Path(get_or_404(db, TrainingJob, job_id, "training job").output_dir) / "best.pth"
    if not path.exists():
        raise HTTPException(409, "no trained checkpoint available yet")
    data = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image is larger than 20 MB")
    predictor = _predictor(str(path), path.stat().st_mtime)
    try:
        if predictor.metadata.get("task") == "detection":
            return {**predictor.predict(data, conf), "task": "detection", "classes": predictor.metadata["class_names"],
                    "architecture": predictor.metadata["architecture"], "input_size": predictor.metadata["input_size"]}
        preds = predictor.predict(data, top_k)
    except ValueError:
        raise HTTPException(422, "the uploaded file is not a readable image")
    return {"predictions": preds, "architecture": predictor.metadata["architecture"],
            "input_size": predictor.metadata["input_size"]}


@router.get("/{evaluation_id}")
def get_evaluation(evaluation_id: uuid.UUID, db: Session = Depends(get_db)):
    return evaluation_out(get_or_404(db, EvaluationResult, evaluation_id, "evaluation"))
