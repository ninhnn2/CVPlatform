from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database.session import get_db
from ..models import Experiment
from ..schemas import job_out
from .deps import get_or_404

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _experiment(e: Experiment, detail: bool) -> dict[str, Any]:
    return {**job_out(e.job, detail), "id": str(e.id), "job_id": str(e.job.id)}


@router.get("")
def list_experiments(db: Session = Depends(get_db)):
    return [_experiment(e, False) for e in db.scalars(select(Experiment).order_by(Experiment.created_at.desc()))]


@router.get("/compare")
def compare(ids: str = Query(..., description="comma-separated experiment ids (2-8)"), db: Session = Depends(get_db)):
    try:
        uuids = [uuid.UUID(i) for i in ids.split(",") if i]
    except ValueError:
        raise HTTPException(422, "ids must be UUIDs")
    if not 2 <= len(uuids) <= 8:
        raise HTTPException(422, "choose between 2 and 8 experiments")
    exps = [_experiment(get_or_404(db, Experiment, i, "experiment"), True) for i in uuids]
    flat = [_flatten(e["config"]) for e in exps]
    keys = sorted({k for f in flat for k in f})
    differing = [k for k in keys if k != "experiment_name" and len({repr(f.get(k)) for f in flat}) > 1]
    return {"experiments": exps, "config_keys": keys, "differing_keys": differing,
            "flat_configs": flat}


@router.get("/{experiment_id}")
def get_experiment(experiment_id: uuid.UUID, db: Session = Depends(get_db)):
    return _experiment(get_or_404(db, Experiment, experiment_id, "experiment"), True)
