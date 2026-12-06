from __future__ import annotations

import asyncio
import platform
import sys
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from training_engine.exporters import export_formats
from training_engine.trainers import supported_tasks

from ..core.config import get_settings
from ..database.session import get_db, session_scope
from ..models import Dataset, Experiment, ModelArchitecture, RegisteredModel, TrainingJob
from ..schemas import job_out
from ..services import system as sysmon
from .training import read_events

router = APIRouter(tags=["system"])


@router.get("/api/system/gpu")
def gpu():
    return sysmon.gpu_info()


@router.get("/api/system/resources")
def resources():
    return {**sysmon.resources(), "gpu": sysmon.gpu_info()}


@router.get("/api/system/storage")
def storage():
    return sysmon.storage_usage()


@router.get("/api/system/health")
def health(db: Session = Depends(get_db)):
    s = get_settings()
    checks = {}
    try:
        db.execute(text("SELECT 1"))
        checks["database"] = {"ok": True, "detail": s.db_url.split("://")[0]}
    except Exception as exc:
        checks["database"] = {"ok": False, "detail": str(exc)}
    if s.job_launcher == "celery":
        try:
            import redis
            redis.Redis.from_url(s.redis_url, socket_connect_timeout=1).ping()
            checks["redis"] = {"ok": True, "detail": "broker reachable"}
        except Exception as exc:
            checks["redis"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
        try:
            from workers.celery_app import celery_app
            workers = celery_app.control.inspect(timeout=1).ping() or {}
            checks["worker"] = {"ok": bool(workers), "detail": f"{len(workers)} Celery worker(s) online"}
        except Exception as exc:
            checks["worker"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    else:
        checks["worker"] = {"ok": True, "detail": "local launcher (jobs run as subprocesses of the API server)"}
    g = sysmon.gpu_info()
    checks["gpu"] = {"ok": g["available"], "detail": g["gpus"][0]["name"] if g["available"] else g.get("reason", "none")}
    checks["mlflow"] = {"ok": s.mlflow_uri is not None, "detail": s.mlflow_uri or "disabled"}
    return {"status": "ok" if checks["database"]["ok"] and checks["worker"]["ok"] else "degraded", "checks": checks}


@router.get("/api/system/info")
def info():
    import torch
    import torchvision
    s = get_settings()
    return {
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "torchvision": torchvision.__version__,
                     "cuda": torch.version.cuda, "platform": platform.platform()},
        "settings": {"storage_dir": str(s.storage_dir), "database": s.db_url.split("://")[0],
                     "job_launcher": s.job_launcher, "mlflow_tracking_uri": s.mlflow_uri or "disabled",
                     "mlflow_ui_url": s.mlflow_ui_url, "import_roots": [str(p) for p in s.import_root_paths],
                     "max_upload_mb": s.max_upload_mb},
        "capabilities": {"trainable_tasks": supported_tasks(), "export_formats": export_formats()},
    }


@router.get("/api/system/summary")
def summary(db: Session = Depends(get_db)):
    by_status = dict(db.execute(select(TrainingJob.status, func.count()).group_by(TrainingJob.status)).all())
    recent = db.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc()).limit(8))
    return {
        "datasets": db.scalar(select(func.count()).select_from(Dataset)),
        "architectures": db.scalar(select(func.count()).select_from(ModelArchitecture).where(ModelArchitecture.available)),
        "registered_models": db.scalar(select(func.count()).select_from(RegisteredModel)),
        "experiments": db.scalar(select(func.count()).select_from(Experiment)),
        "jobs": {k: by_status.get(k, 0) for k in ("queued", "running", "stopping", "stopped", "completed", "failed")},
        "recent": [job_out(j) for j in recent],
    }


@router.websocket("/ws/system")
async def ws_system(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            await ws.send_json({**sysmon.resources(), "gpu": sysmon.gpu_info()})
            await asyncio.sleep(2)
    except (WebSocketDisconnect, RuntimeError):
        pass


@router.websocket("/ws/jobs/{job_id}")
async def ws_job(ws: WebSocket, job_id: uuid.UUID):
    """Streams a job's events: replays the log from the start, then follows it live."""
    await ws.accept()
    with session_scope() as db:
        job = db.get(TrainingJob, job_id)
        path = Path(job.output_dir) / "events.jsonl" if job else None
    if path is None:
        await ws.close(code=4404)
        return
    offset = 0
    try:
        while True:
            events, offset = read_events(path, offset)
            if events:
                await ws.send_json({"events": events})
            await asyncio.sleep(0.5)
    except (WebSocketDisconnect, RuntimeError):
        pass
