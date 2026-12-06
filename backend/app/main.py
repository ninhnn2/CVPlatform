"""FastAPI application: REST + WebSocket API, and the built frontend if present."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import select

from .api import datasets, debugger, evaluation, experiments, labeling, learning, models, system, training
from .core.config import get_settings
from .core.logging import log, setup_logging
from .database.session import init_db, session_scope
from .models import AutoLabelJob, Dataset, EvaluationResult, ModelArtifact, TrainingJob, utcnow
from .services import launcher


def recover_interrupted() -> None:
    """With the local launcher, work in flight dies with the server; say so instead of showing it as running."""
    msg = "interrupted by a server restart"
    with session_scope() as db:
        for job in db.scalars(select(TrainingJob).where(TrainingJob.status.in_(("queued", "running", "stopping")))):
            job.status, job.error, job.finished_at = "failed", msg + " - use Resume to continue from the last checkpoint", utcnow()
        for aj in db.scalars(select(AutoLabelJob).where(AutoLabelJob.status.in_(("queued", "running", "stopping")))):
            aj.status, aj.error, aj.finished_at = "failed", msg + " - use Resume to continue with the remaining images", utcnow()
        for model in (EvaluationResult, ModelArtifact):
            for row in db.scalars(select(model).where(model.status.in_(("queued", "running")))):
                row.status, row.error = "failed", msg
        for ds in db.scalars(select(Dataset).where(Dataset.status == "processing")):
            ds.status, ds.error = "invalid", msg + " - delete and import again"


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    init_db()
    with session_scope() as db:
        models.sync_architectures(db)
    if get_settings().job_launcher == "local":
        recover_interrupted()
    log.info("storage: %s | database: %s | launcher: %s", get_settings().storage_dir,
             get_settings().db_url.split("://")[0], get_settings().job_launcher)
    yield
    if get_settings().job_launcher == "local":
        from workers.supervisor import terminate_children
        launcher.shutdown()
        terminate_children()


app = FastAPI(title="CNN Training Platform", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
                   allow_methods=["*"], allow_headers=["*"])
for module in (datasets, models, training, experiments, evaluation, labeling, debugger, learning, system):
    app.include_router(module.router)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse({"detail": f"internal error: {type(exc).__name__}"}, status_code=500)


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    """Serves the built React app (frontend/dist) for every non-API path."""
    dist = get_settings().frontend_dist.resolve()
    if path.startswith(("api/", "ws/")) or not dist.is_dir():
        raise HTTPException(404, "not found")
    target = (dist / path).resolve()
    if path and target.is_file() and target.is_relative_to(dist):
        return FileResponse(target)
    return FileResponse(dist / "index.html")
