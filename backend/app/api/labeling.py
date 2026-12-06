"""Auto Labeling Studio and Annotation QA: label projects, model runs, review, audit, export."""
from __future__ import annotations

import uuid
import zipfile
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..database.session import get_db
from ..models import (Annotation, AnnotationAudit, AutoLabelJob, Dataset, LabelExport, LabelImage, LabelProject,
                      TrainingJob, utcnow)
from ..schemas import NAME
from ..services import datasets as dataset_svc
from ..services import labeling as svc
from ..services import launcher
from ..services.dataset_scan import IMAGE_EXT
from .deps import get_or_404

router = APIRouter(prefix="/api/labeling", tags=["labeling"])


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectIn(_In):
    name: str = Field(pattern=NAME)
    dataset_id: uuid.UUID
    description: str = Field("", max_length=2000)
    classes: list[str] = Field(default_factory=list, max_length=1000)
    import_existing: bool = True


class ProjectPatch(_In):
    add_classes: list[str] = Field(default_factory=list, max_length=1000)
    low_confidence: Optional[float] = Field(None, ge=0, le=1)


class ClassMap(_In):
    source: str = Field(min_length=1, max_length=200)   # the model's class name, or a text prompt
    target: str = Field(min_length=1, max_length=120)   # project class (created if it does not exist)


class AutoLabelIn(_In):
    provider: str
    checkpoint: str = Field(min_length=1, max_length=400)
    classes: list[ClassMap] = Field(min_length=1, max_length=400)
    conf: float = Field(0.25, ge=0.01, le=0.99)
    iou: float = Field(0.5, ge=0.05, le=0.95)
    batch_size: int = Field(8, ge=1, le=64)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    scope: Literal["all", "unreviewed", "without_boxes"] = "unreviewed"
    limit: Optional[int] = Field(None, ge=1)


class AnnotationIn(_In):
    id: Optional[str] = None
    class_index: int = Field(ge=0)
    box: list[float] = Field(min_length=4, max_length=4)
    status: Optional[Literal["APPROVED", "REJECTED", "HUMAN_REVIEWED", "IMPORTED", "AUTO_GENERATED"]] = None


class SaveIn(_In):
    annotations: list[AnnotationIn] = Field(max_length=5000)
    image_status: Optional[Literal["approved", "rejected", "unreviewed"]] = None
    # The revision the editor loaded. If the image has changed since (another tab, a model run), the save
    # is refused instead of overwriting that change.
    revision: Optional[str] = Field(None, max_length=64)


class ReviewIn(_In):
    image_ids: list[uuid.UUID] = Field(min_length=1, max_length=5000)
    action: Literal["approved", "rejected", "unreviewed"]


class BulkIn(_In):
    """Decide many model boxes at once, e.g. reject everything a model scored below 0.3."""
    action: Literal["APPROVED", "REJECTED"]
    model: Optional[str] = None
    class_index: Optional[int] = None
    min_confidence: Optional[float] = Field(None, ge=0, le=1)
    max_confidence: Optional[float] = Field(None, ge=0, le=1)


class ExportIn(_In):
    name: Optional[str] = Field(None, pattern=NAME)
    train: float = Field(0.8, ge=0.05, le=1)
    val: float = Field(0.2, ge=0, le=0.9)
    test: float = Field(0.0, ge=0, le=0.9)
    seed: int = 42
    include_unreviewed: bool = False


def _iso(dt) -> Optional[str]:
    return dt.isoformat() if dt else None


def project_out(db: Session, p: LabelProject, detail: bool = False) -> dict[str, Any]:
    out = {"id": str(p.id), "name": p.name, "description": p.description, "dataset_id": str(p.dataset_id),
           "dataset": p.dataset.name, "classes": p.classes, "settings": svc.settings_of(p), "created_at": _iso(p.created_at)}
    stats = svc.project_stats(db, p)
    out["images"], out["annotations"] = stats["images"], stats["annotations"]
    if detail:
        out |= {"per_class": stats["per_class"], "flags": stats["flags"], "models": stats["models"],
                "flag_help": svc.FLAG_HELP}
    return out


def job_out(j: AutoLabelJob) -> dict[str, Any]:
    return {"id": str(j.id), "project_id": str(j.project_id), "provider": j.provider, "checkpoint": j.checkpoint,
            "model": j.model_key, "params": j.params, "status": j.status, "total": j.total, "processed": j.processed,
            "progress": round(j.processed / j.total, 4) if j.total else 0, "num_boxes": j.num_boxes,
            "num_failed": len(j.failed or []), "failed": (j.failed or [])[:100], "info": j.info, "error": j.error,
            "created_at": _iso(j.created_at), "started_at": _iso(j.started_at), "finished_at": _iso(j.finished_at)}


def image_out(i: LabelImage) -> dict[str, Any]:
    return {"id": str(i.id), "path": i.path, "width": i.width, "height": i.height, "status": i.status,
            "flags": i.flags or [], "priority": i.priority, "num_boxes": i.num_boxes, "models": i.models or []}


def export_out(e: LabelExport) -> dict[str, Any]:
    return {"id": str(e.id), "number": e.number, "path": e.path, "dataset_id": str(e.dataset_id) if e.dataset_id else None,
            "options": e.options, "counts": e.counts, "created_at": _iso(e.created_at)}


def _fail(exc: Exception):
    raise HTTPException(400, str(exc))


# ---- providers ----------------------------------------------------------------

@router.get("/providers")
def providers(db: Session = Depends(get_db)):
    """Model families that can label images, with what is really installed, plus detectors trained here."""
    from dataclasses import asdict

    from ai_providers import list_providers
    out = []
    for info in list_providers():
        d = asdict(info)
        if info.key == "trained":
            d["checkpoints"] = []
            jobs = db.scalars(select(TrainingJob).order_by(TrainingJob.created_at.desc()))
            for j in jobs:
                if (Path(j.output_dir) / "best.pt").is_file():
                    d["checkpoints"].append({"id": str(j.id), "label": f"{j.experiment.name} ({j.experiment.architecture.display_name})",
                                             "classes": j.experiment.dataset_version.dataset.classes})
            if not d["checkpoints"]:
                d["available"], d["unavailable_reason"] = False, "no detection model has been trained on this platform yet"
        out.append(d)
    return out


def resolve_checkpoint(db: Session, provider: str, checkpoint: str) -> tuple[str, str]:
    """Returns (what the provider loads, a readable version label)."""
    if provider != "trained":
        return checkpoint, checkpoint
    try:
        job = db.get(TrainingJob, uuid.UUID(checkpoint))
    except ValueError:
        job = None
    path = Path(job.output_dir) / "best.pt" if job else None
    if path is None or not path.is_file():
        raise HTTPException(422, "trained checkpoint not found")
    return str(path), f"{job.experiment.name}@{str(job.id)[:8]}"


# ---- projects -----------------------------------------------------------------

@router.get("/projects")
def list_projects(db: Session = Depends(get_db)):
    return [project_out(db, p) for p in db.scalars(select(LabelProject).order_by(LabelProject.created_at.desc()))]


@router.post("/projects", status_code=201)
def create_project(body: ProjectIn, db: Session = Depends(get_db)):
    if db.scalar(select(LabelProject).where(LabelProject.name == body.name)):
        raise HTTPException(409, f"a label project named '{body.name}' already exists")
    ds = get_or_404(db, Dataset, body.dataset_id, "dataset")
    try:
        p = svc.create_project(db, ds, body.name, body.description, [c.strip() for c in body.classes if c.strip()],
                               body.import_existing)
    except svc.LabelingError as exc:
        _fail(exc)
    db.commit()
    return project_out(db, p, detail=True)


@router.get("/projects/{project_id}")
def get_project(project_id: uuid.UUID, db: Session = Depends(get_db)):
    return project_out(db, get_or_404(db, LabelProject, project_id, "label project"), detail=True)


@router.patch("/projects/{project_id}")
def patch_project(project_id: uuid.UUID, body: ProjectPatch, db: Session = Depends(get_db)):
    p = get_or_404(db, LabelProject, project_id, "label project")
    new = [c.strip() for c in body.add_classes if c.strip() and c.strip() not in p.classes]
    if new:
        p.classes = [*p.classes, *dict.fromkeys(new)]   # append only: existing indices keep their meaning
    if body.low_confidence is not None:
        p.settings = {**(p.settings or {}), "low_confidence": body.low_confidence}
        db.flush()
        svc.refresh_project(db, p)
    db.commit()
    return project_out(db, p, detail=True)


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(project_id: uuid.UUID, db: Session = Depends(get_db)):
    p = get_or_404(db, LabelProject, project_id, "label project")
    if db.scalar(select(AutoLabelJob).where(AutoLabelJob.project_id == p.id, AutoLabelJob.status.in_(("queued", "running", "stopping")))):
        raise HTTPException(409, "an auto-label job is still running for this project; stop it first")
    for model in (Annotation, LabelImage, AutoLabelJob, LabelExport, AnnotationAudit):
        db.query(model).filter(model.project_id == p.id).delete(synchronize_session=False)
    db.delete(p)
    db.commit()
    svc.delete_project_files(project_id)
    return Response(status_code=204)


# ---- images and review --------------------------------------------------------

@router.get("/projects/{project_id}/images")
def list_images(project_id: uuid.UUID, status: Optional[str] = Query(None, pattern="^(unreviewed|approved|rejected)$"),
                flag: Optional[str] = None, class_index: Optional[int] = Query(None, ge=0), model: Optional[str] = None,
                has_boxes: Optional[bool] = None, sort: str = Query("priority", pattern="^(priority|path)$"),
                offset: int = Query(0, ge=0), limit: int = Query(60, ge=1, le=500), db: Session = Depends(get_db)):
    """The review queue. sort=priority puts the images most worth a look first (active learning)."""
    get_or_404(db, LabelProject, project_id, "label project")
    q = select(LabelImage).where(LabelImage.project_id == project_id)
    if status:
        q = q.where(LabelImage.status == status)
    if has_boxes is not None:
        q = q.where(LabelImage.num_boxes > 0 if has_boxes else LabelImage.num_boxes == 0)
    if class_index is not None:
        q = q.where(LabelImage.id.in_(select(Annotation.image_id).where(
            Annotation.project_id == project_id, Annotation.class_index == class_index, Annotation.status != "REJECTED")))
    q = q.order_by(LabelImage.priority.desc(), LabelImage.path) if sort == "priority" else q.order_by(LabelImage.path)
    if flag or model:   # JSON lists: filtered here so the query stays portable between SQLite and PostgreSQL
        rows = [i for i in db.scalars(q) if (not flag or flag in (i.flags or [])) and (not model or model in (i.models or []))]
        total, page = len(rows), rows[offset:offset + limit]
    else:
        total = db.scalar(select(func.count()).select_from(q.order_by(None).subquery()))
        page = list(db.scalars(q.offset(offset).limit(limit)))
    return {"total": total, "offset": offset, "items": [image_out(i) for i in page]}


def _image(db: Session, image_id: uuid.UUID) -> tuple[LabelImage, LabelProject]:
    image = get_or_404(db, LabelImage, image_id, "image")
    return image, db.get(LabelProject, image.project_id)


@router.get("/images/{image_id}")
def get_image(image_id: uuid.UUID, db: Session = Depends(get_db)):
    image, project = _image(db, image_id)
    history = db.scalars(select(AnnotationAudit).where(AnnotationAudit.image_id == image.id)
                         .order_by(AnnotationAudit.created_at.desc()).limit(100))
    return {**image_out(image), "classes": project.classes, "flag_help": svc.FLAG_HELP, "revision": svc.revision(image),
            "annotations": [svc.ann_out(a) for a in sorted(image.annotations, key=lambda a: (a.created_at.replace(tzinfo=None), str(a.id)))],
            "history": [{"action": h.action, "actor": h.actor, "annotation_id": str(h.annotation_id) if h.annotation_id else None,
                         "before": h.before, "after": h.after, "at": _iso(h.created_at)} for h in history]}


@router.get("/images/{image_id}/file")
def image_file(image_id: uuid.UUID, db: Session = Depends(get_db)):
    image, project = _image(db, image_id)
    root = Path(project.dataset.root_path).resolve()
    path = (root / image.path).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in IMAGE_EXT:
        raise HTTPException(404, "image file not found")
    return FileResponse(path, headers={"Cache-Control": "max-age=3600"})


@router.get("/images/{image_id}/thumb")
def image_thumb(image_id: uuid.UUID, size: int = Query(256, ge=32, le=1024), db: Session = Depends(get_db)):
    """Thumbnail with the current (non-rejected) boxes drawn in."""
    import io

    from PIL import Image, ImageDraw
    image, project = _image(db, image_id)
    root = Path(project.dataset.root_path).resolve()
    path = (root / image.path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(404, "image file not found")
    palette = ["#ff5252", "#40c4ff", "#69f0ae", "#ffd740", "#e040fb", "#ff6e40", "#18ffff", "#b2ff59"]
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        w, h = im.size
        draw = ImageDraw.Draw(im)
        for a in image.annotations:
            if a.status != "REJECTED":
                draw.rectangle([a.x1 * w, a.y1 * h, a.x2 * w, a.y2 * h], outline=palette[a.class_index % len(palette)], width=2)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.put("/images/{image_id}/annotations")
def save_annotations(image_id: uuid.UUID, body: SaveIn, db: Session = Depends(get_db)):
    """Save the editor's state for one image. Every difference from the stored state is written to the audit log."""
    image, project = _image(db, image_id)
    if body.revision is not None and body.revision != svc.revision(image):
        raise HTTPException(409, "This image was changed somewhere else since you opened it (another tab, another "
                                 "person, or a model run). Reload the image to see its current state; nothing was saved.")
    try:
        changes = svc.save_annotations(db, project, image, [a.model_dump() for a in body.annotations])
        if body.image_status:
            svc.set_image_status(db, image, body.image_status)
    except svc.LabelingError as exc:
        db.rollback()
        _fail(exc)
    svc.refresh_image(image, svc.settings_of(project), svc.rare_classes(db, project))
    db.commit()
    return {"changes": changes, **get_image(image_id, db)}


@router.post("/projects/{project_id}/review")
def review_images(project_id: uuid.UUID, body: ReviewIn, db: Session = Depends(get_db)):
    """Batch approve / reject / reset whole images."""
    project = get_or_404(db, LabelProject, project_id, "label project")
    cfg, rare = svc.settings_of(project), svc.rare_classes(db, project)
    n = 0
    for image in db.scalars(select(LabelImage).where(LabelImage.project_id == project.id, LabelImage.id.in_(body.image_ids))):
        if image.status != body.action:
            svc.set_image_status(db, image, body.action)
            svc.refresh_image(image, cfg, rare)
            n += 1
    db.commit()
    return {"changed": n}


@router.post("/projects/{project_id}/annotations/bulk")
def bulk_annotations(project_id: uuid.UUID, body: BulkIn, db: Session = Depends(get_db)):
    """Approve or reject every still-undecided model box that matches the filter (on unreviewed images)."""
    project = get_or_404(db, LabelProject, project_id, "label project")
    q = (select(Annotation).join(LabelImage, LabelImage.id == Annotation.image_id)
         .where(Annotation.project_id == project.id, Annotation.status == "AUTO_GENERATED", LabelImage.status == "unreviewed"))
    if body.class_index is not None:
        q = q.where(Annotation.class_index == body.class_index)
    if body.min_confidence is not None:
        q = q.where(Annotation.confidence >= body.min_confidence)
    if body.max_confidence is not None:
        q = q.where(Annotation.confidence <= body.max_confidence)
    touched: dict[uuid.UUID, LabelImage] = {}
    n = 0
    for a in db.scalars(q):
        if body.model and f"{a.model_name}:{a.model_version}" != body.model:
            continue
        before = svc._snapshot(a)
        a.status = body.action
        svc.audit(db, a.image, "approve" if body.action == "APPROVED" else "reject", a, before, svc._snapshot(a))
        touched[a.image_id] = a.image
        n += 1
    db.flush()
    cfg, rare = svc.settings_of(project), svc.rare_classes(db, project)
    for image in touched.values():
        svc.refresh_image(image, cfg, rare)
    db.commit()
    return {"changed": n, "images": len(touched)}


@router.get("/projects/{project_id}/audit")
def audit_log(project_id: uuid.UUID, limit: int = Query(200, ge=1, le=2000), offset: int = Query(0, ge=0),
              db: Session = Depends(get_db)):
    get_or_404(db, LabelProject, project_id, "label project")
    q = select(AnnotationAudit).where(AnnotationAudit.project_id == project_id)
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = list(db.scalars(q.order_by(AnnotationAudit.created_at.desc()).offset(offset).limit(limit)))
    paths = dict(db.execute(select(LabelImage.id, LabelImage.path).where(LabelImage.id.in_({r.image_id for r in rows}))).all())
    return {"total": total, "items": [{"at": _iso(r.created_at), "actor": r.actor, "action": r.action, "image_id": str(r.image_id),
                                       "path": paths.get(r.image_id), "before": r.before, "after": r.after} for r in rows]}


# ---- auto-label jobs ----------------------------------------------------------

@router.post("/projects/{project_id}/autolabel", status_code=202)
def start_autolabel(project_id: uuid.UUID, body: AutoLabelIn, db: Session = Depends(get_db)):
    """Queue a model run over the project's images. Runs in a worker process, never in this request."""
    from ai_providers import ProviderError, create_provider
    project = get_or_404(db, LabelProject, project_id, "label project")
    try:
        create_provider(body.provider)
    except ProviderError as exc:
        raise HTTPException(422, str(exc))
    path, version = resolve_checkpoint(db, body.provider, body.checkpoint)
    targets = [c.target.strip() for c in body.classes]
    new = [t for t in dict.fromkeys(targets) if t not in project.classes]
    if new:
        project.classes = [*project.classes, *new]
    params = body.model_dump(exclude={"provider", "checkpoint"})
    params["checkpoint_path"] = path
    job = AutoLabelJob(project_id=project.id, provider=body.provider, checkpoint=version,
                       model_key=f"{body.provider}:{version}", params=params)
    db.add(job)
    db.commit()
    launcher.submit("autolabel", job.id)
    return job_out(job)


@router.get("/projects/{project_id}/jobs")
def list_jobs(project_id: uuid.UUID, db: Session = Depends(get_db)):
    q = select(AutoLabelJob).where(AutoLabelJob.project_id == project_id).order_by(AutoLabelJob.created_at.desc())
    return [job_out(j) for j in db.scalars(q)]


@router.get("/jobs/{job_id}")
def get_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    return job_out(get_or_404(db, AutoLabelJob, job_id, "auto-label job"))


@router.post("/jobs/{job_id}/stop")
def stop_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    job = get_or_404(db, AutoLabelJob, job_id, "auto-label job")
    if job.status == "queued":
        job.status, job.finished_at = "stopped", utcnow()
    elif job.status == "running":
        job.status = "stopping"   # the worker checks between batches
    elif job.status != "stopping":
        raise HTTPException(409, f"job is already {job.status}")
    db.commit()
    return job_out(job)


@router.post("/jobs/{job_id}/resume")
def resume_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    """Continue a stopped or failed job; images it already finished are skipped."""
    job = get_or_404(db, AutoLabelJob, job_id, "auto-label job")
    if job.status not in ("stopped", "failed"):
        raise HTTPException(409, f"only stopped or failed jobs can be resumed (job is {job.status})")
    job.status, job.error, job.finished_at = "queued", None, None
    db.commit()
    launcher.submit("autolabel", job.id)
    return job_out(job)


@router.get("/projects/{project_id}/compare")
def compare_models(project_id: uuid.UUID, db: Session = Depends(get_db)):
    """How the models that labelled this project relate: boxes each proposed, and how many another model confirmed."""
    get_or_404(db, LabelProject, project_id, "label project")
    stats: dict[str, dict[str, Any]] = {}
    confirmed_labels = total_labels = 0
    for a in db.scalars(select(Annotation).where(Annotation.project_id == project_id)):
        if a.source == "model":
            s = stats.setdefault(f"{a.model_name}:{a.model_version}", {"proposed": 0, "confirmed_by_other": 0, "confirms_others": 0,
                                                                         "approved": 0, "rejected": 0, "conf_sum": 0.0})
            s["proposed"] += 1
            s["conf_sum"] += a.confidence or 0
            s["confirmed_by_other"] += bool(a.agreed_by)
            s["approved"] += a.status in ("APPROVED", "HUMAN_REVIEWED")
            s["rejected"] += a.status == "REJECTED"
        elif a.source == "imported":
            total_labels += 1
            confirmed_labels += bool(a.agreed_by)
        for other in a.agreed_by or []:
            stats.setdefault(other, {"proposed": 0, "confirmed_by_other": 0, "confirms_others": 0, "approved": 0,
                                     "rejected": 0, "conf_sum": 0.0})["confirms_others"] += 1
    rows = [{"model": k, **{x: v[x] for x in ("proposed", "confirmed_by_other", "confirms_others", "approved", "rejected")},
             "mean_confidence": round(v["conf_sum"] / v["proposed"], 4) if v["proposed"] else None} for k, v in sorted(stats.items())]
    return {"models": rows, "imported_labels": {"total": total_labels, "confirmed_by_a_model": confirmed_labels},
            "note": "Agreement between models is evidence, not proof: models share blind spots. Use it to decide what to look at."}


# ---- export -------------------------------------------------------------------

@router.post("/projects/{project_id}/export", status_code=201)
def export_project(project_id: uuid.UUID, body: ExportIn, background: BackgroundTasks, db: Session = Depends(get_db)):
    """Write the reviewed labels as a new YOLO dataset (a new numbered export) and register it for training."""
    project = get_or_404(db, LabelProject, project_id, "label project")
    try:
        export = svc.export_project(db, project, **body.model_dump())
    except svc.LabelingError as exc:
        db.rollback()
        _fail(exc)
    db.commit()
    background.add_task(dataset_svc.process_dataset, export.dataset_id)
    return export_out(export)


@router.get("/projects/{project_id}/exports")
def list_exports(project_id: uuid.UUID, db: Session = Depends(get_db)):
    q = select(LabelExport).where(LabelExport.project_id == project_id).order_by(LabelExport.number.desc())
    return [export_out(e) for e in db.scalars(q)]


@router.get("/exports/{export_id}/download")
def download_export(export_id: uuid.UUID, db: Session = Depends(get_db)):
    e = get_or_404(db, LabelExport, export_id, "export")
    root = Path(e.path)
    if not root.is_dir() or not root.resolve().is_relative_to(get_settings().storage_dir):
        raise HTTPException(404, "export files are missing")
    zip_path = root.parent / f"v{e.number}.zip"
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:   # images are already compressed
            for f in sorted(root.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(root).as_posix())
        tmp.replace(zip_path)
    return FileResponse(zip_path, filename=f"{e.options.get('dataset_name', 'labels')}.zip", media_type="application/zip")
