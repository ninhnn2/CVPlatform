from __future__ import annotations

import shutil
import uuid
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..database.session import get_db
from ..models import Dataset, DatasetVersion, Experiment, LabelProject
from ..schemas import NAME, ImportLocalIn, VersionIn, dataset_out, version_out
from ..services import datasets as svc
from ..services.dataset_scan import DatasetError
from .deps import get_or_404

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _unique_name(db: Session, name: str) -> None:
    if db.scalar(select(Dataset).where(Dataset.name == name)):
        raise HTTPException(409, f"a dataset named '{name}' already exists")


@router.post("/upload", status_code=201)
def upload_dataset(background: BackgroundTasks, file: UploadFile = File(...),
                   name: str = Form(..., pattern=NAME), description: str = Form("", max_length=2000),
                   db: Session = Depends(get_db)):
    """Upload a ZIP archive. Indexing and validation continue in the background (status: processing)."""
    _unique_name(db, name)
    ds = Dataset(name=name, description=description, source_type="upload", root_path="")
    db.add(ds)
    db.flush()
    base = svc.dataset_dir(ds.id)
    raw = base / "raw"
    raw.mkdir(parents=True)
    zip_path = base / "upload.zip"
    try:
        svc.save_upload(file.file, zip_path)
        svc.extract_zip(zip_path, raw)
    except DatasetError as exc:
        shutil.rmtree(base, ignore_errors=True)
        raise HTTPException(400, str(exc))
    finally:
        zip_path.unlink(missing_ok=True)
    ds.root_path = str(raw)
    db.commit()
    background.add_task(svc.process_dataset, ds.id)
    return dataset_out(ds)


@router.post("/import", status_code=201)
def import_local(body: ImportLocalIn, background: BackgroundTasks, db: Session = Depends(get_db)):
    """Register a directory already on the server (inside IMPORT_ROOTS). Used in place, never modified."""
    _unique_name(db, body.name)
    try:
        path = svc.resolve_import_path(body.path)
    except DatasetError as exc:
        raise HTTPException(400, str(exc))
    ds = Dataset(name=body.name, description=body.description, source_type="local", root_path=str(path))
    db.add(ds)
    db.commit()
    background.add_task(svc.process_dataset, ds.id)
    return dataset_out(ds)


@router.get("/import-roots")
def import_roots():
    return [str(p) for p in get_settings().import_root_paths]


@router.get("")
def list_datasets(db: Session = Depends(get_db)):
    return [dataset_out(d) for d in db.scalars(select(Dataset).order_by(Dataset.created_at.desc()))]


@router.get("/{dataset_id}")
def get_dataset(dataset_id: uuid.UUID, db: Session = Depends(get_db)):
    return dataset_out(get_or_404(db, Dataset, dataset_id, "dataset"), detail=True)


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: uuid.UUID, db: Session = Depends(get_db)):
    ds = get_or_404(db, Dataset, dataset_id, "dataset")
    used = db.scalar(select(Experiment).join(DatasetVersion).where(DatasetVersion.dataset_id == ds.id))
    if used:
        raise HTTPException(409, "dataset is used by experiments; delete those first")
    if db.scalar(select(LabelProject).where(LabelProject.dataset_id == ds.id)):
        raise HTTPException(409, "dataset is used by a label project; delete that first")
    db.delete(ds)
    db.commit()
    svc.delete_dataset_files(ds)
    return Response(status_code=204)


@router.post("/{dataset_id}/versions", status_code=201)
def create_version(dataset_id: uuid.UUID, body: VersionIn, db: Session = Depends(get_db)):
    ds = get_or_404(db, Dataset, dataset_id, "dataset")
    if ds.status != "ready":
        raise HTTPException(409, f"dataset is {ds.status}")
    try:
        v = svc.create_version(db, ds, **body.model_dump())
    except DatasetError as exc:
        raise HTTPException(400, str(exc))
    db.commit()
    return version_out(v)


@router.get("/{dataset_id}/images")
def list_images(dataset_id: uuid.UUID, version_id: Optional[uuid.UUID] = None,
                split: Optional[str] = Query(None, pattern="^(train|val|test)$"),
                class_index: Optional[int] = Query(None, ge=0),
                only: Optional[str] = Query(None, pattern="^(corrupt|duplicate)$"),
                offset: int = Query(0, ge=0), limit: int = Query(48, ge=1, le=200), db: Session = Depends(get_db)):
    ds = get_or_404(db, Dataset, dataset_id, "dataset")
    if ds.status != "ready":
        raise HTTPException(409, f"dataset is {ds.status}")
    version = get_or_404(db, DatasetVersion, version_id, "dataset version") if version_id else None
    if version is not None and version.dataset_id != ds.id:
        raise HTTPException(400, "version belongs to another dataset")
    return svc.list_items(ds.id, version, split, class_index, only, offset, limit)


@router.get("/{dataset_id}/image")
def get_image(dataset_id: uuid.UUID, path: str, size: int = Query(256, ge=32, le=1024), boxes: bool = True,
              db: Session = Depends(get_db)):
    ds = get_or_404(db, Dataset, dataset_id, "dataset")
    try:
        data = svc.thumbnail(ds, path, size, boxes)
    except FileNotFoundError:
        raise HTTPException(404, "image not found")
    except Exception as exc:
        raise HTTPException(422, f"cannot render image: {exc}")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})
