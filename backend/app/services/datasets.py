"""Dataset manager: ingestion (ZIP upload / local import), indexing, versions, previews."""
from __future__ import annotations

import io
import json
import shutil
import stat
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Optional

from PIL import Image, ImageDraw
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from training_engine.datasets import Manifest

from ..core.config import get_settings
from ..core.logging import log
from ..database.session import session_scope
from ..models import Dataset, DatasetVersion
from .dataset_scan import IMAGE_EXT, DatasetError, build_index, make_splits, summarize, unwrap_single_dir

ALLOWED_EXT = IMAGE_EXT | {".json", ".txt", ".yaml", ".yml"}  # anything else in a ZIP is ignored


def dataset_dir(dataset_id: uuid.UUID) -> Path:
    return get_settings().subdir("datasets", str(dataset_id))


def save_upload(stream: BinaryIO, dest: Path) -> int:
    limit = get_settings().max_upload_mb * 2 ** 20
    total = 0
    with dest.open("wb") as out:
        while chunk := stream.read(2 ** 20):
            total += len(chunk)
            if total > limit:
                raise DatasetError(f"upload is larger than the {get_settings().max_upload_mb} MB limit")
            out.write(chunk)
    return total


def extract_zip(zip_path: Path, dest: Path) -> int:
    """Safe extraction: no absolute paths, no '..', no links, only known file types, bounded size."""
    s = get_settings()
    if not zipfile.is_zipfile(zip_path):
        raise DatasetError("the uploaded file is not a ZIP archive")
    budget = s.max_extracted_mb * 2 ** 20
    written = files = 0
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = PurePosixPath(info.filename.replace("\\", "/"))
            if info.is_dir() or name.suffix.lower() not in ALLOWED_EXT or "__MACOSX" in name.parts:
                continue
            if name.is_absolute() or ".." in name.parts:
                raise DatasetError(f"unsafe path in archive: {info.filename}")
            if stat.S_ISLNK(info.external_attr >> 16):
                continue
            target = (dest / Path(*name.parts)).resolve()
            if not target.is_relative_to(dest_resolved):
                raise DatasetError(f"unsafe path in archive: {info.filename}")
            files += 1
            if files > s.max_dataset_files:
                raise DatasetError(f"archive has more than {s.max_dataset_files} files")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("wb") as out:
                while chunk := src.read(2 ** 20):
                    written += len(chunk)
                    if written > budget:  # counted while writing: declared sizes cannot be trusted
                        raise DatasetError(f"archive expands beyond the {s.max_extracted_mb} MB limit")
                    out.write(chunk)
    if files == 0:
        raise DatasetError("the archive contains no images or annotation files")
    return files


def resolve_import_path(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    roots = get_settings().import_root_paths
    if not any(p == r or p.is_relative_to(r) for r in roots):
        raise DatasetError("path is outside the allowed import directories: " + ", ".join(map(str, roots)))
    if not p.is_dir():
        raise DatasetError(f"not a directory: {p}")
    return p


def load_index(dataset_id: uuid.UUID) -> dict[str, Any]:
    return json.loads((dataset_dir(dataset_id) / "index.json").read_text())


def create_version(db: Session, ds: Dataset, *, train: float = 0.7, val: float = 0.2, test: float = 0.1,
                   seed: int = 42, use_predefined: bool = False, drop_duplicates: bool = True,
                   notes: str = "") -> DatasetVersion:
    index = load_index(ds.id)
    splits = make_splits(index, train, val, test, seed, use_predefined, drop_duplicates)
    number = (db.scalar(select(func.max(DatasetVersion.version)).where(DatasetVersion.dataset_id == ds.id)) or 0) + 1
    split_config = {"mode": "predefined" if use_predefined else "random_stratified",
                    "ratios": None if use_predefined else {"train": train, "val": val, "test": test},
                    "seed": None if use_predefined else seed, "drop_duplicates": drop_duplicates}
    manifest = Manifest(root=ds.root_path, task=ds.task, format=ds.format, classes=list(ds.classes), splits=splits,
                        meta={"dataset_id": str(ds.id), "dataset_name": ds.name, "version": number, **split_config})
    path = dataset_dir(ds.id) / "versions" / f"v{number}.json"
    manifest.save(path)
    version = DatasetVersion(dataset_id=ds.id, version=number, notes=notes, split_config=split_config,
                             counts=manifest.counts(), manifest_path=str(path))
    db.add(version)
    db.flush()
    return version


def process_dataset(dataset_id: uuid.UUID) -> None:
    """Background step after ingestion: index, validate, compute statistics, create version 1."""
    with session_scope() as db:
        ds = db.get(Dataset, dataset_id)
        if ds is None:
            return
        try:
            root = Path(ds.root_path)
            if ds.source_type == "upload":
                root = unwrap_single_dir(root)
                ds.root_path = str(root)
            index = build_index(root)
            (dataset_dir(ds.id) / "index.json").write_text(json.dumps(index))
            stats, validation = summarize(index)
            ds.format, ds.task, ds.classes = index["format"], index["task"], index["classes"]
            ds.stats, ds.validation, ds.num_images = stats, validation, stats["num_images"]
            db.flush()
            create_version(db, ds, use_predefined=bool(stats["predefined_splits"].get("val")),
                           notes="created automatically on import")
            ds.status = "ready"
        except Exception as exc:
            db.rollback()
            ds = db.get(Dataset, dataset_id)
            ds.status, ds.error = "invalid", str(exc) if isinstance(exc, DatasetError) else f"{type(exc).__name__}: {exc}"
            log.exception("dataset %s failed processing", dataset_id) if not isinstance(exc, DatasetError) else None


def delete_dataset_files(ds: Dataset) -> None:
    """Removes what the platform created. A locally imported dataset's own folder is never touched."""
    shutil.rmtree(get_settings().storage_dir / "datasets" / str(ds.id), ignore_errors=True)


def list_items(dataset_id: uuid.UUID, version: Optional[DatasetVersion], split: Optional[str],
               class_index: Optional[int], only: Optional[str], offset: int, limit: int) -> dict[str, Any]:
    index = load_index(dataset_id)
    items = index["items"]
    if version is not None:
        manifest = Manifest.load(version.manifest_path)
        where = {p: s for s in ("train", "val", "test") for p, _ in manifest.splits[s]}
        items = [{**it, "split": where[it["path"]]} for it in items if it["path"] in where]
    if split:
        items = [it for it in items if it.get("split") == split]
    if class_index is not None:
        items = [it for it in items if it["label"] == class_index
                 or any(int(b[4]) == class_index for b in it.get("boxes", []))]
    if only == "corrupt":
        items = [it for it in items if not it["ok"]]
    elif only == "duplicate":
        items = [it for it in items if it.get("duplicate_of")]
    page = [{k: it.get(k) for k in ("path", "label", "split", "width", "height", "ok", "error", "duplicate_of")}
            | {"num_boxes": len(it["boxes"]) if "boxes" in it else None} for it in items[offset:offset + limit]]
    return {"total": len(items), "offset": offset, "items": page}


def thumbnail(ds: Dataset, rel_path: str, size: int, draw_boxes: bool) -> bytes:
    root = Path(ds.root_path).resolve()
    path = (root / rel_path).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.suffix.lower() not in IMAGE_EXT:
        raise FileNotFoundError(rel_path)
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        if draw_boxes and ds.task == "detection":
            item = next((it for it in load_index(ds.id)["items"] if it["path"] == rel_path), None)
            draw = ImageDraw.Draw(im)
            palette = ["#ff5252", "#40c4ff", "#69f0ae", "#ffd740", "#e040fb", "#ff6e40", "#18ffff", "#b2ff59"]
            for b in (item or {}).get("boxes", []):
                if item.get("boxes_norm"):
                    x0, y0 = (b[0] - b[2] / 2) * w, (b[1] - b[3] / 2) * h
                    x1, y1 = (b[0] + b[2] / 2) * w, (b[1] + b[3] / 2) * h
                else:
                    x0, y0, x1, y1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
                draw.rectangle([x0, y0, x1, y1], outline=palette[int(b[4]) % len(palette)], width=max(2, w // 200))
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return buf.getvalue()
