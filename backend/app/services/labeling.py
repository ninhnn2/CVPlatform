"""Labelling: projects, merging model predictions, review suggestions, audit trail, export.

Rules that hold everywhere in this module:
  * the dataset's own files are never written to;
  * a model never changes or removes an annotation a person has touched;
  * every change made by a person is recorded in the audit table;
  * an export is a new numbered directory, never a rewrite of an earlier one.
"""
from __future__ import annotations

import os
import random
import shutil
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import yaml
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..models import (Annotation, AnnotationAudit, AutoLabelJob, Dataset, LabelExport, LabelImage, LabelProject, utcnow)
from . import datasets as dataset_svc

ACTIVE = ("IMPORTED", "AUTO_GENERATED", "HUMAN_REVIEWED", "APPROVED")   # everything except REJECTED
UNREVIEWED = ("IMPORTED", "AUTO_GENERATED")
DEFAULT_SETTINGS = {"low_confidence": 0.5, "merge_iou": 0.6, "duplicate_iou": 0.85, "conflict_iou": 0.7}
FLAG_HELP = {
    "low_confidence": "a model box is below the low-confidence threshold",
    "model_disagreement": "models that processed this image did not all find the same boxes",
    "label_not_confirmed": "an existing label was not found by the model (label noise, or a model miss)",
    "possible_missing_label": "a model found an object that the existing labels do not contain",
    "duplicate_boxes": "two boxes of the same class overlap almost completely",
    "class_conflict": "boxes of different classes cover the same object",
    "invalid_box": "a box is empty, tiny, or outside the image",
    "no_boxes": "a model processed this image and found nothing",
    "rare_class": "contains a class with few examples in this project",
}


class LabelingError(ValueError):
    pass


def settings_of(project: LabelProject) -> dict[str, float]:
    return {**DEFAULT_SETTINGS, **(project.settings or {})}


def box_of(a: Annotation) -> tuple[float, float, float, float]:
    return (a.x1, a.y1, a.x2, a.y2)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def ann_out(a: Annotation) -> dict[str, Any]:
    return {"id": str(a.id), "class_index": a.class_index, "box": [a.x1, a.y1, a.x2, a.y2], "confidence": a.confidence,
            "source": a.source, "model_name": a.model_name, "model_version": a.model_version, "status": a.status,
            "agreed_by": a.agreed_by or [], "created_at": a.created_at.isoformat() if a.created_at else None,
            "updated_at": a.updated_at.isoformat() if a.updated_at else None}


def revision(image: LabelImage) -> str:
    """Fingerprint of an image's label state. An editor sends back the one it loaded; a different
    current value means someone else changed the image in between."""
    import hashlib
    rows = sorted((str(a.id), a.class_index, round(a.x1, 6), round(a.y1, 6), round(a.x2, 6), round(a.y2, 6), a.status,
                   tuple(a.agreed_by or [])) for a in image.annotations)
    return hashlib.sha1(repr((image.status, rows)).encode()).hexdigest()[:16]


def _snapshot(a: Annotation) -> dict[str, Any]:
    return {"class_index": a.class_index, "box": [round(v, 5) for v in box_of(a)], "status": a.status,
            "source": a.source, "model": a.model_name, "confidence": a.confidence}


def audit(db: Session, image: LabelImage, action: str, annotation: Optional[Annotation] = None,
          before: Optional[dict] = None, after: Optional[dict] = None, actor: str = "local-user") -> None:
    db.add(AnnotationAudit(project_id=image.project_id, image_id=image.id, action=action, actor=actor,
                           annotation_id=annotation.id if annotation is not None else None, before=before, after=after))


# ---- review suggestions and active-learning priority --------------------------

def analyze(anns: Sequence[Annotation], models: Sequence[str], cfg: dict[str, float],
            rare_classes: Iterable[int] = ()) -> tuple[list[str], float]:
    """Flags and a 0..1 priority for one image. Heuristics that say where to look, not what is wrong."""
    active = [a for a in anns if a.status != "REJECTED"]
    open_ = [a for a in active if a.status in UNREVIEWED]
    flags: list[str] = []
    score = 0.0
    model_conf = [a.confidence for a in open_ if a.source == "model" and a.confidence is not None]
    if model_conf:
        if min(model_conf) < cfg["low_confidence"]:
            flags.append("low_confidence")
        score += 0.35 * (1.0 - min(model_conf))
    has_imported = any(a.source == "imported" for a in active)
    undecided = 0
    for a in open_:
        seen_by = set(a.agreed_by or []) | ({f"{a.model_name}:{a.model_version}"} if a.source == "model" else set())
        if not set(models) - seen_by:
            continue
        if a.source == "imported":
            flags.append("label_not_confirmed")
            undecided += 1
        elif has_imported:
            flags.append("possible_missing_label")
            undecided += 1
        elif len(models) > 1:
            flags.append("model_disagreement")
            undecided += 1
    if undecided:
        score += 0.3 * min(1.0, undecided / max(len(open_), 1) + 0.25)
    structural = 0
    for i, a in enumerate(active):
        w, h = a.x2 - a.x1, a.y2 - a.y1
        if w < 0.002 or h < 0.002 or min(box_of(a)) < -1e-6 or max(box_of(a)) > 1 + 1e-6:
            flags.append("invalid_box")
            structural += 1
        for b in active[i + 1:]:
            v = iou(box_of(a), box_of(b))
            if a.class_index == b.class_index and v >= cfg["duplicate_iou"]:
                flags.append("duplicate_boxes")
                structural += 1
            elif a.class_index != b.class_index and v >= cfg["conflict_iou"]:
                flags.append("class_conflict")
                structural += 1
    score += min(0.2, 0.1 * structural)
    if models and not active:
        flags.append("no_boxes")
        score += 0.15
    rare = set(rare_classes)
    if rare and any(a.class_index in rare for a in active):
        flags.append("rare_class")
        score += 0.1
    return sorted(set(flags)), round(min(score, 1.0), 4)


def rare_classes(db: Session, project: LabelProject) -> set[int]:
    """Classes with fewer than a fifth of the median number of boxes."""
    rows = db.execute(select(Annotation.class_index, func.count()).where(
        Annotation.project_id == project.id, Annotation.status != "REJECTED").group_by(Annotation.class_index)).all()
    counts = {i: 0 for i in range(len(project.classes))} | dict(rows)
    if len(counts) < 2:
        return set()
    median = sorted(counts.values())[len(counts) // 2]
    return {i for i, n in counts.items() if n < 0.2 * median}


def refresh_image(image: LabelImage, cfg: dict[str, float], rare: Iterable[int] = ()) -> None:
    image.num_boxes = sum(1 for a in image.annotations if a.status != "REJECTED")
    if image.status == "unreviewed":
        image.flags, image.priority = analyze(image.annotations, image.models or [], cfg, rare)
    else:
        image.flags, image.priority = [], 0.0


def refresh_project(db: Session, project: LabelProject) -> None:
    cfg, rare = settings_of(project), rare_classes(db, project)
    for image in db.scalars(select(LabelImage).where(LabelImage.project_id == project.id)):
        refresh_image(image, cfg, rare)


# ---- projects ----------------------------------------------------------------

def create_project(db: Session, ds: Dataset, name: str, description: str, classes: list[str],
                   import_existing: bool) -> LabelProject:
    if ds.status != "ready":
        raise LabelingError(f"dataset is {ds.status}")
    if ds.task == "classification":
        raise LabelingError("this is a classification dataset; box labelling needs images or a detection dataset")
    index = dataset_svc.load_index(ds.id)
    names = list(dict.fromkeys([*(index["classes"] if import_existing else []), *classes]))
    project = LabelProject(name=name, description=description, dataset_id=ds.id, classes=names, settings={})
    db.add(project)
    db.flush()
    images, anns = [], []
    for it in index["items"]:
        if not it.get("ok"):
            continue
        img_id = uuid.uuid4()
        boxes = it.get("boxes") or [] if import_existing else []
        w, h = it["width"], it["height"]
        n = 0
        for b in boxes:
            if it.get("boxes_norm"):   # YOLO: centre x, centre y, width, height (normalised)
                x1, y1, x2, y2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
            else:                      # COCO: x, y, width, height (pixels)
                x1, y1, x2, y2 = b[0] / w, b[1] / h, (b[0] + b[2]) / w, (b[1] + b[3]) / h
            anns.append({"id": uuid.uuid4(), "project_id": project.id, "image_id": img_id, "class_index": int(b[4]),
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2, "source": "imported", "status": "IMPORTED",
                         "agreed_by": [], "created_at": utcnow(), "updated_at": utcnow()})
            n += 1
        images.append({"id": img_id, "project_id": project.id, "path": it["path"], "width": w, "height": h,
                       "status": "unreviewed", "flags": [], "priority": 0.0, "num_boxes": n, "models": [],
                       "created_at": utcnow()})
    if not images:
        raise LabelingError("the dataset has no readable images")
    db.execute(LabelImage.__table__.insert(), images)
    if anns:
        db.execute(Annotation.__table__.insert(), anns)
    return project


def project_stats(db: Session, project: LabelProject) -> dict[str, Any]:
    pid = project.id
    img = dict(db.execute(select(LabelImage.status, func.count()).where(LabelImage.project_id == pid)
                          .group_by(LabelImage.status)).all())
    ann = dict(db.execute(select(Annotation.status, func.count()).where(Annotation.project_id == pid)
                          .group_by(Annotation.status)).all())
    per_class = dict(db.execute(select(Annotation.class_index, func.count()).where(
        Annotation.project_id == pid, Annotation.status != "REJECTED").group_by(Annotation.class_index)).all())
    flags: Counter[str] = Counter()
    for (f,) in db.execute(select(LabelImage.flags).where(LabelImage.project_id == pid, LabelImage.status == "unreviewed")):
        flags.update(f or [])
    models = db.execute(select(Annotation.model_name, Annotation.model_version, func.count(), func.avg(Annotation.confidence))
                        .where(Annotation.project_id == pid, Annotation.source == "model")
                        .group_by(Annotation.model_name, Annotation.model_version)).all()
    return {
        "images": {k: img.get(k, 0) for k in ("unreviewed", "approved", "rejected")} | {"total": sum(img.values())},
        "annotations": {k: ann.get(k, 0) for k in ("IMPORTED", "AUTO_GENERATED", "HUMAN_REVIEWED", "APPROVED", "REJECTED")},
        "per_class": [{"class": c, "index": i, "count": per_class.get(i, 0)} for i, c in enumerate(project.classes)],
        "flags": [{"flag": k, "count": v, "help": FLAG_HELP.get(k, "")} for k, v in flags.most_common()],
        "models": [{"model": f"{n}:{v}", "boxes": c, "mean_confidence": round(a, 4) if a is not None else None}
                   for n, v, c, a in models],
    }


# ---- merging model predictions ------------------------------------------------

def apply_detections(db: Session, image: LabelImage, dets: Sequence[tuple[int, float, Sequence[float]]],
                     provider: str, checkpoint: str, job_id: uuid.UUID, merge_iou: float) -> int:
    """Adds a model's boxes to an image. A box that matches an existing one (same class, IoU >= merge_iou)
    is recorded as agreement on that annotation instead of a second box. Returns how many were added."""
    key = f"{provider}:{checkpoint}"
    existing = [a for a in image.annotations if a.status != "REJECTED"]
    rejected = [a for a in image.annotations if a.status == "REJECTED"]
    added = 0
    for cls, score, box in sorted(dets, key=lambda d: -d[1]):
        match = max((a for a in existing if a.class_index == cls), key=lambda a: iou(box_of(a), box), default=None)
        if match is not None and iou(box_of(match), box) >= merge_iou:
            own = f"{match.model_name}:{match.model_version}" if match.source == "model" else None
            if key != own and key not in (match.agreed_by or []):
                match.agreed_by = [*(match.agreed_by or []), key]
            continue
        if any(a.class_index == cls and iou(box_of(a), box) >= merge_iou for a in rejected):
            continue   # a person already rejected this box; do not bring it back
        a = Annotation(project_id=image.project_id, image_id=image.id, class_index=cls, x1=box[0], y1=box[1],
                       x2=box[2], y2=box[3], confidence=score, source="model", model_name=provider,
                       model_version=checkpoint, job_id=job_id, status="AUTO_GENERATED", agreed_by=[])
        image.annotations.append(a)
        existing.append(a)
        added += 1
    if key not in (image.models or []):
        image.models = [*(image.models or []), key]
    return added


# ---- human edits --------------------------------------------------------------

def _valid_box(box: Sequence[float]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise LabelingError("a box needs four numbers: x1, y1, x2, y2")
    x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in box)
    x1, x2, y1, y2 = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
    if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
        raise LabelingError("a box must have a width and a height")
    return x1, y1, x2, y2


def save_annotations(db: Session, project: LabelProject, image: LabelImage, incoming: list[dict[str, Any]],
                     actor: str = "local-user") -> dict[str, int]:
    """Replace the image's annotations with what the editor holds, recording each difference."""
    current = {str(a.id): a for a in image.annotations}
    changes = Counter()
    keep: set[str] = set()
    for item in incoming:
        cls = int(item["class_index"])
        if not 0 <= cls < len(project.classes):
            raise LabelingError(f"class index {cls} does not exist in this project")
        box = _valid_box(item["box"])
        status = item.get("status")
        a = current.get(str(item.get("id") or ""))
        if a is None:
            a = Annotation(project_id=project.id, image_id=image.id, class_index=cls, x1=box[0], y1=box[1], x2=box[2],
                           y2=box[3], source="human", status="HUMAN_REVIEWED", agreed_by=[])
            image.annotations.append(a)
            db.flush()
            audit(db, image, "create", a, None, _snapshot(a), actor)
            changes["created"] += 1
            continue
        keep.add(str(a.id))
        before = _snapshot(a)
        moved = any(abs(u - v) > 1e-5 for u, v in zip(box_of(a), box))
        reclass = a.class_index != cls
        if moved or reclass:
            a.x1, a.y1, a.x2, a.y2, a.class_index = *box, cls
            a.status = "HUMAN_REVIEWED"
            audit(db, image, "reclass" if reclass and not moved else "modify", a, before, _snapshot(a), actor)
            changes["modified"] += 1
        elif status and status != a.status:
            if status not in ("APPROVED", "REJECTED", "HUMAN_REVIEWED"):
                raise LabelingError(f"status cannot be set to {status}")
            a.status = status
            audit(db, image, {"APPROVED": "approve", "REJECTED": "reject"}.get(status, "review"), a, before, _snapshot(a), actor)
            changes[status.lower()] += 1
    for id_, a in current.items():
        if id_ in keep or a.status == "REJECTED":
            continue        # a rejected box is already out of the label set; the editor need not send it back
        if a.source == "model":
            # Deleting a model's box is a decision about that box: keep it as REJECTED so that the next
            # run of a model does not propose the same box again.
            before = _snapshot(a)
            a.status = "REJECTED"
            audit(db, image, "delete", a, before, _snapshot(a), actor)
        else:
            audit(db, image, "delete", a, _snapshot(a), None, actor)
            image.annotations.remove(a)
        changes["deleted"] += 1
    db.flush()
    return dict(changes)


def set_image_status(db: Session, image: LabelImage, status: str, actor: str = "local-user") -> None:
    """approved: the image's remaining boxes are correct and complete. rejected: leave the image out."""
    if status not in ("approved", "rejected", "unreviewed"):
        raise LabelingError(f"unknown image status {status}")
    if status == image.status:
        return
    before = {"status": image.status}
    image.status = status
    image.reviewed_at = utcnow() if status != "unreviewed" else None
    if status == "approved":
        for a in image.annotations:
            if a.status in ("IMPORTED", "AUTO_GENERATED", "HUMAN_REVIEWED"):
                a.status = "APPROVED"
    audit(db, image, f"image_{status}", None, before, {"status": status, "boxes": sum(a.status != "REJECTED" for a in image.annotations)}, actor)


# ---- export -------------------------------------------------------------------

def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_project(db: Session, project: LabelProject, *, train: float, val: float, test: float, seed: int,
                   include_unreviewed: bool, name: Optional[str]) -> LabelExport:
    """Write a YOLO dataset from the reviewed labels into a new numbered directory and register it as a dataset."""
    if abs(train + val + test - 1) > 1e-6:
        raise LabelingError("train + val + test must equal 1")
    statuses = ("approved", "unreviewed") if include_unreviewed else ("approved",)
    images = list(db.scalars(select(LabelImage).where(LabelImage.project_id == project.id,
                                                      LabelImage.status.in_(statuses)).order_by(LabelImage.path)))
    if not images:
        raise LabelingError("no approved images to export yet - approve some on the Annotation QA page"
                            if not include_unreviewed else "the project has no images to export")
    if not project.classes:
        raise LabelingError("the project has no classes")
    number = (db.scalar(select(func.max(LabelExport.number)).where(LabelExport.project_id == project.id)) or 0) + 1
    ds_name = name or f"{project.name}-labels-v{number}"
    if db.scalar(select(Dataset).where(Dataset.name == ds_name)):
        raise LabelingError(f"a dataset named '{ds_name}' already exists")
    out = get_settings().subdir("label_exports", str(project.id)) / f"v{number}"
    if out.exists():
        raise LabelingError(f"export directory already exists: {out}")   # never overwrite
    rng = random.Random(seed)
    order = images[:]
    rng.shuffle(order)
    n = len(order)
    n_val = round(n * val) if n >= 2 else 0
    n_test = round(n * test) if n >= 3 else 0
    if val > 0 and n_val == 0 and n >= 2:
        n_val = 1
    splits = {"train": order[: n - n_val - n_test], "val": order[n - n_val - n_test: n - n_test], "test": order[n - n_test:]}
    root = Path(project.dataset.root_path)
    boxes = 0
    per_class: Counter[int] = Counter()
    for split, items in splits.items():
        if not items:
            continue
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        used: set[str] = set()
        for image in items:
            src = root / image.path
            stem = Path(image.path).stem
            if stem in used:   # two source folders may hold the same file name
                stem = f"{stem}_{image.id.hex[:8]}"
            used.add(stem)
            _link(src, out / "images" / split / (stem + src.suffix.lower()))
            lines = []
            for a in image.annotations:
                ok = a.status in (("APPROVED", "HUMAN_REVIEWED") if image.status == "approved" else ACTIVE)
                if ok:
                    lines.append(f"{a.class_index} {(a.x1 + a.x2) / 2:.6f} {(a.y1 + a.y2) / 2:.6f} {a.x2 - a.x1:.6f} {a.y2 - a.y1:.6f}")
                    per_class[a.class_index] += 1
            boxes += len(lines)
            (out / "labels" / split / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    data = {"path": str(out), "train": "images/train", "names": {i: c for i, c in enumerate(project.classes)}}
    if splits["val"]:
        data["val"] = "images/val"
    if splits["test"]:
        data["test"] = "images/test"
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    counts = {"images": n, "boxes": boxes, "train": len(splits["train"]), "val": len(splits["val"]), "test": len(splits["test"]),
              "per_class": {project.classes[i]: c for i, c in sorted(per_class.items())}}
    ds = Dataset(name=ds_name, description=f"Exported from label project '{project.name}' (export {number})",
                 source_type="local", root_path=str(out))
    db.add(ds)
    db.flush()
    export = LabelExport(project_id=project.id, number=number, path=str(out), dataset_id=ds.id, counts=counts,
                         options={"train": train, "val": val, "test": test, "seed": seed,
                                  "include_unreviewed": include_unreviewed, "dataset_name": ds_name})
    db.add(export)
    db.flush()
    return export


def delete_project_files(project_id: uuid.UUID) -> None:
    """Removes job bookkeeping. Exports stay: datasets registered from them still point there."""
    shutil.rmtree(get_settings().storage_dir / "autolabel" / str(project_id), ignore_errors=True)


def job_dir(job: AutoLabelJob) -> Path:
    return get_settings().subdir("autolabel", str(job.project_id), str(job.id))
