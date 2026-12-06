"""ORM tables. Large files live in the storage directory; rows only hold their paths."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..database.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class _Row:
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Dataset(_Row, Base):
    __tablename__ = "datasets"
    name: Mapped[str] = mapped_column(String(120), unique=True)
    description: Mapped[str] = mapped_column(Text, default="")
    source_type: Mapped[str] = mapped_column(String(16))          # upload | local
    root_path: Mapped[str] = mapped_column(Text)                   # where the original images are (read-only)
    format: Mapped[Optional[str]] = mapped_column(String(32))      # imagefolder | class_dirs | coco | yolo
    task: Mapped[Optional[str]] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="processing")  # processing | ready | invalid
    error: Mapped[Optional[str]] = mapped_column(Text)
    num_images: Mapped[int] = mapped_column(Integer, default=0)
    classes: Mapped[list[str]] = mapped_column(JSON, default=list)
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    validation: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    versions: Mapped[list["DatasetVersion"]] = relationship(back_populates="dataset", cascade="all, delete-orphan",
                                                            order_by="DatasetVersion.version")


class DatasetVersion(_Row, Base):
    __tablename__ = "dataset_versions"
    __table_args__ = (UniqueConstraint("dataset_id", "version"),)
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    notes: Mapped[str] = mapped_column(Text, default="")
    split_config: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    counts: Mapped[dict[str, int]] = mapped_column(JSON, default=dict)
    manifest_path: Mapped[str] = mapped_column(Text)
    dataset: Mapped[Dataset] = relationship(back_populates="versions")


class ModelArchitecture(_Row, Base):
    """Catalogue row for an architecture in the engine's registry (synced at start-up)."""
    __tablename__ = "model_architectures"
    name: Mapped[str] = mapped_column(String(64), unique=True)
    display_name: Mapped[str] = mapped_column(String(120))
    task: Mapped[str] = mapped_column(String(32))
    family: Mapped[str] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text, default="")
    pretrained_available: Mapped[bool] = mapped_column(default=False)
    pretrained_source: Mapped[Optional[str]] = mapped_column(String(120))
    default_image_size: Mapped[int] = mapped_column(Integer, default=224)
    min_image_size: Mapped[int] = mapped_column(Integer, default=32)
    source: Mapped[str] = mapped_column(String(120), default="builtin")
    available: Mapped[bool] = mapped_column(default=True)


class TrainingConfiguration(_Row, Base):
    __tablename__ = "training_configurations"
    config: Mapped[dict[str, Any]] = mapped_column(JSON)


class Experiment(_Row, Base):
    __tablename__ = "experiments"
    name: Mapped[str] = mapped_column(String(120))
    description: Mapped[str] = mapped_column(Text, default="")
    architecture_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("model_architectures.id"))
    dataset_version_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("dataset_versions.id"))
    configuration_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("training_configurations.id"))
    mlflow_run_id: Mapped[Optional[str]] = mapped_column(String(64))
    environment: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    best_metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    architecture: Mapped[ModelArchitecture] = relationship()
    dataset_version: Mapped[DatasetVersion] = relationship()
    configuration: Mapped[TrainingConfiguration] = relationship()
    job: Mapped["TrainingJob"] = relationship(back_populates="experiment", uselist=False, cascade="all, delete-orphan")


class TrainingJob(_Row, Base):
    __tablename__ = "training_jobs"
    experiment_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), unique=True)
    status: Mapped[str] = mapped_column(String(16), default="queued")
    # queued | running | stopping | stopped | completed | failed
    current_epoch: Mapped[int] = mapped_column(Integer, default=0)
    total_epochs: Mapped[int] = mapped_column(Integer)
    history: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    error: Mapped[Optional[str]] = mapped_column(Text)
    output_dir: Mapped[str] = mapped_column(Text)
    resume_count: Mapped[int] = mapped_column(Integer, default=0)
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    experiment: Mapped[Experiment] = relationship(back_populates="job")


class EvaluationResult(_Row, Base):
    __tablename__ = "evaluation_results"
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("training_jobs.id", ondelete="CASCADE"))
    checkpoint: Mapped[str] = mapped_column(String(16), default="best")
    split: Mapped[str] = mapped_column(String(16), default="test")
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued | running | completed | failed
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[Optional[str]] = mapped_column(Text)
    job: Mapped[TrainingJob] = relationship()


class RegisteredModel(_Row, Base):
    """Model registry entry: a named, versioned trained model promoted from a training job."""
    __tablename__ = "model_registry"
    __table_args__ = (UniqueConstraint("name", "version"),)
    name: Mapped[str] = mapped_column(String(120))
    version: Mapped[int] = mapped_column(Integer)
    description: Mapped[str] = mapped_column(Text, default="")
    stage: Mapped[str] = mapped_column(String(16), default="none")  # none | staging | production | archived
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("training_jobs.id"))
    checkpoint_path: Mapped[str] = mapped_column(Text)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    model_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    job: Mapped[TrainingJob] = relationship()
    artifacts: Mapped[list["ModelArtifact"]] = relationship(back_populates="model", cascade="all, delete-orphan")


class ModelArtifact(_Row, Base):
    __tablename__ = "model_artifacts"
    model_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("model_registry.id", ondelete="CASCADE"))
    format: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued | running | completed | failed
    options: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    path: Mapped[Optional[str]] = mapped_column(Text)
    size_bytes: Mapped[Optional[int]] = mapped_column(Integer)
    artifact_metadata: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    validation: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error: Mapped[Optional[str]] = mapped_column(Text)
    model: Mapped[RegisteredModel] = relationship(back_populates="artifacts")


# ---- labelling ---------------------------------------------------------------

ANNOTATION_STATUSES = ("IMPORTED", "AUTO_GENERATED", "HUMAN_REVIEWED", "APPROVED", "REJECTED")


class LabelProject(_Row, Base):
    """Annotations being produced or checked for the images of one dataset."""
    __tablename__ = "label_projects"
    name: Mapped[str] = mapped_column(String(120), unique=True)
    description: Mapped[str] = mapped_column(Text, default="")
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id"))
    classes: Mapped[list[str]] = mapped_column(JSON, default=list)       # append-only: an index never changes meaning
    settings: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)  # low_confidence threshold, ...
    dataset: Mapped[Dataset] = relationship()


class LabelImage(_Row, Base):
    __tablename__ = "label_images"
    __table_args__ = (UniqueConstraint("project_id", "path"), Index("ix_label_images_queue", "project_id", "status", "priority"))
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("label_projects.id", ondelete="CASCADE"))
    path: Mapped[str] = mapped_column(Text)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), default="unreviewed")  # unreviewed | approved | rejected
    flags: Mapped[list[str]] = mapped_column(JSON, default=list)           # review suggestions, not verdicts
    priority: Mapped[float] = mapped_column(Float, default=0.0)            # active-learning score, 0..1
    num_boxes: Mapped[int] = mapped_column(Integer, default=0)
    models: Mapped[list[str]] = mapped_column(JSON, default=list)          # models that have processed this image
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    annotations: Mapped[list["Annotation"]] = relationship(back_populates="image", cascade="all, delete-orphan")


class Annotation(_Row, Base):
    __tablename__ = "annotations"
    __table_args__ = (Index("ix_annotations_project", "project_id", "status"),)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("label_projects.id", ondelete="CASCADE"))
    image_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("label_images.id", ondelete="CASCADE"), index=True)
    class_index: Mapped[int] = mapped_column(Integer)
    x1: Mapped[float] = mapped_column(Float)   # box corners, normalised to the image (0..1)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    confidence: Mapped[Optional[float]] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16))                 # imported | model | human
    model_name: Mapped[Optional[str]] = mapped_column(String(160))  # e.g. "yolo11"
    model_version: Mapped[Optional[str]] = mapped_column(String(200))  # checkpoint
    job_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid)
    status: Mapped[str] = mapped_column(String(16), default="AUTO_GENERATED")
    agreed_by: Mapped[list[str]] = mapped_column(JSON, default=list)   # other models that predicted the same box
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    image: Mapped[LabelImage] = relationship(back_populates="annotations")


class AnnotationAudit(_Row, Base):
    """Append-only record of every human change. Rows are never updated or deleted with their annotation."""
    __tablename__ = "annotation_audit"
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("label_projects.id", ondelete="CASCADE"), index=True)
    image_id: Mapped[uuid.UUID] = mapped_column(Uuid, index=True)
    annotation_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid)
    action: Mapped[str] = mapped_column(String(32))   # create | modify | reclass | delete | approve | reject | reset | image_approve | ...
    actor: Mapped[str] = mapped_column(String(64), default="local-user")
    before: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON)
    after: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON)


class AutoLabelJob(_Row, Base):
    __tablename__ = "autolabel_jobs"
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("label_projects.id", ondelete="CASCADE"))
    provider: Mapped[str] = mapped_column(String(64))
    checkpoint: Mapped[str] = mapped_column(Text)
    model_key: Mapped[str] = mapped_column(String(200))
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued | running | stopping | stopped | completed | failed
    total: Mapped[int] = mapped_column(Integer, default=0)
    processed: Mapped[int] = mapped_column(Integer, default=0)
    num_boxes: Mapped[int] = mapped_column(Integer, default=0)
    failed: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)   # [{"path", "error"}]
    info: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)           # model + runtime info, speed
    error: Mapped[Optional[str]] = mapped_column(Text)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    project: Mapped[LabelProject] = relationship()


class LabelExport(_Row, Base):
    """One immutable export of a project's approved labels; also registered as a dataset."""
    __tablename__ = "label_exports"
    __table_args__ = (UniqueConstraint("project_id", "number"),)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("label_projects.id", ondelete="CASCADE"))
    number: Mapped[int] = mapped_column(Integer)
    path: Mapped[str] = mapped_column(Text)
    dataset_id: Mapped[Optional[uuid.UUID]] = mapped_column(Uuid)
    options: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    counts: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class LearningProgress(_Row, Base):
    __tablename__ = "learning_progress"
    topic: Mapped[str] = mapped_column(String(64), unique=True)
    state: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)   # {"read": bool, "quiz": {...}, "experiments": n}
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


TERMINAL_JOB_STATES = {"stopped", "completed", "failed"}
