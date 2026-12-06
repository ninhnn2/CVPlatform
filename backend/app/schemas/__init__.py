"""Request bodies (validated by Pydantic) and response serialisers."""
from __future__ import annotations

import uuid
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from training_engine.config import TrainConfig

from ..models import (Dataset, DatasetVersion, EvaluationResult, Experiment, ModelArchitecture, ModelArtifact,
                      RegisteredModel, TrainingJob)

NAME = r"^[\w][\w .\-]{0,119}$"


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImportLocalIn(_In):
    name: str = Field(pattern=NAME)
    path: str = Field(min_length=1, max_length=4096)
    description: str = Field("", max_length=2000)


class VersionIn(_In):
    train: float = Field(0.7, ge=0.05, le=1)
    val: float = Field(0.2, ge=0, le=0.9)
    test: float = Field(0.1, ge=0, le=0.9)
    seed: int = 42
    use_predefined: bool = False
    drop_duplicates: bool = True
    notes: str = Field("", max_length=2000)

    @model_validator(mode="after")
    def _sum(self):
        if not self.use_predefined and abs(self.train + self.val + self.test - 1) > 1e-6:
            raise ValueError("train + val + test must equal 1")
        return self


class TrainingStartIn(_In):
    dataset_version_id: uuid.UUID
    description: str = Field("", max_length=2000)
    config: TrainConfig


class EvaluationRunIn(_In):
    job_id: uuid.UUID
    split: Literal["train", "val", "test"] = "test"
    checkpoint: Literal["best", "last"] = "best"


class RegisterIn(_In):
    job_id: uuid.UUID
    name: str = Field(pattern=NAME)
    description: str = Field("", max_length=2000)
    checkpoint: Literal["best", "last"] = "best"


class StageIn(_In):
    stage: Literal["none", "staging", "production", "archived"]


def _iso(dt) -> Optional[str]:
    return dt.isoformat() if dt else None


def version_out(v: DatasetVersion) -> dict[str, Any]:
    return {"id": str(v.id), "dataset_id": str(v.dataset_id), "version": v.version, "notes": v.notes,
            "split_config": v.split_config, "counts": v.counts, "created_at": _iso(v.created_at)}


def dataset_out(d: Dataset, detail: bool = False) -> dict[str, Any]:
    out = {"id": str(d.id), "name": d.name, "description": d.description, "source_type": d.source_type,
           "format": d.format, "task": d.task, "status": d.status, "error": d.error, "num_images": d.num_images,
           "num_classes": len(d.classes or []), "num_versions": len(d.versions), "created_at": _iso(d.created_at),
           "total_bytes": (d.stats or {}).get("total_bytes"),
           "num_corrupt": (d.validation or {}).get("num_corrupt"), "num_duplicates": (d.validation or {}).get("num_duplicates")}
    if detail:
        out |= {"root_path": d.root_path, "classes": d.classes, "stats": d.stats, "validation": d.validation,
                "versions": [version_out(v) for v in d.versions]}
    return out


def architecture_out(a: ModelArchitecture) -> dict[str, Any]:
    return {"id": str(a.id), "name": a.name, "display_name": a.display_name, "task": a.task, "family": a.family,
            "description": a.description, "pretrained_available": a.pretrained_available,
            "pretrained_source": a.pretrained_source, "default_image_size": a.default_image_size,
            "min_image_size": a.min_image_size, "source": a.source, "available": a.available}


def job_out(j: TrainingJob, detail: bool = False) -> dict[str, Any]:
    e: Experiment = j.experiment
    dv = e.dataset_version
    out = {"id": str(j.id), "experiment_id": str(e.id), "name": e.name, "description": e.description,
           "status": j.status, "current_epoch": j.current_epoch, "total_epochs": j.total_epochs,
           "progress": round(j.current_epoch / j.total_epochs, 4) if j.total_epochs else 0, "error": j.error,
           "architecture": e.architecture.name, "architecture_display": e.architecture.display_name,
           "dataset_id": str(dv.dataset_id), "dataset_version_id": str(dv.id),
           "dataset": f"{dv.dataset.name} v{dv.version}", "best_metrics": e.best_metrics,
           "duration_s": j.duration_s, "resume_count": j.resume_count, "created_at": _iso(j.created_at),
           "started_at": _iso(j.started_at), "finished_at": _iso(j.finished_at)}
    if detail:
        out |= {"history": j.history, "config": e.configuration.config, "environment": e.environment,
                "mlflow_run_id": e.mlflow_run_id, "output_dir": j.output_dir,
                "classes": dv.dataset.classes, "split_counts": dv.counts}
    return out


def evaluation_out(ev: EvaluationResult, detail: bool = True) -> dict[str, Any]:
    m = ev.metrics or {}
    out = {"id": str(ev.id), "job_id": str(ev.job_id), "experiment_name": ev.job.experiment.name,
           "checkpoint": ev.checkpoint, "split": ev.split, "status": ev.status, "error": ev.error,
           "created_at": _iso(ev.created_at),
           "task": m.get("task", "classification"),
           "summary": {k: m.get(k) for k in ("accuracy", "precision", "recall", "f1", "macro_auc", "macro_ap", "num_samples",
                                              "map50", "map50_95")}}
    if detail:
        out["metrics"] = m
    return out


def artifact_out(a: ModelArtifact) -> dict[str, Any]:
    return {"id": str(a.id), "model_id": str(a.model_id), "format": a.format, "status": a.status, "options": a.options,
            "filename": a.path.rsplit("/", 1)[-1] if a.path else None, "size_bytes": a.size_bytes,
            "metadata": a.artifact_metadata, "validation": a.validation, "error": a.error, "created_at": _iso(a.created_at)}


def registered_out(m: RegisteredModel, detail: bool = False) -> dict[str, Any]:
    out = {"id": str(m.id), "name": m.name, "version": m.version, "description": m.description, "stage": m.stage,
           "job_id": str(m.job_id), "experiment_name": m.job.experiment.name,
           "architecture": m.model_metadata.get("architecture"), "metrics": m.metrics,
           "num_artifacts": len(m.artifacts), "created_at": _iso(m.created_at)}
    if detail:
        out |= {"metadata": m.model_metadata, "artifacts": [artifact_out(a) for a in m.artifacts]}
    return out
