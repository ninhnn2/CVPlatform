"""Settings, read from the environment (see .env.example)."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore")

    storage_dir: Path = ROOT / "storage"
    database_url: str = ""            # default: SQLite file inside storage_dir
    redis_url: str = "redis://localhost:6379/0"
    job_launcher: Literal["local", "celery"] = "local"
    mlflow_tracking_uri: str = ""     # default: SQLite file inside storage_dir; "disabled" turns tracking off
    mlflow_experiment: str = "cnn-training-platform"
    mlflow_ui_url: str = ""
    cnn_platform_rknn_python: str = ""   # Python that has rknn-toolkit2; empty = look in the conda environments
    import_roots: str = ""            # comma-separated directories datasets may be imported from
    max_upload_mb: int = Field(2048, ge=1)
    max_extracted_mb: int = Field(20480, ge=1)
    max_dataset_files: int = Field(500_000, ge=1)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    frontend_dist: Path = ROOT / "frontend" / "dist"

    @property
    def db_url(self) -> str:
        return self.database_url or f"sqlite:///{self.storage_dir / 'platform.db'}"

    @property
    def mlflow_uri(self) -> str | None:
        if self.mlflow_tracking_uri.lower() == "disabled":
            return None
        return self.mlflow_tracking_uri or f"sqlite:///{self.storage_dir / 'mlflow.db'}"

    @property
    def import_root_paths(self) -> list[Path]:
        roots = [Path(p.strip()).expanduser().resolve() for p in self.import_roots.split(",") if p.strip()]
        return roots or [(self.storage_dir / "imports").resolve()]

    def subdir(self, *parts: str) -> Path:
        p = self.storage_dir.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.storage_dir = s.storage_dir.expanduser().resolve()
    s.storage_dir.mkdir(parents=True, exist_ok=True)
    if s.cnn_platform_rknn_python:   # the training engine and the workers read the environment, not .env
        os.environ.setdefault("CNN_PLATFORM_RKNN_PYTHON", s.cnn_platform_rknn_python)
    return s
