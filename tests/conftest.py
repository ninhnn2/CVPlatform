"""Shared fixtures. The platform under test uses a throw-away storage directory, SQLite and the
local job launcher - the same code paths as a deployment, minus PostgreSQL/Redis/Celery."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from tests.synth import make_class_dirs, make_manifest


@pytest.fixture(scope="session")
def workdir(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("platform")


@pytest.fixture(scope="session")
def synth_root(workdir) -> Path:
    return make_class_dirs(workdir / "imports" / "shapes", per_class=40)


@pytest.fixture(scope="session")
def manifest_path(synth_root, workdir) -> Path:
    return make_manifest(synth_root, workdir / "engine" / "manifest.json")


@pytest.fixture(scope="session")
def client(workdir, synth_root):
    os.environ.update(STORAGE_DIR=str(workdir / "storage"), IMPORT_ROOTS=str(workdir / "imports"),
                      JOB_LAUNCHER="local", DATABASE_URL="", MLFLOW_TRACKING_URI="")
    from backend.app.core.config import get_settings
    from backend.app.database.session import reset_engine
    get_settings.cache_clear()
    reset_engine()
    from fastapi.testclient import TestClient
    from backend.app.main import app
    with TestClient(app) as c:
        yield c


def wait_for(fn, timeout: float = 180, interval: float = 0.3):
    """Polls fn() until it returns something truthy."""
    end = time.time() + timeout
    while time.time() < end:
        value = fn()
        if value:
            return value
        time.sleep(interval)
    raise TimeoutError("condition not reached in time")


def train_body(version_id: str, name: str, **overrides) -> dict:
    config = {"experiment_name": name, "model": {"architecture": "simple_cnn"},
              "data": {"image_size": 48, "augment": {"horizontal_flip": True}},
              "epochs": 3, "batch_size": 16, "num_workers": 0, "device": "cpu",
              "optimizer": {"name": "adamw", "lr": 0.003}, "scheduler": {"name": "cosine"}}
    config.update(overrides)
    return {"dataset_version_id": version_id, "config": config}
