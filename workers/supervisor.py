"""Runs one job in its own process and makes sure a crash is recorded.

A separate process per job means a CUDA out-of-memory or a segfault cannot take the
worker down, GPU memory is always returned, and a job that dies without reporting is
still marked failed - never left "running" forever.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path

from backend.app.core.config import ROOT, get_settings
from backend.app.database.session import session_scope
from backend.app.models import AutoLabelJob, EvaluationResult, ModelArtifact, TrainingJob, utcnow

_MODELS = {"train": TrainingJob, "evaluate": EvaluationResult, "export": ModelArtifact, "autolabel": AutoLabelJob}
_FINAL = {"completed", "failed", "stopped"}
_children: set[subprocess.Popen] = set()
_lock = threading.Lock()


def log_path(kind: str, id_: str) -> Path:
    return get_settings().subdir("logs") / f"{kind}-{id_}.log"


def mark_failed(kind: str, id_: str, message: str) -> None:
    with session_scope() as db:
        row = db.get(_MODELS[kind], uuid.UUID(id_))
        if row is not None and row.status not in _FINAL:
            row.status, row.error = "failed", message
            if kind in ("train", "autolabel"):
                row.finished_at = utcnow()


def run_supervised(kind: str, id_: str) -> int:
    env = {**os.environ, "PYTHONPATH": f"{ROOT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
           "PYTHONUNBUFFERED": "1"}
    path = log_path(kind, id_)
    with path.open("ab") as out:
        proc = subprocess.Popen([sys.executable, "-m", "workers.run_job", kind, id_], cwd=ROOT, env=env,
                                stdout=out, stderr=subprocess.STDOUT)
        with _lock:
            _children.add(proc)
        try:
            code = proc.wait()
        finally:
            with _lock:
                _children.discard(proc)
    if code != 0:
        tail = "\n".join(path.read_text(errors="replace").splitlines()[-15:])
        mark_failed(kind, id_, f"worker process exited with code {code}\n{tail}")
    return code


def terminate_children() -> None:
    with _lock:
        for proc in list(_children):
            proc.terminate()
