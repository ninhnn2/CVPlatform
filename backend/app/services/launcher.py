"""Training Job Manager: hands work to a background worker. Never runs it in the API process.

Two interchangeable back ends:
  local  - a single worker thread in the API server starts one subprocess per job (jobs queue up)
  celery - a Celery worker (Redis broker) starts the same subprocess
Either way the job itself is ``python -m workers.run_job <kind> <id>``.
"""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor

from ..core.config import get_settings

_pool: ThreadPoolExecutor | None = None


def submit(kind: str, id_: uuid.UUID) -> None:
    """kind: train | evaluate | export | autolabel. One job runs at a time, so jobs never compete for GPU memory."""
    if get_settings().job_launcher == "celery":
        from workers.celery_app import celery_app
        celery_app.send_task("workers.run", args=[kind, str(id_)])
        return
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")
    from workers.supervisor import run_supervised
    _pool.submit(run_supervised, kind, str(id_))


def shutdown() -> None:
    global _pool
    if _pool is not None:
        _pool.shutdown(wait=False, cancel_futures=True)
        _pool = None
