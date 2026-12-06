"""Celery task: the queue-facing side of the worker. The work itself is workers/run_job.py."""
from .celery_app import celery_app
from .supervisor import run_supervised


@celery_app.task(name="workers.run")
def run(kind: str, id_: str) -> int:
    return run_supervised(kind, id_)
