"""Celery application (Redis broker). Start a worker with:

    celery -A workers.celery_app worker --concurrency 1 --loglevel info

Concurrency 1 = one training job at a time per GPU; further jobs wait in the queue.
"""
from celery import Celery

from backend.app.core.config import get_settings

celery_app = Celery("cnn_platform", broker=get_settings().redis_url, include=["workers.training_worker"])
celery_app.conf.update(task_acks_late=True, worker_prefetch_multiplier=1, task_track_started=True,
                       broker_connection_retry_on_startup=True)
