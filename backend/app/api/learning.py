"""CNN Learning Lab: experiments that need real training, and progress tracking.

The convolution, activation, optimizer and quantization playgrounds run in the browser;
this module holds the ones that train a network.
"""
from __future__ import annotations

import threading
import time
from functools import lru_cache
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database.session import get_db
from ..models import LearningProgress

router = APIRouter(prefix="/api/learn", tags=["learning"])
_train_lock = threading.Lock()   # one playground run at a time: they are CPU-bound


class OverfitIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    train_size: int = Field(200, ge=20, le=1200)
    width: int = Field(16, ge=2, le=64, description="channels of the first convolution")
    depth: int = Field(2, ge=1, le=3, description="number of convolution blocks")
    epochs: int = Field(40, ge=1, le=150)
    lr: float = Field(0.01, gt=0, le=1)
    weight_decay: float = Field(0.0, ge=0, le=0.1)
    dropout: float = Field(0.0, ge=0, le=0.9)
    augment: bool = False
    label_noise: float = Field(0.0, ge=0, le=0.8, description="fraction of training labels replaced by random ones")
    optimizer: Literal["sgd", "adam"] = "adam"
    seed: int = 0


@lru_cache(maxsize=1)
def _digits():
    from sklearn.datasets import load_digits
    d = load_digits()
    return (d.images / 16.0).astype("float32"), d.target.astype("int64")


@router.post("/overfit")
def overfit(body: OverfitIn) -> dict[str, Any]:
    """Train a small CNN on the 8x8 handwritten-digits set (1797 images, bundled with scikit-learn) with the
    chosen data size, capacity and regularisation, and return the real training and validation curves."""
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if not _train_lock.acquire(timeout=60):
        raise HTTPException(503, "another playground run is in progress; try again in a moment")
    try:
        t0 = time.time()
        torch.set_num_threads(2)
        images, labels = _digits()
        rng = np.random.default_rng(body.seed)
        order = rng.permutation(len(images))
        val_idx, train_idx = order[:500], order[500:500 + body.train_size]   # fixed 500-image validation set
        xt, yt = torch.from_numpy(images[train_idx]).unsqueeze(1), torch.from_numpy(labels[train_idx]).clone()
        xv, yv = torch.from_numpy(images[val_idx]).unsqueeze(1), torch.from_numpy(labels[val_idx])
        clean = yt.clone()
        if body.label_noise > 0:
            flip = torch.from_numpy(rng.random(len(yt)) < body.label_noise)
            yt[flip] = torch.from_numpy(rng.integers(0, 10, int(flip.sum())))
        torch.manual_seed(body.seed)
        layers: list[nn.Module] = []
        c_in, size = 1, 8
        for i in range(body.depth):
            c_out = body.width * 2 ** i
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU()]
            if size > 2:
                layers.append(nn.MaxPool2d(2))
                size //= 2
            c_in = c_out
        model = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(body.dropout), nn.Linear(c_in * size * size, 10))
        params = sum(p.numel() for p in model.parameters())
        opt = (torch.optim.Adam if body.optimizer == "adam" else torch.optim.SGD)(model.parameters(), lr=body.lr,
                                                                                weight_decay=body.weight_decay)
        history = []
        for epoch in range(body.epochs):
            model.train()
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), 32):
                idx = perm[i:i + 32]
                x = xt[idx]
                if body.augment:   # shift by up to one pixel and add a little noise
                    dx, dy = np.random.randint(-1, 2), np.random.randint(-1, 2)
                    x = torch.roll(x, (dy, dx), (2, 3)) + 0.05 * torch.randn_like(x)
                loss = F.cross_entropy(model(x), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                lt, lv = model(xt), model(xv)
                history.append({"epoch": epoch + 1,
                                "train_loss": float(F.cross_entropy(lt, yt)), "val_loss": float(F.cross_entropy(lv, yv)),
                                "train_accuracy": float((lt.argmax(1) == yt).float().mean()),
                                "train_accuracy_clean": float((lt.argmax(1) == clean).float().mean()),
                                "val_accuracy": float((lv.argmax(1) == yv).float().mean())})
            if not all(map(lambda v: v == v, (history[-1]["train_loss"], history[-1]["val_loss"]))):
                break
        best = min(history, key=lambda r: r["val_loss"])
        return {"history": history, "parameters": params, "train_size": int(len(xt)), "val_size": 500,
                "best_epoch": best["epoch"], "seconds": round(time.time() - t0, 2),
                "final": history[-1], "gap": history[-1]["train_accuracy"] - history[-1]["val_accuracy"]}
    finally:
        _train_lock.release()


class ProgressIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    read: bool | None = None
    quiz_score: int | None = Field(None, ge=0, le=100)
    quiz_total: int | None = Field(None, ge=1, le=100)
    experiment: str | None = Field(None, max_length=400, description="a short note of an experiment that was run")


def _out(rows) -> dict[str, Any]:
    return {r.topic: {**r.state, "updated_at": r.updated_at.isoformat() if r.updated_at else None} for r in rows}


@router.get("/progress")
def progress(db: Session = Depends(get_db)):
    return _out(db.scalars(select(LearningProgress)))


@router.put("/progress/{topic}")
def save_progress(topic: str, body: ProgressIn, db: Session = Depends(get_db)):
    if not topic.replace("-", "").replace("_", "").isalnum() or len(topic) > 64:
        raise HTTPException(422, "bad topic id")
    row = db.scalar(select(LearningProgress).where(LearningProgress.topic == topic)) or LearningProgress(topic=topic, state={})
    state = dict(row.state or {})
    if body.read is not None:
        state["read"] = body.read
    if body.quiz_score is not None and body.quiz_total:
        state["quiz"] = {"score": body.quiz_score, "total": body.quiz_total,
                         "best": max(body.quiz_score, (state.get("quiz") or {}).get("best", 0))}
    if body.experiment:
        state["experiments"] = [*(state.get("experiments") or []), {"at": time.strftime("%Y-%m-%d %H:%M"), "note": body.experiment}][-50:]
    row.state = state
    db.add(row)
    db.commit()
    return _out([row])


@router.delete("/progress", status_code=204)
def reset_progress(db: Session = Depends(get_db)):
    db.query(LearningProgress).delete()
    db.commit()
