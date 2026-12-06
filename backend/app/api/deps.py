from __future__ import annotations

import uuid
from typing import Type, TypeVar

from fastapi import HTTPException
from sqlalchemy.orm import Session

T = TypeVar("T")


def get_or_404(db: Session, model: Type[T], id_: uuid.UUID, what: str) -> T:
    row = db.get(model, id_)
    if row is None:
        raise HTTPException(404, f"{what} not found")
    return row
