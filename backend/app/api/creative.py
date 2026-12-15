"""Account-only, stateless creative tools. Never fetch a user-supplied URL."""
from __future__ import annotations

import asyncio
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.api.dependencies import get_current_user
from app.core.config import settings
from app.services.creative_files import TYPES, render

router = APIRouter(prefix="/api/creative", tags=["creative"], dependencies=[Depends(get_current_user)])
_capacity = BoundedSemaphore(2)


class DocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    title: str = Field(min_length=1, max_length=90)
    text: str = Field(min_length=1, max_length=20000)

    @field_validator("title", "text")
    @classmethod
    def valid_text(cls, value: str) -> str:
        if any((ord(ch) < 32 and ch not in "\t\n\r") or ch in "\ufffe\uffff" for ch in value):
            raise ValueError("Use plain text without control characters.")
        return value


@router.post("/export/{kind}")
def export_document(kind: Literal["pdf", "docx", "pptx"], body: DocumentRequest) -> Response:
    if not _capacity.acquire(blocking=False):
        raise HTTPException(429, "The export workers are busy. Try again shortly.")
    try:
        data = render(kind, " ".join(body.title.split()), body.text)
        return Response(data, media_type=TYPES[kind],
                        headers={"Content-Disposition": f'attachment; filename="medha.{kind}"'})
    finally:
        _capacity.release()


_vision = BoundedSemaphore(1)


@lru_cache(maxsize=1)
def classifier(directory: str):
    from medha_local_llm.vision import Classifier
    return Classifier(Path(directory))


@router.post("/vision", openapi_extra={"requestBody": {
    "required": True, "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}}
}})
async def recognize(request: Request) -> dict:
    # Authenticate and validate raw bytes without passing media through the JSON parser.
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Send binary RGB data.")
    frame = await request.body()
    if len(frame) != 224*224*3:
        raise HTTPException(422, "Expected one 224 × 224 RGB frame.")
    if not settings.vision_dir:
        raise HTTPException(503, "The local image classifier is not configured.")
    return await asyncio.to_thread(_classify, frame)


def _classify(frame: bytes) -> dict:
    # Keep the slot until the worker itself finishes, even after a client disconnect.
    if not _vision.acquire(blocking=False):
        raise HTTPException(429, "The classifier is in use. Try again shortly.")
    try:
        labels = classifier(settings.vision_dir).classify(frame)
        return {"model": "resnet18-imagenet1k-v1", "predictions": labels}
    except Exception:
        raise HTTPException(503, "The local image classifier is unavailable.") from None
    finally:
        _vision.release()
