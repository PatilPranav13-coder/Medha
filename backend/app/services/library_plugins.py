"""Built-in, project-scoped generators. Installation never executes remote code."""
import asyncio
import base64
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Protocol
from uuid import UUID
from xml.sax.saxutils import escape

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.core.config import settings
from app.services.ai import AIConfigurationError, AIProviderError, model_catalog, require_model, stream_chat
from app.services.library_files import validate_image

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100, pattern=r"^[^/\\\x00-\x1f]+$")]
Prompt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
Value = Annotated[float, Field(ge=-1e100, le=1e100, allow_inf_nan=False)]


class PluginInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Title
    request_id: UUID


class ChartInput(PluginInput):
    plugin: Literal["chart"]
    points: list[tuple[Value, Value]] = Field(min_length=2, max_length=1000)


class DraftInput(PluginInput):
    plugin: Literal["document"]
    prompt: Prompt


class ImageInput(PluginInput):
    plugin: Literal["image"]
    prompt: Prompt


class SymbolInput(PluginInput):
    plugin: Literal["symbols"]
    shape: Literal["process", "decision", "connector", "terminal", "data", "merge"]
    stroke: int = Field(default=4, strict=True, ge=2, le=6)


class SymbolCrop(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pixels: list[Annotated[int, Field(ge=0, le=255, strict=True)]] = Field(min_length=1024, max_length=1024)


class SymbolModel(Protocol):
    def recognize(self, pixels: bytes) -> str | None: ...
    def png(self, name: str, stroke: int) -> bytes: ...


@lru_cache(maxsize=1)
def _load_symbols(path: str, digest: str) -> SymbolModel:
    # Loading is operator controlled. The default installation needs no torch.
    if not path or len(digest) != 64 or not Path(path).is_file():
        raise ValueError("Missing symbol configuration.")
    from medha_local_llm.symbols import load
    return load(Path(path), digest)


def symbol_model() -> SymbolModel:
    try:
        return _load_symbols(settings.symbol_checkpoint, settings.symbol_sha256)
    except Exception:
        # Do not expose paths or deserialization diagnostics to callers.
        raise HTTPException(503, "The local flowchart model is unavailable.") from None


@dataclass(frozen=True)
class GeneratedFile:
    extension: str
    data: bytes
    text: str = ""


PLUGIN_NAMES = {"chart": "Chart maker", "document": "Document writer", "image": "Image generator",
                "symbols": "Flowchart symbols"}


def availability() -> dict[str, bool]:
    try:
        symbol_model()
        ready = True
    except HTTPException:
        ready = False
    return {"chart": True, "document": bool(model_catalog()["configured"]),
            "image": bool(settings.image_generation_url), "symbols": ready}


def symbol_file(body: SymbolInput) -> GeneratedFile:
    data = symbol_model().png(body.shape, body.stroke)
    validate_image(".png", data)
    return GeneratedFile(".png", data)


def chart_file(body: ChartInput) -> GeneratedFile:
    width, height = 720, 400
    left, right, top, bottom = 90, 670, 65, 345
    xs, ys = zip(*body.points)
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)

    def ratio(value: float, low: float, high: float) -> float:
        return (value - low) / (high - low) if high != low else 0.5

    coords = " ".join(f"{left + (right-left)*ratio(x,xmin,xmax):.2f},{bottom - (bottom-top)*ratio(y,ymin,ymax):.2f}"
                      for x, y in body.points)
    title = escape(body.title)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           f'<title>{title}</title><rect width="100%" height="100%" fill="white"/>',
           f'<text x="{left}" y="35" font-family="sans-serif" font-size="20">{title}</text>']
    for n in range(5):
        fraction = n / 4
        x, y = left + (right-left)*fraction, bottom - (bottom-top)*fraction
        if xmin != xmax or n == 2:
            svg += [f'<path d="M{x} {top}V{bottom}" stroke="#e1e5eb"/>',
                    f'<text x="{x}" y="{bottom+24}" text-anchor="middle" font-size="13">{xmin+(xmax-xmin)*fraction:.4g}</text>']
        if ymin != ymax or n == 2:
            svg += [f'<path d="M{left} {y}H{right}" stroke="#e1e5eb"/>',
                    f'<text x="{left-8}" y="{y+4}" text-anchor="end" font-size="13">{ymin+(ymax-ymin)*fraction:.4g}</text>']
    svg += [f'<polyline points="{coords}" fill="none" stroke="#3066ba" stroke-width="3"/>']
    if all(x == xs[0] and y == ys[0] for x, y in body.points):
        svg.append(f'<circle cx="{(left+right)/2}" cy="{(top+bottom)/2}" r="4" fill="#3066ba"/>')
    return GeneratedFile(".svg", ("".join(svg) + "</svg>").encode())


async def draft_file(body: DraftInput) -> GeneratedFile:
    try:
        model = require_model()
        pieces = []
        length = 0
        messages = [{"role": "system", "content": "Write the requested standalone document in Markdown."},
                    {"role": "user", "content": body.title + "\n\n" + body.prompt}]
        async with asyncio.timeout(180):
            async for piece in stream_chat(messages, model):
                length += len(piece)
                if length > settings.max_response_chars:
                    raise HTTPException(413, "The draft exceeds the document length limit.")
                pieces.append(piece)
    except TimeoutError as exc:
        raise HTTPException(504, "The text model exceeded the document time limit.") from exc
    except AIConfigurationError as exc:
        raise HTTPException(503, "Configure a Medha text model to draft documents.") from exc
    except AIProviderError as exc:
        raise HTTPException(502, "The configured text model could not finish the document.") from exc
    text = "".join(pieces).strip()
    if not text:
        raise HTTPException(502, "The text model returned an empty document.")
    return GeneratedFile(".md", text.encode(), text)


async def generated_image(body: ImageInput) -> GeneratedFile:
    if not settings.image_generation_url:
        raise HTTPException(503, "Configure an image generation service for this deployment.")
    # Only the operator selects the host. The provider receives this prompt alone.
    limit = math.ceil(settings.max_upload_bytes / 3) * 4 + 64_000
    payload = {"prompt": body.prompt, "width": 512, "height": 512, "steps": 20, "batch_size": 1, "n_iter": 1}
    try:
        async with asyncio.timeout(180):
            async with httpx.AsyncClient(timeout=120, follow_redirects=False) as client:
                async with client.stream("POST", settings.image_generation_url + "/sdapi/v1/txt2img", json=payload) as response:
                    response.raise_for_status()
                    data = bytearray()
                    async for part in response.aiter_bytes(chunk_size=65536):
                        if len(data) + len(part) > limit:
                            raise HTTPException(413, "The generated image exceeds the file limit.")
                        data.extend(part)
        encoded = json.loads(data)["images"][0]
        if not isinstance(encoded, str):
            raise ValueError
        raw = base64.b64decode(encoded, validate=True)
        validate_image(".png", raw)
    except HTTPException as exc:
        if exc.status_code == 413:
            raise
        raise HTTPException(502, "The image service returned an invalid PNG.") from exc
    except (httpx.HTTPError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise HTTPException(502, "The image service could not return a PNG.") from exc
    return GeneratedFile(".png", raw)
