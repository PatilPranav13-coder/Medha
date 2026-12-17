from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import AsyncIterator
from threading import Event
from typing import Any, Protocol

import httpx
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.services.model_context import PromptBudget


class AIConfigurationError(RuntimeError):
    pass


class AIProviderError(RuntimeError):
    pass


class UsageCallback(Protocol):
    def __call__(self, input_tokens: int | None, output_tokens: int | None,
                 model_version: str | None = None) -> None: ...


def model_catalog() -> dict[str, Any]:
    if settings.ai_provider == "native":
        from app.services.native_model import native_status
        status = native_status()
        return {
            "provider": "native", "configured": status["configured"],
            "models": [{"id": model, "name": model} for model in settings.configured_models or ("medha-native",)],
            "native": status,
            "embeddings": {"configured": False, "model": ""},
        }
    return {
        "provider": settings.ai_provider,
        "configured": bool(settings.ai_base_url and settings.configured_models and
                           settings.ai_provider in {"ollama", "openai-compatible"}),
        "models": [{"id": model, "name": model} for model in settings.configured_models],
        "embeddings": {"configured": bool(settings.embedding_model and settings.ai_base_url), "model": settings.embedding_model},
    }


def require_model(model_name: str | None = None) -> str:
    if settings.ai_provider == "native":
        from app.services.native_model import native_status
        status = native_status()
        if not status["configured"]:
            raise AIConfigurationError("Native inference is unavailable: " + status["status"] + ". Configure your checkpoint and optional PyTorch runtime.")
        catalog = settings.configured_models or ("medha-native",)
        selected = model_name or catalog[0]
        if selected not in catalog:
            raise AIConfigurationError("Select a model in the configured registry.")
        return selected
    catalog = settings.configured_models
    if not settings.ai_base_url or not catalog:
        raise AIConfigurationError("Configure MEDHA_AI_BASE_URL and MEDHA_MODEL_NAME in the environment to enable AI responses.")
    if settings.ai_provider not in {"ollama", "openai-compatible"}:
        raise AIConfigurationError("MEDHA_AI_PROVIDER must be native, ollama or openai-compatible.")
    selected = model_name or catalog[0]
    if selected not in catalog:
        raise AIConfigurationError("Select a model listed by Medha's configured model registry.")
    return selected


def _endpoint(suffix: str) -> str:
    base = settings.ai_base_url.rstrip("/")
    if base.endswith(suffix):
        return base
    if settings.ai_provider == "ollama":
        return base.removesuffix("/api/chat") + suffix
    base = base.removesuffix("/v1/chat/completions")
    if base.endswith("/v1"):
        return f"{base}{suffix.replace('/v1', '', 1)}"
    return f"{base}/v1{suffix.replace('/v1', '', 1)}"


def _headers() -> dict[str, str]:
    headers = {"Accept": "application/json"}
    if settings.ai_provider == "openai-compatible" and settings.ai_api_key:
        headers["Authorization"] = f"Bearer {settings.ai_api_key}"
    return headers


def _ollama_tag(name: str) -> str:
    # A registry port may contain a colon before the final model path component.
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


_REGISTRY_TIMEOUT = 3.0


async def _registered_model() -> str:
    """Probe the gateway's default model without sending a prompt or loading weights."""
    if settings.ai_provider == "native":
        from app.services.native_model import native_status
        return native_status()["status"]
    try:
        model = require_model()
    except AIConfigurationError:
        return "unconfigured"
    ollama = settings.ai_provider == "ollama"
    url = _endpoint("/api/tags" if ollama else "/v1/models")
    try:
        # Bound total wall time as well as bytes. Never follow a redirect with operator credentials.
        async with asyncio.timeout(_REGISTRY_TIMEOUT), httpx.AsyncClient(timeout=_REGISTRY_TIMEOUT, follow_redirects=False) as client:
            async with client.stream("GET", url, headers={**_headers(), "Accept-Encoding": "identity"}) as response:
                if response.status_code != 200 or response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    return "provider_unavailable"
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=16384):
                    if len(body) + len(chunk) > 256 * 1024:
                        return "provider_unavailable"
                    body.extend(chunk)
        payload = json.loads(body)
        rows = payload.get("models" if ollama else "data") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            return "provider_unavailable"
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = (row.get("name") or row.get("model")) if ollama else row.get("id")
            if not isinstance(name, str):
                continue
            if name == model or (ollama and _ollama_tag(name) == _ollama_tag(model)):
                if settings.foundation and row.get("digest") != settings.foundation.digest:
                    return "model_mismatch"
                return "registered"
        return "model_missing"
    except (TimeoutError, httpx.HTTPError, httpx.InvalidURL, ValueError, RecursionError):
        return "provider_unavailable"


class ChatReadiness:
    """Concurrent health checks share a single bounded registry request per process."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._expires = 0.0
        self._status = "unconfigured"

    async def check(self) -> str:
        async with self._lock:
            if time.monotonic() >= self._expires:
                self._status = await _registered_model()
                self._expires = time.monotonic() + 5
            return self._status


async def stream_chat(
    messages: list[dict[str, str]],
    model_name: str,
    on_usage: UsageCallback | None = None,
    *,
    max_tokens: int | None = None,
) -> AsyncIterator[str]:
    model = require_model(model_name)
    if max_tokens is not None and max_tokens < 1:
        raise AIProviderError("The requested output limit must be positive.")
    if settings.ai_provider == "native":
        from app.services.native_model import generate_native
        stop = Event()
        try:
            answer, input_tokens, output_tokens, version = await asyncio.to_thread(generate_native, messages, stop, max_tokens=max_tokens)
        except ValueError as exc:
            raise AIProviderError(str(exc)) from exc
        finally:
            # Cancelling the await alone cannot interrupt work on the inference thread.
            stop.set()
        if on_usage:
            on_usage(input_tokens, output_tokens, version)
        # Native generation currently returns one completed chunk, not token streaming.
        yield answer
        return
    output_limit = min(max_tokens if max_tokens is not None else settings.max_output_tokens, settings.max_output_tokens)
    budget = PromptBudget(settings.chat_window, output_limit)
    if budget.template + sum(budget.cost(m["content"]) for m in messages) + output_limit > budget.window:
        raise AIProviderError("This request exceeds the configured model context or output budget.")
    profile = settings.foundation
    if profile and await _registered_model() != "registered":
        # A cached readiness response must never authorize sending a conversation
        # after an operator replaces the pinned Ollama tag.
        raise AIProviderError("The configured foundation model is unavailable or its digest changed.")
    if settings.ai_provider == "ollama":
        url = _endpoint("/api/chat")
        body = {"model": model, "messages": messages, "stream": True, "options": {
            "temperature": 0.25, "num_ctx": settings.chat_window,
            "num_predict": output_limit,
        }}
    else:
        url = _endpoint("/v1/chat/completions")
        body = {"model": model, "messages": messages, "stream": True, "stream_options": {"include_usage": True}, "temperature": 0.25}
        body["max_tokens"] = output_limit

    timeout = httpx.Timeout(connect=10.0, read=180.0, write=30.0, pool=10.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, headers=_headers(), json=body) as response:
                if not response.is_success:
                    raise AIProviderError(f"The configured model provider returned HTTP {response.status_code}.")
                complete = False
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    if settings.ai_provider == "ollama":
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError as exc:
                            if profile:
                                raise AIProviderError("Invalid model response.") from exc
                            continue
                        if not isinstance(payload, dict) or payload.get("error"):
                            raise AIProviderError("The model provider reported a generation error.")
                        if profile and payload.get("model") != model:
                            raise AIProviderError("Unexpected model in the generation stream.")
                        message = payload.get("message", {})
                        if not isinstance(message, dict) or not isinstance(message.get("content", ""), str):
                            raise AIProviderError("Invalid model response.")
                        token = message.get("content", "")
                        if token:
                            yield token
                        if on_usage and ("prompt_eval_count" in payload or "eval_count" in payload or
                                         (profile and payload.get("done") is True)):
                            counts = (payload.get("prompt_eval_count"), payload.get("eval_count"))
                            if profile:
                                on_usage(*counts, profile.digest)
                            else:
                                on_usage(*counts)
                        if payload.get("done") is True:
                            complete = True
                            break
                    else:
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            payload = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        choice = (payload.get("choices") or [{}])[0]
                        usage = payload.get("usage") or {}
                        if on_usage and usage:
                            on_usage(usage.get("prompt_tokens"), usage.get("completion_tokens"))
                        delta = choice.get("delta") or {}
                        token = delta.get("content", "")
                        if isinstance(token, str) and token:
                            yield token
                if profile and not complete:
                    raise AIProviderError("The foundation model stream ended before completion.")
    except (httpx.TimeoutException, httpx.ConnectError) as exc:
        raise AIProviderError("Medha could not reach the configured model provider. Check its URL and service status.") from exc
    except httpx.HTTPError as exc:
        raise AIProviderError("The model provider request failed. Check the provider configuration and logs.") from exc


async def warm_default_model() -> None:
    """Exercise the selected gateway once when the operator requires chat at startup."""
    model = require_model()
    if settings.ai_provider == "native":
        from app.services.native_model import verify_native
        await run_in_threadpool(verify_native)
        return
    # The warm-up is a fixed synthetic turn. No user context reaches the server.
    produced = False

    def usage(_inputs: int | None, outputs: int | None, model_version: str | None = None) -> None:
        nonlocal produced
        if isinstance(outputs, int) and outputs > 0:
            produced = True

    try:
        async with asyncio.timeout(120):
            async for token in stream_chat([{"role": "user", "content": "Reply OK."}], model, usage, max_tokens=4):
                produced = produced or bool(token.strip())
    except TimeoutError as exc:
        raise AIProviderError("The configured chat model timed out during startup.") from exc
    if not produced:
        raise AIProviderError("The configured chat model produced no tokens during startup.")


async def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts or not settings.embedding_model or not settings.ai_base_url:
        return []
    if settings.ai_provider == "ollama":
        url = _endpoint("/api/embed")
        body: dict[str, Any] = {"model": settings.embedding_model, "input": texts}
    elif settings.ai_provider == "openai-compatible":
        url = _endpoint("/v1/embeddings")
        body = {"model": settings.embedding_model, "input": texts}
    else:
        return []
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, headers=_headers(), json=body)
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            return []
        if settings.ai_provider == "ollama":
            vectors = payload.get("embeddings", [])
        else:
            data = payload.get("data", [])
            if not isinstance(data, list) or len(data) != len(texts) or any(not isinstance(item, dict) for item in data):
                return []
            if sorted(item.get("index", -1) for item in data) != list(range(len(texts))):
                return []
            vectors = [item.get("embedding") for item in sorted(data, key=lambda item: item["index"])]
        # Never compact invalid vectors: that would attach the next document's embedding
        # to the wrong passage. Reject the whole batch, preserving lexical fallback.
        if len(vectors) != len(texts):
            return []
        if any(not isinstance(vector, list) or len(vector) != settings.embedding_dimension or
               any(type(value) not in {int, float} or not math.isfinite(value) for value in vector)
               for vector in vectors):
            return []
        return vectors
    except (httpx.HTTPError, ValueError, TypeError):
        return []
