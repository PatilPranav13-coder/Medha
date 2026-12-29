"""Measure the canonical native runtime or a streaming provider, without logging prompts."""
from __future__ import annotations

import hashlib
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.medha_brain import Brain, GenerationParams


class CheckpointError(RuntimeError):
    """Identity failures invalidate the entire run, even after earlier tasks succeeded."""


@dataclass(frozen=True)
class Sample:
    answer: str
    first: float
    elapsed: float
    generated_ids: int | None = None
    input_ids: int | None = None
    dropped_turns: int = 0
    checkpoint_sha256: str | None = None


class NativeCheckpoint:
    """A single-process measurement of the same checked answer users receive in native chat."""

    def __init__(self, expected: str | None = None) -> None:
        if expected is not None and not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise CheckpointError("Expected a lowercase SHA-256 checkpoint digest.")
        self.expected = expected
        self.receipt: dict[str, Any] = {}

    def warmup(self) -> None:
        # The API package lives under backend/. Keep torch and its dependencies
        # optional for the stub, served adapter and other evaluation commands.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
        try:
            from app.services import model_context, native_model
        finally:
            sys.path.pop(0)
        settings = native_model.settings
        if settings.native_format not in {"decoder", "unified"} or not settings.native_checkpoint:
            raise CheckpointError("Set MEDHA_NATIVE_CHECKPOINT and MEDHA_NATIVE_FORMAT (decoder or unified).")
        try:
            if self.expected:
                with Path(settings.native_checkpoint).expanduser().open("rb") as source:
                    if hashlib.file_digest(source, "sha256").hexdigest() != self.expected:
                        raise CheckpointError("Checkpoint does not match the requested SHA-256.")
            status = native_model.verify_native()
            digest = status.get("checkpoint_sha256")
            if status["status"] != "loaded" or not digest or (self.expected and self.expected != digest):
                raise CheckpointError("Could not verify the loaded native checkpoint.")
            self.budget = native_model.native_prompt_budget()
            self.fit = model_context.fit_prompt
            self.generate = native_model.generate_native
            self.sampling = native_model.native_sampling(bool(status.get("science_planner")))
            import torch
        except (OSError, ValueError, ImportError):
            raise CheckpointError("Native checkpoint unavailable. Check the runtime, format and local file.") from None
        torch.manual_seed(0)
        self.receipt = {
            "checkpoint_sha256": digest, "pinned": self.expected is not None,
            "parameters": status["parameters"], "context_tokens": status["context_tokens"],
            "format": settings.native_format, "device": status["device"],
            "torch_version": str(torch.__version__), "threads": torch.get_num_threads(),
            "kv_cache_storage_dtype": status["kv_cache_storage_dtype"],
            "science_planner": bool(status.get("science_planner")),
        }

    def policy(self, params: GenerationParams) -> dict[str, Any]:
        if not self.receipt:
            raise CheckpointError("Verify the native checkpoint before measuring it.")
        return {
            "max_tokens": min(params.max_tokens, self.budget.output), "window": self.budget.window,
            "format": self.receipt["format"], "science_planner": self.receipt["science_planner"],
            "kv_cache_storage_dtype": self.receipt["kv_cache_storage_dtype"],
            "seed": 0, **self.sampling,
        }

    def measure(self, messages: list[dict[str, str]], params: GenerationParams) -> Sample:
        limit = self.policy(params)["max_tokens"]
        started = time.perf_counter()
        first = None

        def observe(delta: str) -> None:
            nonlocal first
            if delta and first is None:
                first = time.perf_counter() - started

        packed, _ = self.fit(self.budget, messages[0]["content"], messages[-1]["content"], messages[1:-1], [])
        answer, inputs, outputs, digest = self.generate(packed, max_tokens=limit, on_delta=observe)
        elapsed = max(0.000001, time.perf_counter() - started)
        if digest != self.receipt["checkpoint_sha256"]:
            raise CheckpointError("Native checkpoint changed during measurement. Discard the run.")
        if not answer.strip():
            raise ValueError("Empty answer")
        # The unified planner can replace a draft. Until then no text is visible.
        return Sample(answer, first if first is not None else elapsed, elapsed, outputs, inputs,
                      (len(messages) - len(packed)) // 2, digest)


def measure(brain: Brain | NativeCheckpoint, messages: list[dict[str, str]], params: GenerationParams) -> Sample:
    if isinstance(brain, NativeCheckpoint):
        return brain.measure(messages, params)
    started = time.perf_counter()
    first = None
    chunks = []
    for chunk in brain.generate_stream(messages, params):
        if chunk and first is None:
            first = time.perf_counter() - started
        chunks.append(chunk)
    elapsed = max(0.000001, time.perf_counter() - started)
    answer = "".join(chunks)
    if first is None or not answer.strip():
        raise ValueError("Empty answer")
    return Sample(answer, first, elapsed)
