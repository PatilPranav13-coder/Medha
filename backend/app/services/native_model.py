"""Optional native checkpoint inference; no provider, download, or training side effects."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
import importlib.util
from contextlib import nullcontext
from pathlib import Path
from threading import Event, Lock

from app.core.config import settings

_lock = Lock()
_loaded: tuple | None = None
_identity: tuple | None = None
_metadata: dict = {}


def native_status() -> dict:
    path = Path(settings.native_checkpoint).expanduser() if settings.native_checkpoint else None
    present = bool(path and path.is_file())
    available = importlib.util.find_spec("torch") is not None
    status = "checkpoint_missing" if not present else "runtime_missing" if not available else "not_loaded"
    if _loaded is not None and present and path:
        try:
            if _identity == _file_identity(path):
                status = "loaded"
        except OSError:
            # A deployment can rotate the checkpoint between the presence and identity checks.
            present, status = False, "checkpoint_missing"
    return {
        "status": status,
        "configured": present and available,
        "checkpoint_present": present,
        "runtime_available": available,
        "capability_evaluated": False,
        "evidence_level": "experimental_checkpoint",
        "notice": "Checkpoint inference is experimental. A loaded model is not evidence of research capability.",
        **(_metadata if status == "loaded" else {}),
    }


def _file_identity(path: Path) -> tuple:
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


def _load() -> tuple:
    global _loaded, _identity, _metadata
    if not settings.native_checkpoint:
        raise ValueError("Set MEDHA_NATIVE_CHECKPOINT to your own evaluated native checkpoint.")
    path = Path(settings.native_checkpoint).expanduser()
    if not path.is_file():
        raise ValueError("The configured native checkpoint is missing. No weights are downloaded automatically.")
    identity = _file_identity(path)
    if _loaded is not None and identity == _identity:
        return _loaded
    try:
        import torch
        from medha_local_llm.model import load_checkpoint
    except ImportError as exc:
        raise ValueError("Install medha_local_llm/requirements.txt to enable native inference.") from exc
    if settings.native_device not in {"cpu", "cuda"}:
        raise ValueError("MEDHA_NATIVE_DEVICE must be cpu or cuda.")
    if settings.native_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in the inference runtime.")
    device = torch.device(settings.native_device)
    try:
        net, tokenizer = load_checkpoint(path, device)
        if not hasattr(tokenizer, "encode_chat"):
            raise ValueError("This checkpoint predates the native chat tokenizer.")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except Exception as exc:
        # Pickle errors can include arbitrary checkpoint strings: expose no raw exception.
        raise ValueError("The native checkpoint is corrupt or incompatible with this model runtime.") from exc
    _loaded = (net, tokenizer, device)
    _identity = identity
    _metadata = {
        "checkpoint_sha256": digest,
        "parameters": sum(p.numel() for p in net.parameters()),
        "context_tokens": net.config.block_size,
        "device": str(device),
    }
    return _loaded


def verify_native() -> dict:
    """An explicit operator/user request may load weights; catalog reads never do."""
    with _lock:
        _load()
        return native_status()


def generate_native(messages: list[dict[str, str]], stop: Event | None = None, *, max_new_tokens: int | None = None,
                    cancelled: Callable[[], bool] | None = None) -> tuple[str, int, int, str]:
    def check_for_disconnect(*_: object) -> None:
        if stop is not None and stop.is_set():
            raise InterruptedError("Native generation cancelled.")

    with _lock:
        check_for_disconnect()
        if cancelled and cancelled():
            raise RuntimeError("Native request cancelled.")
        net, tokenizer, device = _load()
        import torch

        limit = max(1, min(settings.native_max_tokens, 512, net.config.block_size // 2))
        if max_new_tokens is not None:
            limit = min(limit, max_new_tokens)
        ids = tokenizer.encode_chat(messages, add_assistant_prompt=True)
        ids = ids[-(net.config.block_size - limit):]
        if not ids:
            raise ValueError("The native tokenizer produced an empty prompt.")
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        # Each decode step calls the module. A per-call hook lets a disconnected
        # client stop at the next forward pass while preserving the model's KV cache.
        hook = net.register_forward_pre_hook(check_for_disconnect) if stop is not None else nullcontext()
        with hook, torch.inference_mode():
            output = net.generate(tokens, max_new_tokens=limit, temperature=0.7, top_p=0.9,
                                  eos_token_id=tokenizer.eos_token_id, **({"cancelled": cancelled} if cancelled else {}))
        generated = output[0, len(ids):].tolist()
        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
        return answer, len(ids), len(generated), _metadata["checkpoint_sha256"]
