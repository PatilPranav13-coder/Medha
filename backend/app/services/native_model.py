"""Optional native checkpoint inference; no provider, download, or training side effects."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
import importlib.util
from contextlib import nullcontext
from pathlib import Path
from threading import Event, Lock

from app.core.config import settings
from app.services.model_context import PromptBudget, PromptTooLong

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
        "notice": ("Medha automatically selects an internal decoder for each question. The installed bundle is experimental."
                   if settings.native_format == "unified" else
                   "Checkpoint inference is experimental. A loaded model is not evidence of research capability."),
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
        extra = {}
        if settings.native_format == "unified":
            from medha_local_llm.unified import load_unified
            net, tokenizer, profile = load_unified(path)
            net.to(device)
            window = max(expert.config.block_size for expert in net.experts.values())
            extra = {"format": "unified", "profile": profile, "science_planner": net.science_planner is not None,
                     "expert_parameters": {key: sum(p.numel() for p in expert.parameters()) for key, expert in net.experts.items()}}
            if net.science_planner:
                planner = net.science_planner
                heads = (planner.topic, planner.role, *planner.form.values())
                extra["planner_parameters"] = sum(head.weights.numel() + head.bias.numel() for head in heads)
        else:
            net, tokenizer = load_checkpoint(path, device)
            window = net.config.block_size
        if settings.native_format == "decoder" and not hasattr(tokenizer, "encode_chat"):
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
        "parameters": sum(p.numel() for p in net.parameters()) + extra.get("planner_parameters", 0),
        "context_tokens": window,
        "device": str(device),
        **extra,
    }
    return _loaded


def verify_native() -> dict:
    """An explicit operator/user request may load weights; catalog reads never do."""
    with _lock:
        _load()
        return native_status()


def _native_limits(block_size: int) -> tuple[int, int]:
    window = min(block_size, settings.chat_window)
    return window, max(1, min(settings.native_max_tokens, settings.max_output_tokens, 512, window // 4))


def native_prompt_budget() -> PromptBudget:
    # Normal turns only need a read-only tokenizer. Avoid waiting behind an
    # active decode before admission unless the checkpoint must actually load.
    loaded = _loaded
    if not loaded or _identity != _file_identity(Path(settings.native_checkpoint).expanduser()):
        with _lock:
            loaded = _load()
    net, tokenizer, _ = loaded
    if settings.native_format == "unified":
        window, output = _native_limits(max(expert.config.block_size for expert in net.experts.values()))
        # The prompt must fit at least the longest-context expert, even when each
        # branch learned a different BPE vocabulary.
        return PromptBudget(window, output, lambda text: max(len(v.encode(text)) for v in tokenizer.values()),
                            per_message=1, template=2)
    window, output = _native_limits(net.config.block_size)
    # encode_chat uses one role marker per turn, a BOS and an assistant prefix.
    return PromptBudget(window, output, lambda text: len(tokenizer.encode(text)), per_message=1, template=2)


def generate_native(messages: list[dict[str, str]], stop: Event | None = None, *, max_tokens: int | None = None,
                    cancelled: Callable[[], bool] | None = None,
                    max_new_tokens: int | None = None) -> tuple[str, int, int, str]:
    def check_for_disconnect(*_: object) -> None:
        if stop is not None and stop.is_set():
            raise InterruptedError("Native generation cancelled.")

    with _lock:
        check_for_disconnect()
        if cancelled and cancelled():
            raise RuntimeError("Native request cancelled.")
        net, tokenizer, device = _load()
        import torch

        unified = net if settings.native_format == "unified" else None
        window, limit = _native_limits(_metadata["context_tokens"] if unified is not None else net.config.block_size)
        # The Factory gateway and workspace chat use different keyword names.
        requested_limit = max_tokens if max_tokens is not None else max_new_tokens
        if requested_limit is not None:
            if requested_limit < 1:
                raise ValueError("The requested output limit must be positive.")
            limit = min(limit, requested_limit)
        if unified is not None:
            name, tokens = unified.prompt_for(messages, tokenizer, limit)
            tokenizer, net = tokenizer[name], unified.experts[name]
            ids = tokens[0].tolist()
        else:
            ids = tokenizer.encode_chat(messages, add_assistant_prompt=True)
        if len(ids) + limit > window:
            raise PromptTooLong("The native checkpoint has insufficient context for this prompt and reply.")
        if not ids:
            raise ValueError("The native tokenizer produced an empty prompt.")
        tokens = torch.tensor([ids], dtype=torch.long, device=device)
        # Each decode step calls the module. A per-call hook lets a disconnected
        # client stop at the next forward pass while preserving the model's KV cache.
        hook = net.register_forward_pre_hook(check_for_disconnect) if stop is not None else nullcontext()
        with hook, torch.inference_mode():
            # The calibrated prototype verifies its classifier's prediction, so
            # use the same greedy decode as the standalone checkpoint evaluator.
            sampling = {"top_k": 1} if unified is not None and unified.science_planner else {"temperature": 0.7, "top_p": 0.9}
            output = net.generate(tokens, max_new_tokens=limit, eos_token_id=tokenizer.eos_token_id,
                                  cancelled=cancelled, **sampling)
        generated = output[0, len(ids):].tolist()
        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
        if unified is not None:
            answer = unified.checked_answer(messages[-1]["content"], answer)
        return answer, len(ids), len(generated), _metadata["checkpoint_sha256"]
