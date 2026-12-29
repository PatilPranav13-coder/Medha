"""Optional native checkpoint inference; no provider, download, or training side effects."""
from __future__ import annotations

import codecs
import hashlib
import importlib.util
from collections import OrderedDict
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from threading import Event, Lock

from app.core.config import settings
from app.services.model_context import PromptBudget, PromptTooLong

_lock = Lock()
_loaded: tuple | None = None
_identity: tuple | None = None
_metadata: dict = {}
_prefix_cache: OrderedDict[tuple[str, str, str], tuple[tuple[object, object], ...]] = OrderedDict()
_prefix_cache_bytes = 0
_PREFIX_CACHE_MAX_BYTES = 64 * 1024 * 1024
_PREFIX_CACHE_MAX_ENTRIES = 4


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
        "kv_cache_storage_dtype": settings.native_kv_cache_dtype,
        "evidence_level": "experimental_checkpoint",
        "notice": ("Nivaru automatically selects an internal decoder for each question. "
                   "The installed bundle is experimental."
                   if settings.native_format == "unified" else
                   "Checkpoint inference is experimental. A loaded model is not evidence of research capability."),
        **(_metadata if status == "loaded" else {}),
    }


def _file_identity(path: Path) -> tuple:
    stat = path.stat()
    # An atomic replacement may preserve the old size and modification time.
    return str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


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
                     "expert_parameters": {key: sum(p.numel() for p in expert.parameters())
                                           for key, expert in net.experts.items()}}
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
        # The loader and the digest open this path separately. A rotation
        # must never label an answer with the replacement model's hash.
        if _file_identity(path) != identity:
            raise ValueError("The checkpoint changed during loading.")
    except Exception as exc:
        # Pickle errors can include arbitrary checkpoint strings: expose no raw exception.
        raise ValueError("The native checkpoint is corrupt or incompatible with this model runtime.") from exc
    metadata = {
        "checkpoint_sha256": digest,
        "parameters": sum(p.numel() for p in net.parameters()) + extra.get("planner_parameters", 0),
        "context_tokens": window,
        "device": str(device),
        **extra,
    }
    # Lock-free readiness checks may see the new identity as soon as it is set.
    _loaded = (net, tokenizer, device)
    _metadata = metadata
    _identity = identity
    return _loaded


def _cached_system_prefix(net, tokenizer, device, messages, checkpoint_sha256: str):
    """Return an LRU-cached system-prefix KV state, bounded by retained tensor bytes."""
    global _prefix_cache_bytes
    if not messages or messages[0].get("role") != "system":
        return None, 0
    import torch

    prefix_ids = [
        tokenizer.bos_token_id,
        tokenizer.special_token_ids["<system>"],
        *tokenizer.encode(messages[0]["content"]),
    ]
    if not prefix_ids:
        return None, 0
    key_hash = hashlib.sha256(",".join(map(str, prefix_ids)).encode("ascii")).hexdigest()
    cache_key = (checkpoint_sha256, key_hash, str(device))
    cached = _prefix_cache.get(cache_key)
    if cached is not None:
        _prefix_cache.move_to_end(cache_key)
        return cached, len(prefix_ids)

    prefix_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        _, _, computed = net(prefix_tensor, use_cache=True)
    retained = tuple((key.detach(), value.detach()) for key, value in computed)
    size = sum(t.numel() * t.element_size() for layer in retained for t in layer)
    if size > _PREFIX_CACHE_MAX_BYTES:
        return None, 0
    while _prefix_cache and (
        len(_prefix_cache) >= _PREFIX_CACHE_MAX_ENTRIES
        or _prefix_cache_bytes + size > _PREFIX_CACHE_MAX_BYTES
    ):
        _, evicted = _prefix_cache.popitem(last=False)
        _prefix_cache_bytes -= sum(t.numel() * t.element_size() for layer in evicted for t in layer)
    _prefix_cache[cache_key] = retained
    _prefix_cache_bytes += size
    return retained, len(prefix_ids)


def verify_native() -> dict:
    """An explicit operator/user request may load weights; catalog reads never do."""
    with _lock:
        _load()
        return native_status()


def native_sampling(has_planner: bool) -> dict[str, float | int]:
    """Keep benchmark receipts and the chat decoder on the same sampling policy."""
    return {"top_k": 1} if has_planner else {"temperature": 0.7, "top_p": 0.9}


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
        return PromptBudget(window, output, lambda text: max(v.count_tokens(text) for v in tokenizer.values()),
                            per_message=1, template=2)
    window, output = _native_limits(net.config.block_size)
    # encode_chat uses one role marker per turn, a BOS and an assistant prefix.
    return PromptBudget(window, output, tokenizer.count_tokens, per_message=1, template=2)


class _TextStream:
    """Emit stable text while preserving decode(...).strip() across byte boundaries."""

    def __init__(self, emit: Callable[[str], None]) -> None:
        self.emit = emit
        self.utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""
        self.started = False

    def feed(self, data: bytes, *, final: bool = False) -> None:
        fragment = self.pending + self.utf8.decode(data, final=final)
        if not self.started:
            fragment = fragment.lstrip()
        # A later token may make trailing spaces internal to a code block.
        stable = fragment.rstrip()
        self.pending = fragment[len(stable):]
        if stable:
            self.started = True
            self.emit(stable)


def generate_native(messages: list[dict[str, str]], stop: Event | None = None, *, max_tokens: int | None = None,
                    cancelled: Callable[[], bool] | None = None,
                    max_new_tokens: int | None = None,
                    on_delta: Callable[[str], None] | None = None) -> tuple[str, int, int, str]:
    def check_for_disconnect(*_: object) -> None:
        if stop is not None and stop.is_set():
            raise InterruptedError("Native generation cancelled.")

    def should_cancel() -> bool:
        # The optimized CPU path uses functional operations, so a module
        # hook alone cannot interrupt buffered generation between tokens.
        check_for_disconnect()
        return bool(cancelled and cancelled())

    with _lock:
        if should_cancel():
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
        # Reference decoding can also stop before a forward pass starts.
        hook = net.register_forward_pre_hook(check_for_disconnect) if stop is not None else nullcontext()
        cache_dtype = {
            "none": None,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[settings.native_kv_cache_dtype]
        with hook, torch.inference_mode():
            # Unified experts share a checkpoint hash and use their own prompt
            # framing. Only reuse KV from the decoder chat serialization.
            prefix_cache, prefix_length = (None, 0)
            checkpoint_sha256 = _metadata.get("checkpoint_sha256")
            if cache_dtype is None and unified is None and checkpoint_sha256:
                prefix_cache, prefix_length = _cached_system_prefix(
                    net, tokenizer, device, messages, checkpoint_sha256
                )
            # Use the verified decoder settings for the science planner.
            sampling = native_sampling(unified is not None and unified.science_planner is not None)
            # A unified expert can revise the entire draft during checked_answer.
            # Keep that path private until validation finishes.
            stream = _TextStream(on_delta) if on_delta is not None and unified is None else None

            def publish(token: int) -> None:
                check_for_disconnect()
                if stream is not None:
                    stream.feed(tokenizer.token_bytes(token, skip_special_tokens=True))

            output = net.generate(
                tokens, max_new_tokens=limit,
                eos_token_id=tokenizer.eos_token_id, cache_dtype=cache_dtype,
                prefix_key_values=prefix_cache, prefix_length=prefix_length,
                cancelled=should_cancel, on_token=publish if stream is not None else None, **sampling,
            )
            # A final sample can finish without another trip through the loop.
            check_for_disconnect()
            if stream is not None:
                stream.feed(b"", final=True)
        generated = output[0, len(ids):].tolist()
        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
        if unified is not None:
            answer = unified.checked_answer(messages[-1]["content"], answer)
        return answer, len(ids), len(generated), _metadata["checkpoint_sha256"]
