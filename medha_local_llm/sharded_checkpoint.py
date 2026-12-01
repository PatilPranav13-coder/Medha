"""Save training shards on a private, shared filesystem using PyTorch DCP.

Only resume checkpoints written by a trusted training job. The SHA-256 digests
detect damage; someone with write access could also replace the manifest. DCP
deserializes Python metadata, so this module must never accept public uploads.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions, get_model_state_dict, get_state_dict, set_model_state_dict, set_state_dict,
)
from torch.distributed.tensor import DTensor


_FORMAT = "medha-dense-dcp-v1"
_OPTIONS = StateDictOptions(full_state_dict=False, cpu_offload=False, strict=True)
_T = TypeVar("_T")


def _rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def _world() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def _device() -> torch.device:
    if _world() > 1 and dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _all_succeed(action: Callable[[], _T]) -> _T:
    """Surface local I/O errors to all ranks before another collective can hang."""
    error = None
    try:
        result = action()
    except (Exception, dcp.CheckpointException) as exc:
        if _world() == 1:
            raise
        error = exc
    if _world() > 1:
        ok = torch.tensor(int(error is None), device=_device())
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        if not ok.item():
            raise ValueError("A rank could not save or restore its checkpoint.") from error
    return result


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _rank_digest(directory: Path) -> str:
    # Each rank uses a DCP writer on its own local views. That writer always
    # names its single data file __0_0.distcp inside the rank's private subdirectory.
    return _digest(directory / ".metadata") + _digest(directory / "__0_0.distcp")


def _gather_digests(digest: str) -> list[str]:
    if _world() == 1:
        return [digest]
    value = torch.tensor(list(bytes.fromhex(digest)), dtype=torch.uint8, device=_device())
    received = [torch.empty_like(value) for _ in range(_world())]
    dist.all_gather(received, value)
    return [bytes(tensor.tolist()).hex() for tensor in received]


def _rank_views(value: Any) -> Any:
    """Use zero-copy local views so DCP never builds a global tensor or optimizer plan."""
    if isinstance(value, DTensor):
        return value.to_local()
    if isinstance(value, dict):
        return {k: _rank_views(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rank_views(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_rank_views(item) for item in value)
    return value


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _state(model: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int) -> dict[str, Any]:
    weights, moments = get_state_dict(model, optimizer, options=_OPTIONS)
    return {"model": weights, "optimizer": moments, "step": torch.tensor(step, dtype=torch.int64)}


def save_checkpoint(directory: Path, model: torch.nn.Module, optimizer: torch.optim.AdamW,
                    *, step: int, settings: dict[str, Any]) -> None:
    """Collectively publish one immutable optimizer step. Use a shared filesystem."""
    if type(step) is not int or step < 1:
        raise ValueError("A training checkpoint requires a positive completed step.")
    normalized_settings = _json(settings)

    # A failed attempt leaves a distinct staging directory and permits a safe retry.
    nonce = torch.tensor(list(uuid.uuid4().bytes), device=_device(), dtype=torch.uint8)
    if _world() > 1:
        dist.broadcast(nonce, src=0)
    stage = directory.with_name(f".{directory.name}.pending-{bytes(nonce.tolist()).hex()}")
    rank_dir = stage / f"rank-{_rank():06d}"

    def write_rank() -> str:
        if directory.exists():
            raise ValueError("The checkpoint destination already exists.")
        rank_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
        writer = dcp.FileSystemWriter(rank_dir, single_file_per_rank=True, thread_count=1,
                                      sync_files=True, overwrite=False)
        state = _rank_views(_state(model, optimizer, step))
        dcp.save(state, storage_writer=writer, no_dist=True)
        _sync_directory(rank_dir)
        return _rank_digest(rank_dir)

    digests = _gather_digests(_all_succeed(write_rank))

    def publish() -> None:
        if _rank() != 0:
            return
        manifest = {"format": _FORMAT, "torch": str(torch.__version__), "step": step,
                    "settings": json.loads(normalized_settings), "world_size": _world(),
                    "rank_digests": digests}
        with (stage / "complete.json").open("x", encoding="utf-8") as stream:
            stream.write(_json(manifest) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(stage)
        # Rename within the parent filesystem makes the fully written checkpoint
        # visible atomically. Racing jobs cannot replace a published nonempty directory.
        stage.rename(directory)
        _sync_directory(directory.parent)

    _all_succeed(publish)


def _verified_manifest(directory: Path, settings: dict[str, Any], manifest_sha256: str | None = None) -> dict:
    rank_dir = directory / f"rank-{_rank():06d}"

    def read_manifest() -> dict[str, Any]:
        if not (directory / "complete.json").is_file():
            raise ValueError("Checkpoint completion manifest is missing.")
        raw = (directory / "complete.json").read_bytes()
        if manifest_sha256 is not None and hashlib.sha256(raw).hexdigest() != manifest_sha256:
            raise ValueError("The checkpoint identity changed after comparison setup.")
        manifest = json.loads(raw)
        if (manifest["format"] != _FORMAT or manifest["torch"] != str(torch.__version__)
                or manifest["world_size"] != _world() or _json(manifest["settings"]) != _json(settings)):
            raise ValueError("Checkpoint format, PyTorch, world size or training settings differ.")
        if type(manifest["step"]) is not int or manifest["step"] < 1:
            raise ValueError("Checkpoint step is invalid.")
        if manifest["rank_digests"][_rank()] != _rank_digest(rank_dir):
            raise ValueError("Checkpoint shard or metadata digest differs.")
        return manifest

    return _all_succeed(read_manifest)


def load_model_checkpoint(directory: Path, model: torch.nn.Module, *, settings: dict[str, Any],
                          manifest_sha256: str) -> int:
    """Load only the authenticated local weight shards for inference on the original mesh."""
    manifest = _verified_manifest(directory, settings, manifest_sha256)

    def restore_rank() -> int:
        weights = get_model_state_dict(model, options=_OPTIONS)
        state = {"model": _rank_views(weights), "step": torch.tensor(0, dtype=torch.int64)}
        # A subset read skips the two AdamW moment tensors entirely. DCP reads
        # just this rank's private file and fills the local views in place.
        dcp.load(state, checkpoint_id=directory / f"rank-{_rank():06d}", no_dist=True)
        if state["step"].item() != manifest["step"]:
            raise ValueError("The checkpoint manifest and model step disagree.")
        set_model_state_dict(model, model_state_dict=weights, options=_OPTIONS)
        return manifest["step"]

    return _all_succeed(restore_rank)


def load_checkpoint(directory: Path, model: torch.nn.Module, optimizer: torch.optim.AdamW,
                    *, settings: dict[str, Any]) -> int:
    """Restore model and AdamW into local shards and return the completed step."""
    rank_dir = directory / f"rank-{_rank():06d}"
    manifest = _verified_manifest(directory, settings)

    def restore_rank() -> int:
        state = _state(model, optimizer, 0)
        views = _rank_views(state)
        dcp.load(views, checkpoint_id=rank_dir, no_dist=True)
        if views["step"].item() != manifest["step"]:
            raise ValueError("The checkpoint manifest and optimizer step disagree.")
        # DCP fills tensor views in place. AdamW's groups also contain scalar
        # Python hyperparameters, which DCP replaces in the views dictionary.
        state["optimizer"]["param_groups"] = views["optimizer"]["param_groups"]
        set_state_dict(model, optimizer, model_state_dict=state["model"],
                       optim_state_dict=state["optimizer"], options=_OPTIONS)
        return manifest["step"]

    return _all_succeed(restore_rank)
