"""Check cross-rank visibility and write access on a checkpoint volume."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

import torch
import torch.distributed as dist


def _publish(path: Path, payload: bytes, owned: list[Path]) -> None:
    # Record ownership after exclusive creation and before writing, so even
    # partial writes are cleaned up without deleting a preexisting file.
    with path.open("xb") as stream:
        owned.append(path)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _matches(path: Path, payload: bytes) -> bool:
    with path.open("rb") as stream:
        return stream.read(len(payload) + 1) == payload


def verify_shared_directory(directory: Path, device: torch.device) -> None:
    """Require a fresh shared read/write round trip before allocating model weights.

    Call on every rank using its own path to the trusted checkpoint volume and
    the collective device. A hard process crash can leave a probe directory.
    """
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    owned: list[Path] = []
    created_probe = False
    nonce = bytes(16)
    setup_failed = False

    def any_failed(local: bool) -> bool:
        if world == 1:
            return local
        flag = torch.tensor(int(local), dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    if rank == 0:
        try:
            nonce = secrets.token_bytes(16)
            probe = directory / f".medha-storage-probe-{nonce.hex()}"
            directory.mkdir(parents=True, exist_ok=True)
            probe.mkdir(mode=0o700)
            created_probe = True
            _publish(probe / "leader", nonce, owned)
        except OSError:
            setup_failed = True
    if world > 1:
        header = torch.tensor([int(setup_failed), *nonce], device=device, dtype=torch.uint8)
        dist.broadcast(header, src=0)
        fields = bytes(header.cpu().tolist())
        setup_failed, nonce = bool(fields[0]), fields[1:]
    probe = directory / f".medha-storage-probe-{nonce.hex()}"
    failures = ["coordinator could not create a fresh probe"] if setup_failed else []

    if not failures:
        write_failed = False
        try:
            if _matches(probe / "leader", nonce):
                _publish(probe / f"rank-{rank}", nonce + rank.to_bytes(8, "big"), owned)
            else:
                write_failed = True
        except OSError:
            write_failed = True
        if any_failed(write_failed):
            failures.append("at least one rank could not read the coordinator marker or write its own")

    if not failures:
        missing = False
        if rank == 0:
            try:
                missing = any(
                    not _matches(probe / f"rank-{i}", nonce + i.to_bytes(8, "big"))
                    for i in range(world)
                )
            except OSError:
                missing = True
        # Nobody removes their marker until rank zero has checked every one.
        if any_failed(missing):
            failures.append("the coordinator could not verify all rank markers")

    cleanup_failed = False
    for marker in reversed(owned):
        try:
            marker.unlink()
        except OSError:
            cleanup_failed = True
    if any_failed(cleanup_failed):
        failures.append("at least one rank could not remove its marker")
    directory_failed = False
    if rank == 0 and created_probe:
        try:
            # Never recurse: unrelated entries, even inside the fresh probe
            # directory, belong to someone else and must be preserved.
            probe.rmdir()
        except OSError:
            directory_failed = True
    if any_failed(directory_failed):
        failures.append("the coordinator could not remove its probe directory")
    if failures:
        raise ValueError("Shared checkpoint directory check failed: " + "; ".join(failures))
