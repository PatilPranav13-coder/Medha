"""Memory-mapped data shared by Medha ranks on one immutable filesystem snapshot."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist

from .pretrain_1b import batch, load_dataset
from .tokenizer import ByteBPETokenizer

Dataset = tuple[ByteBPETokenizer, dict[str, torch.Tensor], str]


def _map_shared_files(root: Path, sequence: int) -> Dataset:
    """Repeat cheap local metadata checks; rank zero verifies the shared token file contents."""
    if sys.byteorder != "little":
        raise ValueError("Medha's i16le stream requires a little-endian training host.")
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["format"] != "medha-token-stream-i16le-v1":
        raise ValueError("Unsupported token stream format.")
    raw = (root / "tokenizer.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer digest differs from the local manifest.")
    tokenizer = ByteBPETokenizer.from_state(json.loads(raw))
    if tokenizer.vocab_size != manifest["vocab_size"]:
        raise ValueError("Tokenizer vocabulary differs from the local manifest.")
    streams = {}
    for split in ("train", "validation"):
        count = manifest["splits"][split]["tokens"]
        path = root / f"{split}.bin"
        if type(count) is not int or count <= sequence or path.stat().st_size != 2 * count:
            raise ValueError(f"Invalid {split} token count or file length.")
        streams[split] = torch.from_file(str(path), size=count, dtype=torch.int16)
    return tokenizer, streams, hashlib.sha256(manifest_bytes).hexdigest()


def _validate_ids(splits: dict[str, torch.Tensor], vocab_size: int) -> None:
    # A correct digest authenticates bytes against the manifest, but the bytes
    # may still contain an ID that would fail an embedding lookup on the GPU.
    chunk = 1024 * 1024
    for split, stream in splits.items():
        for offset in range(0, stream.numel(), chunk):
            smallest, largest = torch.aminmax(stream[offset:offset + chunk])
            if smallest.item() < 0 or largest.item() >= vocab_size:
                raise ValueError(f"Token ID outside the vocabulary in {split}.")


def load_sharded_dataset(root: Path, sequence: int, *, expected_vocab_size: int = 32768) -> Dataset:
    """Verify once per shared immutable volume and reach agreement before returning on any rank.

    Each rank must use the same prepared corpus on the same immutable shared
    mount. Node-local copies require separate content verification. The caller
    sets the distributed timeout to cover the full pass through the corpus.
    """
    group = dist.is_initialized()
    rank = dist.get_rank() if group else 0
    result = None
    failure = None
    stamp = bytes(32)
    try:
        if sequence < 1 or not 1 <= expected_vocab_size <= 32768:
            raise ValueError("Sequence and expected vocabulary must fit the prepared stream.")
        result = load_dataset(root, sequence) if rank == 0 else _map_shared_files(root, sequence)
        tokenizer, splits, fingerprint = result
        if tokenizer.vocab_size != expected_vocab_size:
            raise ValueError("Tokenizer vocabulary differs from the model preset.")
        if rank == 0:
            _validate_ids(splits, tokenizer.vocab_size)
        # Agree on shape settings as well as the manifest; valid but unequal
        # sequence lengths could cause a later distributed shape mismatch.
        stamp = hashlib.sha256(f"{fingerprint}/{sequence}/{expected_vocab_size}".encode()).digest()
    except Exception as exc:
        # Rank-local I/O or validation errors must still join the exchange.
        failure = exc

    if group:
        device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")
        local = torch.tensor([int(failure is not None), *stamp], device=device, dtype=torch.uint8)
        packets = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(packets, local)
        statuses = [bytes(packet.cpu().tolist()) for packet in packets]
        failed_ranks = [i for i, status in enumerate(statuses) if status[0]]
        if failed_ranks:
            detail = f" ({failure})" if failure is not None else ""
            raise ValueError(f"Shared corpus verification failed on ranks {failed_ranks}.{detail}") from failure
        if any(status != statuses[0] for status in statuses[1:]):
            raise ValueError("Ranks disagree on corpus manifest fingerprint or model data settings.")
    if failure is not None:
        raise ValueError(f"Corpus verification failed: {failure}") from failure
    assert result is not None
    return result


def sample_batch(data: torch.Tensor, *, split: str, sequence: int, size: int, seed: int,
                 step: int, rank: int, microbatch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample real windows with replacement, independent of process RNG state.

    Rank identifies the data-parallel replica; its tensor/pipeline peers must
    pass the same value. Validation uses a fixed seed per rank and batch index
    across all checkpoints. Resumption needs only the completed optimizer step
    and the identical seed, data, topology and batching settings.
    """
    if split not in {"train", "validation"}:
        raise ValueError("Expected the train or validation split.")
    if min(rank, step, microbatch) < 0 or min(size, sequence) < 1 or data.numel() <= sequence:
        raise ValueError("Invalid sampling coordinates, stream length or batch dimensions.")
    index = step if split == "train" else 0
    key = f"medha-sharded-v1/{seed}/{split}/{index}/{rank}/{microbatch}".encode("ascii")
    sub_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    rng = torch.Generator(device="cpu").manual_seed(sub_seed)
    return batch(data, sequence, size, rng, device)
