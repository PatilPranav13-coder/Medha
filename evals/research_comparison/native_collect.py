"""Collect Medha answers directly from a trusted native sharded training checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TypeVar

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from medha_local_llm.model import MedhaTransformer, ModelConfig
from medha_local_llm.pretrain_1t import EXPECTED_PARAMETERS
from medha_local_llm.research_1t import trillion_config
from medha_local_llm.sharded_checkpoint import load_model_checkpoint
from medha_local_llm.sharded_model import build_sharded_model, validate_parameter_coverage
from medha_local_llm.tokenizer import ByteBPETokenizer
from .collect import checked_packets
from .protocol import digest

T = TypeVar("T")


def collective_io(action: Callable[[], T], device: torch.device) -> T:
    """Propagate local input/output errors before any rank starts its next forward."""
    error = None
    try:
        result = action()
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        error = exc
    ok = torch.tensor(int(error is None), device=device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise ValueError("A rank could not validate its input or write the comparison output.") from error
    return result


def inputs(requests: Path, checkpoint: Path, data: Path, config: ModelConfig, world: int) -> tuple:
    packets = checked_packets(requests)
    raw = (checkpoint / "complete.json").read_bytes()
    checkpoint_hash = hashlib.sha256(raw).hexdigest()
    header = json.loads(raw)
    settings = header["settings"]
    if (header["format"] != "medha-dense-dcp-v1" or header["torch"] != str(torch.__version__)
            or settings["algorithm"] != "medha-dense-fsdp2-adamw-v1" or settings["config"] != asdict(config)
            or header["world_size"] != world or settings["world_size"] != world
            or type(header["step"]) is not int or header["step"] < 1 or len(header["rank_digests"]) != world):
        raise ValueError("The native training configuration, checkpoint or world size differs.")
    native = (data / "manifest.json").read_bytes()
    manifest = json.loads(native)
    tok = (data / "tokenizer.json").read_bytes()
    if (hashlib.sha256(native).hexdigest() != settings["corpus_sha256"]
            or manifest["format"] != "medha-token-stream-i16le-v1"
            or hashlib.sha256(tok).hexdigest() != manifest["tokenizer_sha256"]):
        raise ValueError("The tokenizer or prepared corpus fingerprint differs from training.")
    tokenizer = ByteBPETokenizer.from_state(json.loads(tok))
    if tokenizer.vocab_size != config.vocab_size or manifest["vocab_size"] != config.vocab_size:
        raise ValueError("The tokenizer vocabulary differs from the checkpoint configuration.")
    return packets, checkpoint_hash, settings, tokenizer


@torch.no_grad()
def greedy(model: MedhaTransformer, tokenizer: ByteBPETokenizer, packet: dict,
           device: torch.device) -> tuple[str | None, int, str | None]:
    prompt = tokenizer.encode_chat(packet["messages"], add_assistant_prompt=True)
    limit = packet["max_output_tokens"]
    if len(prompt) + limit > model.config.block_size:
        # Truncating either evidence or output would invalidate equal-budget comparisons.
        return None, 0, "context_overflow"
    tokens = torch.tensor([prompt], device=device, dtype=torch.long)
    cache = None
    generated: list[int] = []
    used = 0
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for _ in range(limit):
            logits, _, cache = model(tokens, past_key_values=cache, use_cache=True)
            if dist.get_rank() == 0:
                scores = logits[0, -1]
                chosen = torch.where(torch.isfinite(scores).all(), scores.argmax(), -1).reshape(1)
                del scores
            else:
                chosen = torch.empty(1, device=device, dtype=torch.long)
            del logits
            # One decision per decoding step keeps all FSDP workers in the same collectives.
            dist.broadcast(chosen, src=0)
            token = int(chosen.item())
            if token < 0:
                return None, used, "nonfinite_logits"
            used += 1
            if token == tokenizer.eos_token_id:
                break
            generated.append(token)
            tokens = chosen.view(1, 1)
    answer = tokenizer.decode(generated)
    return (answer, used, None) if answer.strip() else (None, used, "empty_generation")


def collect(requests: Path, checkpoint: Path, data: Path, out: Path, device: torch.device,
            config: ModelConfig, expected_parameters: int) -> tuple[int, int]:
    rank, world = dist.get_rank(), dist.get_world_size()
    packets, checkpoint_hash, settings, tokenizer = collective_io(
        lambda: inputs(requests, checkpoint, data, config, world), device)
    packet_hash = digest(packets)
    signature = torch.tensor(list(bytes.fromhex(checkpoint_hash + packet_hash)), dtype=torch.uint8, device=device)
    signatures = [torch.empty_like(signature) for _ in range(world)]
    dist.all_gather(signatures, signature)
    if any(not torch.equal(item, signature) for item in signatures):
        raise ValueError("Workers disagree on the checkpoint or frozen requests.")
    if device.type == "cuda":
        free = torch.tensor(torch.cuda.mem_get_info(device)[0], device=device)
        dist.all_reduce(free, op=dist.ReduceOp.MIN)
        if free.item() * world <= 4 * expected_parameters:
            raise ValueError("Insufficient aggregate free GPU memory even for the local FP32 weight shards.")
        bf16 = torch.tensor(int(torch.cuda.is_bf16_supported(including_emulation=False)), device=device)
        dist.all_reduce(bf16, op=dist.ReduceOp.MIN)
        if not bf16.item():
            raise ValueError("Native collection requires BF16 on every GPU.")
    metadata = out.with_name(out.name + ".run.json")
    with ExitStack() as stack:
        def open_outputs():
            if rank != 0:
                return None, None
            out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            if metadata.exists() or metadata.is_symlink():
                raise FileExistsError("A collection receipt already exists.")

            def exclusive(path: Path):
                return stack.enter_context(open(path, "x", encoding="utf-8", newline="\n",
                                                opener=lambda p, f: os.open(p, f, 0o600)))

            return exclusive(out), exclusive(metadata)

        answers, receipt = collective_io(open_outputs, device)
        mesh = init_device_mesh(device.type, (world,))
        model = build_sharded_model(config, mesh, seed=settings["seed"], mixed_precision=device.type == "cuda")
        model.eval()
        model.gradient_checkpointing = False
        validate_parameter_coverage(model, expected_parameters)
        step = load_model_checkpoint(checkpoint, model, settings=settings, manifest_sha256=checkpoint_hash)
        started = datetime.now(timezone.utc).isoformat()
        errors = 0
        for packet in packets:
            answer, count, error = greedy(model, tokenizer, packet, device)
            errors += error is not None

            def write_answer() -> None:
                if answers is not None:
                    row = {"id": packet["id"], "request_sha256": packet["request_sha256"],
                           "answer": answer, "output_tokens": count, "error": error}
                    answers.write(json.dumps(row, ensure_ascii=False) + "\n")
                    answers.flush()

            collective_io(write_answer, device)

        def write_receipt() -> None:
            if receipt is not None:
                json.dump({"provider": "medha_native_fsdp2",
                           "requested_and_verified_response_model": f"medha-dcp-sha256:{checkpoint_hash}",
                           "checkpoint_step": step, "corpus_sha256": settings["corpus_sha256"],
                           "requests_sha256": packet_hash, "started_utc": started,
                           "finished_utc": datetime.now(timezone.utc).isoformat(), "world_size": world,
                           "attempted": len(packets), "provider_errors": errors, "tools": [],
                           "decoding": "greedy, native EOS, shared rank-zero decisions"}, receipt, indent=2)
                receipt.flush()

        collective_io(write_receipt, device)
    return len(packets), errors


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "checkpoint", "data", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if (not torch.cuda.is_available() or not dist.is_nccl_available() or int(os.environ.get("WORLD_SIZE", "1")) < 2
            or not 0 <= rank < torch.cuda.device_count()):
        cli.error("Use torchrun on the original checkpoint's allocated CUDA/NCCL mesh.")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=2))
    try:
        count, errors = collect(**vars(args), device=device, config=trillion_config(),
                                expected_parameters=EXPECTED_PARAMETERS)
        if dist.get_rank() == 0:
            print(f"Collected {count} case outcomes with {errors} failures.")
        return int(errors > 0)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
