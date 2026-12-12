"""Verify Medha's dense 1T architecture and estimate sharded state without allocating weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from dataclasses import asdict, dataclass

import torch

try:
    from .model import CHECKPOINT_VERSION, MedhaTransformer, ModelConfig
except ImportError:  # Support unittest discovery from the model folder.
    from model import CHECKPOINT_VERSION, MedhaTransformer, ModelConfig


def trillion_config() -> ModelConfig:
    """A distinct scratch model; neither its shape nor its weights match the 1B checkpoint."""
    return ModelConfig(
        vocab_size=32768, block_size=4096, n_embed=27648, n_heads=216,
        n_kv_heads=24, n_layers=128, dropout=0.0, tie_embeddings=True,
    )


@dataclass(frozen=True)
class ModelSize:
    embedding: int
    block: int
    blocks: int
    final_norm: int
    ffn_width: int

    @property
    def unique_parameters(self) -> int:
        return self.embedding + self.block * self.blocks + self.final_norm


def verify_size() -> ModelSize:
    """Build the actual module on PyTorch's metadata-only device and count tied tensors once."""
    config = trillion_config()
    with torch.device("meta"):
        model = MedhaTransformer(config)
    if model.token_embedding.weight is not model.lm_head.weight:
        raise RuntimeError("The 1T preset requires tied input and output embeddings.")
    size = ModelSize(
        embedding=model.token_embedding.weight.numel(),
        block=sum(p.numel() for p in model.blocks[0].parameters()),
        blocks=len(model.blocks),
        final_norm=model.norm.weight.numel(),
        ffn_width=model.blocks[0].feed_forward.gate_proj.out_features,
    )
    if size.unique_parameters != sum(p.numel() for p in model.parameters()):
        raise RuntimeError("The component counts do not match Medha's actual parameters.")
    return size


def audit_layers() -> dict:
    """Check all weight shapes and run a shape-only prefill through every block."""
    config = trillion_config()
    with torch.device("meta"), torch.inference_mode():
        model = MedhaTransformer(config).eval()
        prompt = torch.zeros((1, config.block_size), dtype=torch.long)
        logits, _, cache = model(prompt, use_cache=True, last_logits_only=True)
        layers = []
        for index, (block, (key, value)) in enumerate(zip(model.blocks, cache, strict=True)):
            expected = (1, config.n_kv_heads, config.block_size, config.head_dim)
            if tuple(key.shape) != expected or key.shape != value.shape:
                raise RuntimeError(f"Inconsistent attention cache at block {index}.")
            layers.append({"block": index, "weights": {n: list(p.shape) for n, p in block.named_parameters()},
                           "parameters": sum(p.numel() for p in block.parameters())})
        return {"scope": "metadata only", "layers": layers,
                "unique_parameters": sum(p.numel() for p in model.parameters()),
                "shared_embedding_shape": list(model.token_embedding.weight.shape),
                "final_norm_shape": list(model.norm.weight.shape),
                "bf16_full_prefill_logits_bytes": config.block_size * config.vocab_size * 2,
                "bf16_generation_prefill_logits_bytes": logits.numel() * 2}


@torch.inference_mode()
def audit_checkpoint(path: Path) -> dict:
    """Inspect a native dense 1T checkpoint read-only, in bounded tensor slices."""
    payload = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    config = trillion_config()
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION or payload.get("config") != asdict(config):
        raise ValueError("Expected a native version-2 checkpoint for the exact dense 1T preset.")
    with torch.device("meta"):
        reference = MedhaTransformer(config)
    weights = payload["model"]
    if weights.keys() != reference.state_dict().keys():
        raise ValueError("Checkpoint weight names differ from the 1T architecture.")
    for name, expected in reference.state_dict().items():
        tensor = weights[name]
        if not (isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu" and
                tensor.shape == expected.shape and tensor.is_floating_point() and tensor.is_contiguous()):
            raise ValueError(f"Incompatible native weight tensor: {name}")

    embedding, head = weights["token_embedding.weight"], weights["lm_head.weight"]
    if embedding.dtype != head.dtype:
        raise ValueError("Tied embedding and output weights must use the same dtype.")
    chunk = 1 << 20
    if embedding.data_ptr() != head.data_ptr():
        for left, right in zip(embedding.view(-1).split(chunk), head.view(-1).split(chunk), strict=True):
            if not torch.equal(left, right):
                raise ValueError("The declared tied embedding and output weights disagree.")
    details = {}
    bad = 0
    for name, _ in reference.named_parameters():
        tensor = weights[name]
        nonfinite = zeros = 0
        for part in tensor.view(-1).split(chunk):
            nonfinite += part.numel() - int(torch.isfinite(part).sum())
            zeros += int((part == 0).sum())
        details[name] = {"parameters": tensor.numel(), "nonfinite": nonfinite, "zeros": zeros}
        bad += nonfinite
    return {"scope": "checkpoint values", "unique_parameters": sum(r["parameters"] for r in details.values()),
            "nonfinite": bad, "weights": details}


def topology(size: ModelSize, *, tp: int, pp: int, shard: int, gpu_gib: int | None = None) -> dict:
    """Estimate ideal state across the heaviest pipeline stage, not actual peak VRAM."""
    config = trillion_config()
    if min(tp, pp, shard) < 1 or (gpu_gib is not None and gpu_gib < 1):
        raise ValueError("Parallelism degrees and GPU memory must be positive.")
    for name, dim in (
        ("query heads", config.n_heads), ("key/value heads", config.n_kv_heads),
        ("hidden width", config.n_embed), ("vocabulary", config.vocab_size),
        ("SwiGLU width", size.ffn_width),
    ):
        if dim % tp:
            raise ValueError(f"Tensor parallel degree {tp} must evenly divide {name} ({dim}).")
    if size.blocks % pp:
        raise ValueError(f"Pipeline parallel degree {pp} must evenly divide {size.blocks} layers.")
    layers = size.blocks // pp
    stage_params = [layers * size.block] * pp
    stage_params[0] += size.embedding
    stage_params[-1] += size.final_norm
    # If the input and output are on different stages, both need an embedding copy.
    # A runtime must synchronize them; the logical model still counts this tensor once.
    if pp > 1:
        stage_params[-1] += size.embedding
    divisor = tp * shard
    state_bytes = 16 * max(stage_params)  # FP32 parameter, gradient, two AdamW moments.
    per_rank = (state_bytes + divisor - 1) // divisor
    if gpu_gib is None:
        result = "not_checked"
    elif per_rank >= gpu_gib * 2**30:
        result = "rejected_by_ideal_state_floor"
    else:
        result = "peak_memory_not_validated"
    return {
        "tensor_parallel": tp,
        "pipeline_parallel": pp,
        "fully_sharded_data_parallel": shard,
        "world_size": tp * pp * shard,
        "layers_per_stage": layers,
        "max_stage_parameter_copies": max(stage_params),
        "aggregate_pipeline_parameter_copies": sum(stage_params),
        "ideal_fp32_adamw_state_per_gpu_bytes": per_rank,
        "ideal_fp32_adamw_state_per_gpu_gib": round(per_rank / 2**30, 3),
        "gpu_memory_gib": gpu_gib,
        "capacity_status": result,
    }


def describe(size: ModelSize | None = None) -> dict:
    size = verify_size() if size is None else size
    return {
        "variant": "medha-research-1t-dense-scratch",
        "config": asdict(trillion_config()),
        "parameter_count": size.unique_parameters,
        "bf16_weights_only_bytes": 2 * size.unique_parameters,
        "status": "architecture_and_capacity_estimate_only_no_trained_weights",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp", type=int, help="Tensor parallel degree for the planning estimate")
    parser.add_argument("--pp", type=int, help="Pipeline parallel degree for the planning estimate")
    parser.add_argument("--shard", type=int, help="Fully sharded data-parallel degree")
    parser.add_argument("--gpu-gib", type=int, help="Per-GPU memory capacity for a necessary-condition check")
    parser.add_argument("--audit-layers", action="store_true", help="Inspect every block on the metadata device")
    parser.add_argument("--check-weights", type=Path, help="Read every weight from a native dense 1T checkpoint")
    args = parser.parse_args()
    size = verify_size()
    report = describe(size)
    if args.audit_layers:
        report["audit"] = audit_layers()
    if args.check_weights:
        report["weight_audit"] = audit_checkpoint(args.check_weights)
        report["status"] = "checkpoint_inspected_capability_unmeasured"
    if any(arg is not None for arg in (args.tp, args.pp, args.shard, args.gpu_gib)):
        if None in (args.tp, args.pp, args.shard):
            parser.error("--tp, --pp and --shard must be supplied together.")
        try:
            report["topology"] = topology(size, tp=args.tp, pp=args.pp, shard=args.shard, gpu_gib=args.gpu_gib)
        except ValueError as exc:
            parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if report.get("weight_audit", {}).get("nonfinite", 0):
        return 2
    return 2 if report.get("topology", {}).get("capacity_status") == "rejected_by_ideal_state_floor" else 0


if __name__ == "__main__":
    raise SystemExit(main())
