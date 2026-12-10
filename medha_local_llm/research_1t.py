"""Verify Medha's dense 1T architecture and estimate sharded state without allocating weights."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import torch

try:
    from .model import MedhaTransformer, ModelConfig
except ImportError:  # Support unittest discovery from the model folder.
    from model import MedhaTransformer, ModelConfig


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


def trainer_state_floor(size: ModelSize, *, tp: int, pp: int, shard: int) -> int:
    """Minimum bytes on the heaviest trainer rank before activation and communication costs."""
    norms = 2 * trillion_config().n_embed
    per_block = (size.block - norms) // tp + norms
    # The trainer shards projections over TP but replicates normalization and
    # vocabulary weights on that axis, including the embedding at the last stage.
    largest_stage = per_block * (size.blocks // pp) + size.embedding + size.final_norm
    return (16 * largest_stage + shard - 1) // shard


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
    trainer_bytes = trainer_state_floor(size, tp=tp, pp=pp, shard=shard)
    if gpu_gib is None:
        result = "not_checked"
    elif per_rank >= gpu_gib * 2**30:
        result = "rejected_by_ideal_state_floor"
    elif trainer_bytes >= gpu_gib * 2**30:
        result = "rejected_by_trainer_state_floor"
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
        "trainer_fp32_adamw_state_floor_per_gpu_bytes": trainer_bytes,
        "trainer_fp32_adamw_state_floor_per_gpu_gib": round(trainer_bytes / 2**30, 3),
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
    args = parser.parse_args()
    size = verify_size()
    report = describe(size)
    if any(arg is not None for arg in (args.tp, args.pp, args.shard, args.gpu_gib)):
        if None in (args.tp, args.pp, args.shard):
            parser.error("--tp, --pp and --shard must be supplied together.")
        try:
            report["topology"] = topology(size, tp=args.tp, pp=args.pp, shard=args.shard, gpu_gib=args.gpu_gib)
        except ValueError as exc:
            parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 2 if report.get("topology", {}).get("capacity_status", "").startswith("rejected_by_") else 0


if __name__ == "__main__":
    raise SystemExit(main())
