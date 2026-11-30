"""Construct Medha for fully sharded data parallel training from scratch."""
from __future__ import annotations

import hashlib
import math

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard

from .model import MedhaTransformer, ModelConfig


def validate_parameter_coverage(model: MedhaTransformer, expected_parameters: int) -> int:
    """Check logical dense coverage without gathering any parameter or gradient."""
    if model.config.tie_embeddings and model.lm_head.weight is not model.token_embedding.weight:
        raise ValueError("The input embedding and output head lost their shared parameter.")
    count = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            raise ValueError(f"The optimizer would omit frozen parameter {name}.")
        if not isinstance(parameter, DTensor) or parameter.placements != (Shard(0),):
            raise ValueError(f"Parameter {name} must be sharded along its first dimension.")
        if parameter.to_local().is_meta:
            raise ValueError(f"Parameter {name} has no local storage.")
        count += parameter.numel()
    if count != expected_parameters:
        raise ValueError(f"Expected {expected_parameters} unique trainable values, found {count}.")
    return count


@torch.no_grad()
def _initialize_local_shards(model: MedhaTransformer, seed: int, rank: int) -> None:
    """Draw a distinct reproducible stream per parameter and rank on a fixed mesh."""
    residual_std = 0.02 / math.sqrt(2 * model.config.n_layers)
    for name, parameter in model.named_parameters():
        local = parameter.to_local()
        if local.ndim == 1:  # All vector parameters in Medha are RMSNorm scales.
            local.fill_(1.0)
            continue
        # Independent streams avoid identical weights on ranks, including projections
        # of equal size. Restore from a distributed checkpoint to retain exact draws.
        key = hashlib.sha256(f"{seed}/{rank}/{name}".encode("ascii")).digest()
        generator = torch.Generator(device=local.device)
        generator.manual_seed(int.from_bytes(key[:8], "big"))
        std = residual_std if name.endswith(("attention.out_proj.weight", "feed_forward.down_proj.weight")) else 0.02
        local.normal_(std=std, generator=generator)


def build_sharded_model(config: ModelConfig, mesh: DeviceMesh, *, seed: int,
                        mixed_precision: bool = True) -> MedhaTransformer:
    """Prepare FP32 master shards, optionally using BF16 for model computation.

    Call after the process group and current accelerator have been configured.
    FSDP allocates each local shard after attaching placements to a meta model.
    Per-projection groups bound the size of individual parameter all-gathers.
    The shared embedding and head belong to one group at the root.
    """
    if mesh.ndim != 1 or mesh.size() < 2:
        raise ValueError("Fully sharded training requires a one-dimensional mesh with at least two ranks.")
    if mesh.device_type not in {"cpu", "cuda"}:
        raise ValueError("Medha supports CPU or CUDA training meshes.")
    device = (torch.device("cuda", torch.cuda.current_device())
              if mesh.device_type == "cuda" else torch.device("cpu"))
    with torch.device("meta"):
        model = MedhaTransformer(config).float()
    expected = sum(parameter.numel() for parameter in model.parameters())
    precision = (MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
                 if mixed_precision else MixedPrecisionPolicy())
    for block in model.blocks:
        for projection in block.modules():
            if isinstance(projection, nn.Linear):
                fully_shard(projection, mesh=mesh, mp_policy=precision, reshard_after_forward=True)
        # The block owns its two normalization scales. Projection groups already
        # own their matrices and cannot be claimed again by an enclosing group.
        fully_shard(block, mesh=mesh, mp_policy=precision, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, mp_policy=precision, reshard_after_forward=True)
    model.to_empty(device=device)
    if config.tie_embeddings:
        model.lm_head.weight = model.token_embedding.weight
    validate_parameter_coverage(model, expected)
    _initialize_local_shards(model, seed, mesh.get_local_rank())
    # Medha computes its rotary frequencies from positions in forward; there are
    # no persistent RoPE tables that require restoration after meta construction.
    model.gradient_checkpointing = True
    return model
