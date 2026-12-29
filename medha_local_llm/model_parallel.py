"""Native Medha decoder stages and tensor-parallel projection layouts."""
from __future__ import annotations

import hashlib
import math

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from medha_local_llm.model import ModelConfig, RMSNorm, RotaryCache, TransformerBlock, _document_masks


def partition(config: ModelConfig, tensor_ranks: int, stages: int) -> int:
    """Validate the decomposition and return the number of layers per stage."""
    if stages < 1 or config.n_layers % stages:
        raise ValueError("The number of stages must evenly divide the decoder layers.")
    hidden = int((8 * config.n_embed / 3 + 63) // 64 * 64)
    if tensor_ranks < 1 or any(size % tensor_ranks for size in (config.n_heads, config.n_kv_heads, hidden)):
        raise ValueError("Tensor ranks must evenly divide both head counts and the SwiGLU width.")
    if tensor_ranks > 1 and config.dropout:
        raise ValueError("Tensor parallelism requires zero dropout until replicated masks are synchronized.")
    return config.n_layers // stages


class DecoderStage(nn.Module):
    """Keep only this stage's layers, using their native checkpoint names."""

    def __init__(self, config: ModelConfig, stage: int, stages: int, tensor_ranks: int = 1) -> None:
        super().__init__()
        if not 0 <= stage < stages:
            raise ValueError("Stage index is outside the pipeline.")
        local_layers = partition(config, tensor_ranks, stages)
        self.config = config
        self.first = stage == 0
        self.last = stage == stages - 1
        self.gradient_checkpointing = False
        if self.first:
            self.token_embedding = nn.Embedding(config.vocab_size, config.n_embed)
        # Derived RoPE tables belong to the stage, independent of shard layout.
        self.rotary_cache = RotaryCache(config)
        self.blocks = nn.ModuleDict({
            str(stage * local_layers + offset): TransformerBlock(config, self.rotary_cache)
            for offset in range(local_layers)
        })
        if self.last:
            self.norm = RMSNorm(config.n_embed, config.rms_norm_eps)
            self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias=False)
            if self.first and config.tie_embeddings:
                self.lm_head.weight = self.token_embedding.weight

    def shard_projections(self, mesh: DeviceMesh) -> None:
        size = mesh.size()
        partition(self.config, size, 1)
        if size == 1:
            return
        for block in self.blocks.values():
            parallelize_module(block, mesh, {
                "attention.q_proj": ColwiseParallel(),
                "attention.k_proj": ColwiseParallel(),
                "attention.v_proj": ColwiseParallel(),
                "attention.out_proj": RowwiseParallel(),
                "feed_forward.gate_proj": ColwiseParallel(),
                "feed_forward.up_proj": ColwiseParallel(),
                "feed_forward.down_proj": RowwiseParallel(),
            }, src_data_rank=None)
            block.attention.n_heads //= size
            block.attention.n_kv_heads //= size

    def initialize(self, seed: int) -> None:
        """Initialize only materialized shards, with identical copies of replicated weights."""
        norms = {id(module.weight) for module in self.modules() if isinstance(module, RMSNorm)}
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if id(parameter) in norms:
                    parameter.fill_(1)
                    continue
                key = "token_embedding.weight" if self.config.tie_embeddings and name == "lm_head.weight" else name
                shard_index: int | tuple[int, ...] = 0
                local = parameter
                if isinstance(parameter, DTensor):
                    ranks = tuple(
                        rank for rank, placement in zip(parameter.device_mesh.get_coordinate(), parameter.placements)
                        if not placement.is_replicate()
                    )
                    shard_index = ranks[0] if len(ranks) == 1 else ranks
                    local = parameter.to_local()
                digest = hashlib.sha256(f"{seed}/{key}/{shard_index}".encode()).digest()
                generator = torch.Generator(device=local.device).manual_seed(int.from_bytes(digest[:8], "little"))
                residual = name.endswith(("attention.out_proj.weight", "feed_forward.down_proj.weight"))
                local.normal_(0, residual_std if residual else 0.02, generator=generator)

    def forward(self, value: Tensor, *, document_ids: Tensor | None = None) -> Tensor:
        attention_mask = None
        if document_ids is not None:
            # Later stages receive activations. Only batch, time and device
            # are needed to validate the identical integer IDs on each rank.
            positions = value if self.first else value[..., 0]
            attention_mask, _ = _document_masks(positions, document_ids, predicting=False)
        hidden = self.token_embedding(value) if self.first else value
        for block in self.blocks.values():
            if self.training and self.gradient_checkpointing:
                hidden, _ = checkpoint(block, hidden, attention_mask=attention_mask, use_reentrant=False)
            else:
                hidden, _ = block(hidden, attention_mask=attention_mask)
        return self.lm_head(self.norm(hidden)) if self.last else hidden

    def sum_tied_gradients(self, pipeline_group: dist.ProcessGroup) -> None:
        """Sum the two contributions to the same logical embedding before the optimizer step."""
        size = dist.get_world_size(pipeline_group)
        if size == 1 or not self.config.tie_embeddings or not (self.first or self.last):
            return
        parameter = self.token_embedding.weight if self.first else self.lm_head.weight
        gradient = parameter.grad
        if gradient is None:
            raise RuntimeError("Expected both embedding contributions after pipeline backward.")
        if isinstance(gradient, DTensor):
            gradient = gradient.to_local()
        peer = dist.get_global_rank(pipeline_group, size - 1 if self.first else 0)
        other = torch.empty_like(gradient)
        ops = [
            dist.P2POp(dist.isend, gradient, peer, pipeline_group),
            dist.P2POp(dist.irecv, other, peer, pipeline_group),
        ]
        for work in dist.batch_isend_irecv(ops):
            work.wait()
        gradient.add_(other)


def build_stage(
    config: ModelConfig, mesh: DeviceMesh, device: torch.device, seed: int, *, bf16: bool = False,
) -> DecoderStage:
    stage_index = mesh.get_coordinate()[0]
    with torch.device("meta"):
        stage = DecoderStage(config, stage_index, mesh.size(0), mesh["tp"].size())
        stage.shard_projections(mesh["tp"])
        if "dp" in mesh.mesh_dim_names:
            policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16 if bf16 else None, reduce_dtype=torch.float32)
            for block in stage.blocks.values():
                fully_shard(block, mesh=mesh["dp"], mp_policy=policy, reshard_after_forward=True)
            fully_shard(stage, mesh=mesh["dp"], mp_policy=policy, reshard_after_forward=True)
    # Keep DTensor and tied-parameter identities through materialization.
    previous = torch.__future__.get_swap_module_params_on_conversion()
    torch.__future__.set_swap_module_params_on_conversion(True)
    try:
        stage.to_empty(device=device)
    finally:
        torch.__future__.set_swap_module_params_on_conversion(previous)
    if stage.first and stage.last and config.tie_embeddings and stage.lm_head.weight is not stage.token_embedding.weight:
        raise RuntimeError("Materialization broke the Medha embedding tie.")
    stage.initialize(seed)
    return stage


def language_model_loss(logits: Tensor, targets: Tensor, *, scale: Tensor | float) -> Tensor:
    """Normalize once across all microbatches and replicas, including uneven packs."""
    return F.cross_entropy(
        logits.flatten(0, 1).float(), targets.flatten(), ignore_index=-100, reduction="sum",
    ) * scale


class _PipelineModule(nn.Module):
    """Keep FSDP2 inside the schedule and accept per-microbatch document metadata."""

    def __init__(self, stage: DecoderStage) -> None:
        super().__init__()
        self.stage = stage

    def forward(self, value: Tensor, *, document_ids: Tensor) -> Tensor:
        return self.stage(value, document_ids=document_ids)


def training_schedule(
    stage: DecoderStage, pipeline_group: dist.ProcessGroup, device: torch.device, chunks: int,
    *, training: bool = True,
) -> ScheduleGPipe:
    """Build a GPipe schedule. Supply equal-size microbatches at every step."""
    if chunks < 1:
        raise ValueError("A pipeline needs at least one microbatch.")
    # Retain FSDP2's default per-microbatch reduce-scatter. The pipeline
    # scheduler otherwise accumulates full unsharded gradients on the stage.
    pipeline = PipelineStage(_PipelineModule(stage), dist.get_rank(pipeline_group), dist.get_world_size(pipeline_group),
                             device, group=pipeline_group)
    return ScheduleGPipe(pipeline, n_microbatches=chunks,
                         loss_fn=language_model_loss if training else None, scale_grads=False)


def clip_stage_gradients(stage: DecoderStage, mesh: DeviceMesh, device: torch.device) -> Tensor:
    """Count each logical gradient element once across PP, DP and TP."""
    squared = torch.zeros((), device=device)
    gradients = []
    tensor_rank = mesh["tp"].get_local_rank()
    for name, parameter in stage.named_parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        includes_tp = False
        unique_shard = True
        if isinstance(gradient, DTensor):
            grad_mesh = gradient.device_mesh
            includes_tp = "tp" in (grad_mesh.mesh_dim_names or ())
            # FSDP over a TP column may use an interleaved shard placement.
            # Only replicated placements have duplicate gradient elements.
            unique_shard = all(
                not placement.is_replicate() or rank == 0
                for rank, placement in zip(grad_mesh.get_coordinate(), gradient.placements)
            )
            gradient = gradient.to_local()
        gradients.append(gradient)
        tied_copy = stage.config.tie_embeddings and name == "lm_head.weight" and not stage.first
        if unique_shard and (includes_tp or tensor_rank == 0) and not tied_copy:
            squared += torch.linalg.vector_norm(gradient, dtype=torch.float32).square()
    dist.all_reduce(squared)
    norm = squared.sqrt()
    if not torch.isfinite(norm).item():
        raise ValueError("The global gradient norm is not finite.")
    scale = (1 / (norm + 1e-6)).clamp(max=1)
    for gradient in gradients:
        gradient.mul_(scale)
    return norm
