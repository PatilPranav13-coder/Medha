"""Small decoder-only Transformer used for Medha's from-scratch research track.

The model stays deliberately separate from the launch brain. Its architecture is
useful for learning and experiments, while the production adapter can point at a
locally served open-weights instruct model.
"""
from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

try:  # Support both package use and the documented local unittest discovery command.
    from .tokenizer import ByteBPETokenizer
except ImportError:  # pragma: no cover - exercised only when run from this folder.
    from tokenizer import ByteBPETokenizer

CHECKPOINT_VERSION = 2
KVCache: TypeAlias = tuple[tuple[Tensor, Tensor], ...]


def _past_length(pair: tuple[Tensor, Tensor] | None, position: int | None) -> int:
    if position is None:
        return 0 if pair is None else pair[0].shape[-2]
    # An offset without actual keys shifts the causal mask into the future.
    if pair is None or type(position) is not int or position < 0:
        raise ValueError("cache_position requires a KV cache and a nonnegative integer offset.")
    return position


def kv_cache_nbytes(cache: KVCache) -> int:
    """Return retained K/V storage bytes (not temporary attention workspace)."""
    return sum(tensor.numel() * tensor.element_size() for layer in cache for tensor in layer)


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 128
    n_embed: int = 192
    n_heads: int = 6
    n_kv_heads: int = 2
    n_layers: int = 6
    dropout: float = 0.1
    rotary_base: float = 10_000.0
    rms_norm_eps: float = 1e-5
    tie_embeddings: bool = True
    ffn_width: int | None = None
    qkv_bias: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.block_size <= 0 or self.n_layers <= 0:
            raise ValueError("vocab_size, block_size, and n_layers must be positive.")
        if self.n_embed <= 0 or self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("Embedding and attention dimensions must be positive.")
        if self.ffn_width is not None and (type(self.ffn_width) is not int or self.ffn_width < 1):
            raise ValueError("Expected positive integer feed-forward width.")
        if type(self.qkv_bias) is not bool:
            raise ValueError("qkv_bias must be a boolean.")
        if self.n_embed % self.n_heads:
            raise ValueError("n_embed must be divisible by n_heads.")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads.")
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1).")
        if not all(math.isfinite(v) and v > 0 for v in (self.rotary_base, self.rms_norm_eps)):
            raise ValueError("rotary_base and rms_norm_eps must be positive.")

    @property
    def head_dim(self) -> int:
        return self.n_embed // self.n_heads


class RMSNorm(nn.Module):
    """Normalize by root mean square while keeping a learned scale only."""

    def __init__(self, width: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        scale = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale.to(dtype=x.dtype) * self.weight


def _rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rope(q: Tensor, k: Tensor, positions: Tensor, base: float) -> tuple[Tensor, Tensor]:
    """Apply rotary positions to query and key tensors, including cached steps."""
    head_dim = q.shape[-1]
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=q.device).float() / head_dim))
    angles = torch.outer(positions.float(), inv_freq)
    angles = torch.cat((angles, angles), dim=-1)[None, None, :, :]
    cos = angles.cos().to(dtype=q.dtype)
    sin = angles.sin().to(dtype=q.dtype)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class GroupedQueryAttention(nn.Module):
    """Use fewer key/value heads than query heads to reduce attention state."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.rotary_base = config.rotary_base
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.n_embed, self.n_heads * self.head_dim, bias=config.qkv_bias)
        self.k_proj = nn.Linear(config.n_embed, self.n_kv_heads * self.head_dim, bias=config.qkv_bias)
        self.v_proj = nn.Linear(config.n_embed, self.n_kv_heads * self.head_dim, bias=config.qkv_bias)
        self.out_proj = nn.Linear(config.n_embed, config.n_embed, bias=False)

    def forward(
        self,
        x: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
        cache_position: int | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        batch, query_len, _ = x.shape
        q = self.q_proj(x).view(batch, query_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, query_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, query_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = _past_length(past_key_value, cache_position)
        positions = torch.arange(past_len, past_len + query_len, device=x.device)
        q, k = _apply_rope(q, k, positions, self.rotary_base)
        if past_key_value is not None and (past_key_value[0].dtype != k.dtype or past_key_value[1].dtype != v.dtype):
            raise ValueError("KV cache precision must match the attention projections.")
        if past_key_value is not None and cache_position is not None:
            end = cache_position + query_len
            if end > past_key_value[0].shape[-2]:
                raise ValueError("Static KV cache capacity exceeded.")
            past_key_value[0][..., cache_position:end, :].copy_(k)
            past_key_value[1][..., cache_position:end, :].copy_(v)
            k = past_key_value[0][..., :end, :]
            v = past_key_value[1][..., :end, :]
        elif past_key_value is not None:
            k = torch.cat((past_key_value[0], k), dim=-2)
            v = torch.cat((past_key_value[1], v), dim=-2)
        present = (past_key_value if cache_position is not None and past_key_value is not None
                   else (k, v)) if use_cache else None

        group_size = self.n_heads // self.n_kv_heads
        dropout = self.dropout if self.training else 0.0
        if past_len == 0:
            # Newer PyTorch SDPA kernels can consume grouped KV heads directly,
            # avoiding a temporary n_heads-sized copy during prefill.
            try:
                attended = F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, dropout_p=dropout, enable_gqa=group_size != 1
                )
            except TypeError:  # PyTorch versions before enable_gqa support.
                if group_size != 1:
                    k = k.repeat_interleave(group_size, dim=1)
                    v = v.repeat_interleave(group_size, dim=1)
                attended = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
        else:
            # Cached decoding uses an offset query window, not a top-left causal mask.
            key_positions = torch.arange(k.shape[-2], device=x.device)
            query_positions = past_len + torch.arange(query_len, device=x.device)
            causal = key_positions[None, :] <= query_positions[:, None]
            try:
                attended = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=causal, dropout_p=dropout, enable_gqa=group_size != 1
                )
            except TypeError:  # Compatibility with older PyTorch releases.
                if group_size != 1:
                    k = k.repeat_interleave(group_size, dim=1)
                    v = v.repeat_interleave(group_size, dim=1)
                attended = F.scaled_dot_product_attention(q, k, v, attn_mask=causal, dropout_p=dropout)
        attended = attended.transpose(1, 2).contiguous().view(batch, query_len, -1)
        return self.out_proj(attended), present


class SwiGLU(nn.Module):
    """Position-wise gated feed-forward block used by current decoder models."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.ffn_width or int((8 * config.n_embed / 3 + 63) // 64 * 64)
        self.gate_proj = nn.Linear(config.n_embed, hidden, bias=False)
        self.up_proj = nn.Linear(config.n_embed, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, config.n_embed, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.n_embed, config.rms_norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.feed_forward_norm = RMSNorm(config.n_embed, config.rms_norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(
        self,
        x: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
        cache_position: int | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        attended, present = self.attention(
            self.attention_norm(x), past_key_value, use_cache, cache_position
        )
        x = x + attended
        return x + self.feed_forward(self.feed_forward_norm(x)), present


class MedhaTransformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embed)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.n_embed, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _validate_cache(self, cache: KVCache, tokens: Tensor, position: int | None = None) -> int:
        """Check every layer before the first in-place write, including prefix reuse."""
        if len(cache) != len(self.blocks):
            raise ValueError("Expected one KV cache pair per layer.")
        length = None
        dtype = None
        for pair in cache:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("Expected a KV cache pair.")
            for value in pair:
                if not isinstance(value, Tensor) or value.ndim != 4 or not value.is_floating_point():
                    raise ValueError("Expected a floating point KV cache with four dimensions.")
                if length is None:
                    length, dtype = value.shape[2], value.dtype
                expected = (tokens.shape[0], self.config.n_kv_heads, length, self.config.head_dim)
                if value.shape != expected or value.device != tokens.device or value.dtype != dtype:
                    raise ValueError("KV cache dimensions, device or precision do not match.")
        past = _past_length(cache[0], position)
        if position is not None and past + tokens.shape[1] > length:
            raise ValueError("Static KV cache capacity exceeded.")
        return past

    def forward(
        self,
        tokens: Tensor,
        targets: Tensor | None = None,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
        cache_position: int | None = None,
        *,
        last_logit_only: bool = False,
    ) -> tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, KVCache]:
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("tokens must have shape [batch, non-empty sequence].")
        if last_logit_only and targets is not None:
            raise ValueError("Full logits are required with training targets.")
        if targets is not None and (targets.shape != tokens.shape or targets.dtype != torch.long):
            raise ValueError("Training targets must be int64 with the same shape as tokens.")
        past_len = (
            _past_length(None, cache_position) if past_key_values is None
            else self._validate_cache(past_key_values, tokens, cache_position)
        )
        if past_len + tokens.shape[1] > self.config.block_size:
            raise ValueError(f"Context exceeds the configured {self.config.block_size}-token window.")

        hidden = self.token_embedding(tokens)
        presents: list[tuple[Tensor, Tensor]] = []
        for index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[index]
            if self.training and self.gradient_checkpointing and past is None and not use_cache:
                hidden, present = checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden, present = block(hidden, past, use_cache, cache_position)
            if present is not None:
                presents.append(present)
        # Prefill only needs the final prediction. A 4096 x 151936 float32
        # logits tensor alone would otherwise consume over 2 GiB per prompt.
        logits = self.lm_head(self.norm(hidden[:, -1:] if last_logit_only else hidden))
        loss = None
        if targets is not None:
            # A fully masked microbatch contributes no loss or gradients. The
            # default mean otherwise divides by zero and poisons accumulation.
            flat = logits.reshape(-1, logits.size(-1))
            if flat.dtype in (torch.float16, torch.bfloat16):
                flat = flat.float()
            total = F.cross_entropy(flat, targets.reshape(-1), ignore_index=-100, reduction="sum")
            loss = total / targets.ne(-100).sum().clamp_min(1)
        if use_cache:
            return logits, loss, tuple(presents)
        return logits, loss

    @staticmethod
    def _filter_logits(logits: Tensor, top_k: int, top_p: float) -> Tensor:
        if top_k > 0 and top_k < logits.shape[-1]:
            cutoff = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
            logits = logits.masked_fill(logits < cutoff, float("-inf"))
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            probabilities = F.softmax(sorted_logits, dim=-1)
            cumulative = probabilities.cumsum(dim=-1)
            # Keep the smallest prefix whose mass reaches top_p, including the
            # crossing token. Subtracting its mass already shifts the boundary;
            # shifting the mask again would keep an extra, out-of-nucleus token.
            remove = cumulative - probabilities >= top_p
            remove[..., 0] = False
            mask = torch.zeros_like(remove).scatter(-1, sorted_indices, remove)
            logits = logits.masked_fill(mask, float("-inf"))
        return logits

    @torch.inference_mode()
    def generate(
        self,
        tokens: Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        cancelled: Callable[[], bool] | None = None,
        cache_dtype: torch.dtype | None = None,
        prefix_key_values: KVCache | None = None,
        prefix_length: int = 0,
    ) -> Tensor:
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("tokens must have shape [batch, non-empty sequence].")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive.")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in the interval (0, 1].")
        if max_new_tokens == 0:
            return tokens

        original_mode = self.training
        self.eval()
        output = tokens
        try:
            context = tokens[:, -self.config.block_size:]
            # The KV cache cannot grow past the training context window.
            max_new_tokens = min(max_new_tokens, self.config.block_size - context.shape[1])
            if max_new_tokens == 0:
                return tokens
            if prefix_key_values is not None:
                if not use_cache or cache_dtype is not None:
                    raise ValueError("Prefix KV reuse requires the default-precision cache path.")
                if type(prefix_length) is not int or not 0 < prefix_length < context.shape[1]:
                    raise ValueError("prefix_length must be inside the prompt.")
                if self._validate_cache(prefix_key_values, context) != prefix_length:
                    raise ValueError("Prefix KV cache length does not match prefix_length.")
                cache = tuple(
                    (
                        torch.empty((key.shape[0], key.shape[1], self.config.block_size, key.shape[3]),
                                    dtype=key.dtype, device=key.device),
                        torch.empty((value.shape[0], value.shape[1], self.config.block_size, value.shape[3]),
                                    dtype=value.dtype, device=value.device),
                    )
                    for key, value in prefix_key_values
                )
                for (key_buffer, value_buffer), (key, value) in zip(cache, prefix_key_values):
                    key_buffer[..., :prefix_length, :].copy_(key)
                    value_buffer[..., :prefix_length, :].copy_(value)
                logits, _, cache = self(
                    context[:, prefix_length:], past_key_values=cache, use_cache=True,
                    cache_position=prefix_length, last_logit_only=True,
                )
            else:
                result = self(context, use_cache=use_cache, last_logit_only=True)
                logits, _, cache = result if use_cache else (*result, None)
            static_cache = bool(use_cache and cache_dtype is None)
            cache_position = context.shape[1]
            if use_cache and cache_dtype is not None:
                compute_dtype = cache[0][0].dtype  # autocast may differ from the embedding precision
                if cache_dtype not in {torch.float16, torch.bfloat16, torch.float32}:
                    raise ValueError("cache_dtype must be float16, bfloat16, float32, or None.")
                # Keep model weights and logits at their native precision. Only the
                # retained K/V tensors are stored in the requested cache precision.
                cache = tuple((key.to(dtype=cache_dtype), value.to(dtype=cache_dtype))
                              for key, value in cache)
            elif static_cache and prefix_key_values is None:
                # Allocate each layer's cache once at the context-window capacity.
                # Decode writes new K/V rows in-place instead of torch.cat copying
                # the entire history on every generated token.
                cache = tuple(
                    (
                        torch.empty((key.shape[0], key.shape[1], self.config.block_size, key.shape[3]),
                                    dtype=key.dtype, device=key.device),
                        torch.empty((value.shape[0], value.shape[1], self.config.block_size, value.shape[3]),
                                    dtype=value.dtype, device=value.device),
                    )
                    for key, value in cache
                )
                for (key_buffer, value_buffer), (key, value) in zip(cache, result[2]):
                    key_buffer[..., :cache_position, :].copy_(key)
                    value_buffer[..., :cache_position, :].copy_(value)
            finished = torch.zeros(tokens.shape[0], dtype=torch.bool, device=tokens.device)

            for step in range(max_new_tokens):
                if cancelled and cancelled():
                    break
                next_logits = logits[:, -1, :].float() / temperature
                if top_k == 1:
                    # A tied maximum must not consume random state or sample
                    # an arbitrary number of equally scored candidates.
                    next_token = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    next_logits = self._filter_logits(next_logits, top_k, top_p)
                    next_token = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
                if eos_token_id is not None:
                    next_token = torch.where(finished[:, None], eos_token_id, next_token)
                    finished |= next_token[:, 0].eq(eos_token_id)
                output = torch.cat((output, next_token), dim=1)
                if eos_token_id is not None and bool(finished.all()):
                    break
                if step + 1 < max_new_tokens:
                    if use_cache:
                        # Attention consumes cache tensors in its projection dtype.
                        # Cast only the tensors used for this step; retain compressed
                        # tensors in the cache between decoding steps.
                        compute_cache = cache
                        if cache_dtype is not None:
                            compute_cache = tuple((key.to(dtype=compute_dtype), value.to(dtype=compute_dtype))
                                                   for key, value in cache)
                        if static_cache:
                            logits, _, cache = self(
                                next_token, past_key_values=cache, use_cache=True,
                                cache_position=cache_position,
                            )
                            cache_position += 1
                        else:
                            logits, _, cache = self(next_token, past_key_values=compute_cache, use_cache=True)
                        if cache_dtype is not None:
                            cache = tuple((key.to(dtype=cache_dtype), value.to(dtype=cache_dtype))
                                          for key, value in cache)
                    else:
                        context = output[:, -self.config.block_size:]
                        logits, _ = self(context, last_logit_only=True)
        finally:
            self.train(original_mode)
        return output


def save_checkpoint(
    path: Path,
    model: MedhaTransformer,
    tokenizer: ByteBPETokenizer,
    *,
    training_state: dict | None = None,
) -> None:
    """Write a versioned, tensor-and-primitive-only checkpoint atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "config": asdict(model.config),
        "tokenizer": tokenizer.state(),
        "model": model.state_dict(),
    }
    if training_state is not None:
        payload["training"] = training_state
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path: Path, device: torch.device | str) -> tuple[MedhaTransformer, ByteBPETokenizer]:
    """Load only safe checkpoint primitives and tensors; reject unknown versions."""
    state = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(state, dict) or state.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(f"Expected checkpoint version {CHECKPOINT_VERSION}.")
    if not isinstance(state.get("config"), dict) or not isinstance(state.get("model"), dict):
        raise ValueError("Checkpoint is missing model configuration or weights.")
    config = ModelConfig(**state["config"])
    model = MedhaTransformer(config).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    tokenizer = ByteBPETokenizer.from_state(state.get("tokenizer", {}))
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match the model configuration.")
    return model, tokenizer
