"""Small decoder-only Transformer used for Nivaru's from-scratch research track.

The model stays deliberately separate from the launch brain. Its architecture is
useful for learning and experiments, while the production adapter can point at a
locally served open-weights instruct model.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

try:  # Support both package use and the documented local unittest discovery command.
    from .tokenizer import ByteBPETokenizer
    from .word_pointer import VERSION as POINTER_VERSION, WordPointer
    from .span_pointer import VERSION as SPAN_VERSION, SpanPointer
    from .field_pointer import VERSION as FIELD_VERSION, FieldPointer
    from .cpu_decode import CPUDecoder
except ImportError:  # pragma: no cover - exercised only when run from this folder.
    from tokenizer import ByteBPETokenizer
    from word_pointer import VERSION as POINTER_VERSION, WordPointer
    from span_pointer import VERSION as SPAN_VERSION, SpanPointer
    from field_pointer import VERSION as FIELD_VERSION, FieldPointer
    from cpu_decode import CPUDecoder

CHECKPOINT_VERSION = 2
KVCache: TypeAlias = tuple[tuple[Tensor, Tensor], ...]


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

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or self.block_size <= 0 or self.n_layers <= 0:
            raise ValueError("vocab_size, block_size, and n_layers must be positive.")
        if self.n_embed <= 0 or self.n_heads <= 0 or self.n_kv_heads <= 0:
            raise ValueError("Embedding and attention dimensions must be positive.")
        if self.n_embed % self.n_heads:
            raise ValueError("n_embed must be divisible by n_heads.")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads.")
        if self.head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1).")
        if self.rotary_base <= 0 or self.rms_norm_eps <= 0:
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


class RotaryCache:
    """Keep one lazy pair of RoPE tables shared by all layers of this model."""

    def __init__(self, config: ModelConfig) -> None:
        self.head_dim = config.head_dim
        self.capacity = config.block_size
        self.base = config.rotary_base
        # Derived tensors stay out of checkpoints. A new device or projection
        # precision replaces the old pair instead of growing a cache per dtype.
        self._tables: tuple[Tensor, Tensor] | None = None

    def get(self, q: Tensor, start: int) -> tuple[Tensor, Tensor]:
        end = start + q.shape[-2]
        if start < 0 or end > self.capacity:
            raise ValueError("Rotary positions exceed the configured context.")
        tables = self._tables
        if (tables is None or tables[0].device != q.device or tables[0].dtype != q.dtype
                or tables[0].shape[-2] < end):
            # Geometric growth avoids rebuilding on every decode step. Use
            # ordinary tensors so a generation warmup can precede training.
            size = min(self.capacity, 1 << (end - 1).bit_length())
            with torch.inference_mode(False):
                frequencies = torch.arange(0, self.head_dim, 2, device=q.device, dtype=torch.float32)
                inv_freq = 1.0 / (self.base ** (frequencies / self.head_dim))
                positions = torch.arange(size, device=q.device, dtype=torch.float32)
                angles = torch.outer(positions, inv_freq)
                angles = torch.cat((angles, angles), dim=-1)[None, None, :, :]
                tables = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
            self._tables = tables
        return tables[0][..., start:end, :], tables[1][..., start:end, :]


def _apply_rope(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def grouped_attention(
    q: Tensor, k: Tensor, v: Tensor, past_len: int, dropout: float = 0.0,
    *, attention_mask: Tensor | None = None,
) -> Tensor:
    """Apply causal grouped-query attention for prefill and cached continuation."""
    if k.shape[1] <= 0 or q.shape[1] % k.shape[1]:
        raise ValueError("Query heads must be an integer multiple of key/value heads.")
    if past_len < 0:
        raise ValueError("past_len cannot be negative.")
    group_size = q.shape[1] // k.shape[1]
    if past_len:
        if attention_mask is not None:
            raise ValueError("Packed attention is incompatible with a cached prefix.")
        # Cached queries start after the prefix. A top-left triangle would
        # hide valid keys. Packed masks already include their own causality.
        keys = torch.arange(k.shape[-2], device=q.device)
        queries = past_len + torch.arange(q.shape[-2], device=q.device)
        attention_mask = keys[None, :] <= queries[:, None]
    try:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, is_causal=attention_mask is None,
            dropout_p=dropout, enable_gqa=group_size != 1,
        )
    except TypeError:  # PyTorch versions before enable_gqa support.
        if group_size != 1:
            k = k.repeat_interleave(group_size, dim=1)
            v = v.repeat_interleave(group_size, dim=1)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, is_causal=attention_mask is None, dropout_p=dropout,
        )


class GroupedQueryAttention(nn.Module):
    """Use fewer key/value heads than query heads to reduce attention state."""

    def __init__(self, config: ModelConfig, rotary_cache: RotaryCache | None = None) -> None:
        super().__init__()
        self.rotary_cache = rotary_cache or RotaryCache(config)
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.n_embed, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.n_embed, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.n_embed, self.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.n_embed, config.n_embed, bias=False)

    def forward(
        self,
        x: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
        cache_position: int | None = None,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        batch, query_len, _ = x.shape
        q = self.q_proj(x).view(batch, query_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, query_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, query_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = cache_position if cache_position is not None else (
            0 if past_key_value is None else past_key_value[0].shape[-2]
        )
        q, k = _apply_rope(q, k, *self.rotary_cache.get(q, past_len))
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

        dropout = self.dropout if self.training else 0.0
        attended = grouped_attention(q, k, v, past_len, dropout, attention_mask=attention_mask)
        attended = attended.transpose(1, 2).contiguous().view(batch, query_len, -1)
        return self.out_proj(attended), present


class SwiGLU(nn.Module):
    """Position-wise gated feed-forward block used by current decoder models."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = int((8 * config.n_embed / 3 + 63) // 64 * 64)
        self.gate_proj = nn.Linear(config.n_embed, hidden, bias=False)
        self.up_proj = nn.Linear(config.n_embed, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, config.n_embed, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, rotary_cache: RotaryCache | None = None) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.n_embed, config.rms_norm_eps)
        self.attention = GroupedQueryAttention(config, rotary_cache)
        self.feed_forward_norm = RMSNorm(config.n_embed, config.rms_norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(
        self,
        x: Tensor,
        past_key_value: tuple[Tensor, Tensor] | None = None,
        use_cache: bool = False,
        cache_position: int | None = None,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        attended, present = self.attention(
            self.attention_norm(x), past_key_value, use_cache, cache_position, attention_mask
        )
        x = x + attended
        return x + self.feed_forward(self.feed_forward_norm(x)), present


def _document_masks(tokens: Tensor, document_ids: Tensor, *, predicting: bool) -> tuple[Tensor, Tensor]:
    """Return a causal same-document mask and the within-document target positions."""
    batch, length = tokens.shape
    if (document_ids.shape != (batch, length + int(predicting))
            or document_ids.dtype not in (torch.int32, torch.int64) or document_ids.device != tokens.device):
        raise ValueError("document_ids must be int32/int64 on the token device with one ID per input "
                         "and an extra ID for the final target when training.")
    # Segment by *changes*, so repeated labels in [1, 1, 2, 1] cannot reopen
    # attention to the first document. Compute once and share across layers.
    boundaries = document_ids[:, 1:] != document_ids[:, :-1]
    segments = F.pad(boundaries[:, :length - 1].long(), (1, 0)).cumsum(dim=1)
    same_document = segments[:, None, :, None] == segments[:, None, None, :]
    return same_document.tril_(), ~boundaries


def _training_labels(
    tokens: Tensor, targets: Tensor, loss_mask: Tensor | None, within_document: Tensor | None,
    ignore_index: int, vocab_size: int,
) -> Tensor:
    if (targets.shape != tokens.shape or targets.device != tokens.device
            or targets.dtype not in (torch.int32, torch.int64)):
        raise ValueError("targets must match tokens in shape and device and contain int32/int64 IDs.")
    targets = targets.long()
    selected = targets != ignore_index
    if within_document is not None:
        selected &= within_document
    if loss_mask is not None:
        if (loss_mask.shape != tokens.shape or loss_mask.device != tokens.device
                or loss_mask.is_complex() or not ((loss_mask == 0) | (loss_mask == 1)).all()):
            raise ValueError("loss_mask must match targets in shape and device and contain only zeros and ones.")
        selected &= loss_mask.bool()
    if not selected.any():
        raise ValueError("No targets remain after applying the loss mask and ignored labels.")
    if (selected & ((targets < 0) | (targets >= vocab_size))).any():
        raise ValueError("A selected target ID is outside the vocabulary.")
    return targets.masked_fill(~selected, ignore_index)


class MedhaTransformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.word_pointer: WordPointer | None = None
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embed)
        self.rotary_cache = RotaryCache(config)
        self.blocks = nn.ModuleList(TransformerBlock(config, self.rotary_cache) for _ in range(config.n_layers))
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

    def forward(
        self,
        tokens: Tensor,
        targets: Tensor | None = None,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
        cache_position: int | None = None,
        *,
        supervised_only: bool = False,
        loss_mask: Tensor | None = None,
        ignore_index: int = -100,
        document_ids: Tensor | None = None,
        prior_tokens: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, KVCache]:
        """Predict next tokens, optionally limiting supervision and attention.

        loss_mask selects target positions [batch, time]. A zero, an ignored
        target ID or a document transition excludes that position from loss.
        For packed training pass document_ids for the full [batch, time+1]
        window before shifting. Without targets pass one ID per input token.
        With supervised_only, return [scored positions, vocab] logits in row order.
        """
        if supervised_only:
            if use_cache or past_key_values is not None or cache_position is not None:
                raise ValueError("Supervised projection cannot be used with cached generation.")
            if targets is None or targets.shape != tokens.shape:
                raise ValueError("Supervised projection needs targets matching the input shape.")
        if type(ignore_index) is not int or not -(2**63) <= ignore_index < 2**63:
            raise ValueError("ignore_index must be a signed 64-bit integer.")
        if loss_mask is not None and targets is None:
            raise ValueError("loss_mask requires targets.")
        if tokens.ndim != 2 or not all(tokens.shape):
            raise ValueError("tokens must have shape [batch, non-empty sequence].")
        if past_key_values is not None and len(past_key_values) != len(self.blocks):
            raise ValueError("past_key_values must contain one key/value pair per layer.")
        past_len = cache_position if cache_position is not None else (
            0 if past_key_values is None else past_key_values[0][0].shape[-2]
        )
        if past_len + tokens.shape[1] > self.config.block_size:
            raise ValueError(f"Context exceeds the configured {self.config.block_size}-token window.")

        attention_mask = within_document = None
        if document_ids is not None:
            # Pointer retrieval reads a whole row and does not honor attention boundaries.
            if self.word_pointer is not None and not self.training and targets is None:
                raise ValueError("Word retrieval cannot score packed documents.")
            if past_key_values is not None or cache_position is not None or use_cache:
                raise ValueError("Packed document attention cannot reuse or return a KV cache.")
            attention_mask, within_document = _document_masks(tokens, document_ids, predicting=targets is not None)
        if targets is not None:
            targets = _training_labels(
                tokens, targets, loss_mask, within_document, ignore_index, self.config.vocab_size,
            )
        hidden = self.token_embedding(tokens)
        presents: list[tuple[Tensor, Tensor]] = []
        for index, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[index]
            if self.training and self.gradient_checkpointing and past is None and not use_cache:
                hidden, present = checkpoint(block, hidden, attention_mask=attention_mask, use_reentrant=False)
            else:
                hidden, present = block(hidden, past, use_cache, cache_position, attention_mask)
            if present is not None:
                presents.append(present)
        if supervised_only:
            # Prompt tokens still condition every transformer block. Only skip
            # the final independent vocabulary projection at ignored positions.
            assert targets is not None
            scored = targets.ne(ignore_index)
            targets = targets[scored]
            hidden = hidden[scored]
        logits = self.lm_head(self.norm(hidden))
        # The optional readout is trained separately. The LM objective stays
        # unchanged. A KV cache stores projections, not the original spelling.
        if self.word_pointer is not None and not self.training and targets is None:
            full = tokens
            if past_len:
                if prior_tokens is None or prior_tokens.shape != (tokens.size(0), past_len):
                    raise ValueError("Cached word retrieval requires matching prior_tokens.")
                full = torch.cat((prior_tokens, tokens), dim=1)
            logits = self.word_pointer.mix(logits, full, past_len)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=ignore_index,
            )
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
            cumulative = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            # Keep the smallest prefix whose mass reaches top_p, including the
            # crossing token. Subtracting its mass already shifts the boundary;
            # shifting the mask again would keep an extra, out-of-nucleus token.
            remove = cumulative - F.softmax(sorted_logits, dim=-1) >= top_p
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
        fast_cpu: bool = True,
        *,
        on_token: Callable[[int], None] | None = None,
    ) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] == 0:
            raise ValueError("tokens must have shape [batch, non-empty sequence].")
        if on_token is not None and tokens.size(0) != 1:
            raise ValueError("Token callbacks require a single input sequence.")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative.")
        if temperature <= 0:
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
            # Keep the generic path for prefix sharing, other precisions and older PyTorch.
            decoder = None
            if (fast_cpu and len(self.blocks) == 100 and tokens.device.type == "cpu"
                    and self.token_embedding.weight.dtype == torch.float32
                    and use_cache and cache_dtype is None and prefix_key_values is None
                    and hasattr(F, "rms_norm") and not torch.is_autocast_enabled("cpu")):
                decoder = CPUDecoder(self, tokens.size(0), context.size(1) + max_new_tokens)
                logits = decoder(context)
            elif prefix_key_values is not None:
                if not use_cache or cache_dtype is not None:
                    raise ValueError("Prefix KV reuse requires the default-precision cache path.")
                if prefix_length <= 0 or prefix_length >= context.shape[1]:
                    raise ValueError("prefix_length must be inside the prompt.")
                if len(prefix_key_values) != len(self.blocks) or any(
                    key.shape[-2] != prefix_length or value.shape[-2] != prefix_length
                    for key, value in prefix_key_values
                ):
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
                    cache_position=prefix_length, prior_tokens=context[:, :prefix_length],
                )
            else:
                result = self(context, use_cache=use_cache)
                logits, _, cache = result if use_cache else (*result, None)
            static_cache = bool(use_cache and cache_dtype is None and decoder is None)
            cache_position = context.shape[1]
            if use_cache and cache_dtype is not None:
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
                next_logits = logits[:, -1, :] / temperature
                next_logits = self._filter_logits(next_logits, top_k, top_p)
                next_token = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
                if eos_token_id is not None:
                    next_token = torch.where(finished[:, None], eos_token_id, next_token)
                    finished |= next_token[:, 0].eq(eos_token_id)
                output = torch.cat((output, next_token), dim=1)
                # Publish the sampled ID before the next forward pass, never
                # a decoded approximation of an already completed sequence.
                if on_token is not None:
                    on_token(int(next_token[0, 0]))
                if eos_token_id is not None and bool(finished.all()):
                    break
                if step + 1 < max_new_tokens:
                    if decoder is not None:
                        logits = decoder(output)
                    elif use_cache:
                        # Attention consumes cache tensors in its projection dtype.
                        # Cast only the tensors used for this step; retain compressed
                        # tensors in the cache between decoding steps.
                        compute_cache = cache
                        if cache_dtype is not None:
                            compute_dtype = self.token_embedding.weight.dtype
                            compute_cache = tuple((key.to(dtype=compute_dtype), value.to(dtype=compute_dtype))
                                                   for key, value in cache)
                        history = None
                        if self.word_pointer is not None:
                            start = tokens.size(1) - context.size(1)
                            history = output[:, start:-1]
                        if static_cache:
                            logits, _, cache = self(
                                next_token, past_key_values=cache, use_cache=True,
                                cache_position=cache_position, prior_tokens=history,
                            )
                            cache_position += 1
                        else:
                            logits, _, cache = self(next_token, past_key_values=compute_cache,
                                                    use_cache=True, prior_tokens=history)
                        if cache_dtype is not None:
                            cache = tuple((key.to(dtype=cache_dtype), value.to(dtype=cache_dtype))
                                          for key, value in cache)
                    else:
                        context = output[:, -self.config.block_size:]
                        logits, _ = self(context)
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
    if model.word_pointer is not None:
        if model.word_pointer.vocab.state() != tokenizer.state():
            raise ValueError("Word pointer vocabulary mismatch.")
        if isinstance(model.word_pointer, FieldPointer):
            payload["word_pointer_version"] = FIELD_VERSION
        elif isinstance(model.word_pointer, SpanPointer):
            payload["word_pointer_version"] = SPAN_VERSION
        else:
            payload["word_pointer_version"] = POINTER_VERSION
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


def load_checkpoint(path: Path | BinaryIO, device: torch.device | str) -> tuple[MedhaTransformer, ByteBPETokenizer]:
    """Load only safe checkpoint primitives and tensors; reject unknown versions."""
    state = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state, dict) or state.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(f"Expected checkpoint version {CHECKPOINT_VERSION}.")
    if not isinstance(state.get("config"), dict) or not isinstance(state.get("model"), dict):
        raise ValueError("Checkpoint is missing model configuration or weights.")
    config = ModelConfig(**state["config"])
    model = MedhaTransformer(config).to(device)
    tokenizer = ByteBPETokenizer.from_state(state.get("tokenizer", {}))
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match the model configuration.")
    if "word_pointer_version" in state:
        version = state["word_pointer_version"]
        readouts = {POINTER_VERSION: WordPointer, SPAN_VERSION: SpanPointer, FIELD_VERSION: FieldPointer}
        if type(version) is not int or version not in readouts or tokenizer.version != 3:
            raise ValueError("Unsupported word pointer checkpoint.")
        model.word_pointer = readouts[version](tokenizer).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, tokenizer
