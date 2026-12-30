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
from typing import TypeAlias

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

try:  # Support both package use and the documented local unittest discovery command.
    from .tokenizer import ByteBPETokenizer
    from .word_pointer import VERSION as POINTER_VERSION, WordPointer
    from .span_pointer import VERSION as SPAN_VERSION, SpanPointer
    from .field_pointer import VERSION as FIELD_VERSION, FieldPointer
    from .recovery_pointer import VERSION as RECOVERY_VERSION, RecoveryPointer
    from .inference_pointer import VERSION as INFERENCE_VERSION, InferencePointer
    from .conversation_pointer import VERSION as CONVERSATION_VERSION, ConversationPointer
    from .cpu_decode import CPUDecoder
    from .phase1 import PhasePointer, VERSION as PHASE_VERSION
    from .retained_tail import RetainedTail, VERSION as TAIL_VERSION
except ImportError:  # pragma: no cover - exercised only when run from this folder.
    from tokenizer import ByteBPETokenizer
    from word_pointer import VERSION as POINTER_VERSION, WordPointer
    from span_pointer import VERSION as SPAN_VERSION, SpanPointer
    from field_pointer import VERSION as FIELD_VERSION, FieldPointer
    from recovery_pointer import VERSION as RECOVERY_VERSION, RecoveryPointer
    from inference_pointer import VERSION as INFERENCE_VERSION, InferencePointer
    from conversation_pointer import VERSION as CONVERSATION_VERSION, ConversationPointer
    from cpu_decode import CPUDecoder
    from phase1 import PhasePointer, VERSION as PHASE_VERSION
    from retained_tail import RetainedTail, VERSION as TAIL_VERSION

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
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        batch, query_len, _ = x.shape
        q = self.q_proj(x).view(batch, query_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, query_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, query_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        past_len = cache_position if cache_position is not None else (
            0 if past_key_value is None else past_key_value[0].shape[-2]
        )
        positions = torch.arange(past_len, past_len + query_len, device=x.device)
        q, k = _apply_rope(q, k, positions, self.rotary_base)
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
        hidden = int((8 * config.n_embed / 3 + 63) // 64 * 64)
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
        self.retained: RetainedTail | None = None
        self.word_pointer: WordPointer | None = None
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embed)
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(config.n_layers))
        self.norm = RMSNorm(config.n_embed, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    @property
    def cache_layers(self) -> int:
        return len(self.blocks) + (len(self.retained.blocks) if self.retained is not None else 0)

    def cache_blocks(self):
        yield from self.blocks
        if self.retained is not None:
            yield from self.retained.blocks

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
        prior_tokens: Tensor | None = None,
        prompt_length: int | None = None,
    ) -> tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, KVCache]:
        """With supervised_only, return [scored positions, vocab] logits in row order."""
        if supervised_only:
            if use_cache or past_key_values is not None or cache_position is not None:
                raise ValueError("Supervised projection cannot be used with cached generation.")
            if targets is None or targets.shape != tokens.shape:
                raise ValueError("Supervised projection needs targets matching the input shape.")
        if tokens.ndim != 2 or tokens.shape[1] == 0:
            raise ValueError("tokens must have shape [batch, non-empty sequence].")
        if past_key_values is not None and len(past_key_values) != self.cache_layers:
            raise ValueError("past_key_values must contain one key/value pair per layer.")
        past_len = cache_position if cache_position is not None else (
            0 if past_key_values is None else past_key_values[0][0].shape[-2]
        )
        if past_len + tokens.shape[1] > self.config.block_size:
            raise ValueError(f"Context exceeds the configured {self.config.block_size}-token window.")

        hidden = self.token_embedding(tokens)
        presents: list[tuple[Tensor, Tensor]] = []
        # Both tails start from the same prefix and need independent KV slots.
        for index, block in enumerate(self.cache_blocks()):
            if self.retained is not None:
                if index == len(self.blocks) - len(self.retained.blocks):
                    shared = hidden
                elif index == len(self.blocks):
                    primary, hidden = hidden, shared
            past = None if past_key_values is None else past_key_values[index]
            if self.training and self.gradient_checkpointing and past is None and not use_cache:
                hidden, present = checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden, present = block(hidden, past, use_cache, cache_position)
            if present is not None:
                presents.append(present)
        if self.retained is not None:
            request = tokens
            if past_len:
                if prior_tokens is None or prior_tokens.shape != (tokens.size(0), past_len):
                    raise ValueError("Cached routing requires matching prior_tokens.")
                request = torch.cat((prior_tokens, tokens), dim=1)
            if prompt_length is None:
                choice = self.retained.route(request, past_len)
            else:
                # Generated role IDs must never change the routing decision.
                if not 0 < prompt_length <= request.size(1):
                    raise ValueError("Invalid routing prompt length.")
                mask = self.retained.route(request[:, :prompt_length])
                generated = mask[:, -1:].expand(-1, request.size(1) - prompt_length, -1)
                choice = torch.cat((mask, generated), 1)[:, past_len:]
            hidden = torch.where(choice, primary, hidden)
        if supervised_only:
            # Prompt tokens still condition every transformer block. Only skip
            # the final independent vocabulary projection at ignored positions.
            assert targets is not None
            scored = targets.ne(-100)
            targets = targets[scored]
            if not targets.numel():
                raise ValueError("A supervised batch needs at least one target.")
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
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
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
    ) -> Tensor:
        if tokens.ndim != 2 or tokens.shape[1] == 0:
            raise ValueError("tokens must have shape [batch, non-empty sequence].")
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
            prompt_length = context.size(1)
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
                if len(prefix_key_values) != self.cache_layers or any(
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
                        if self.word_pointer is not None or self.retained is not None:
                            start = tokens.size(1) - context.size(1)
                            history = output[:, start:-1]
                        if static_cache:
                            logits, _, cache = self(
                                next_token, past_key_values=cache, use_cache=True,
                                cache_position=cache_position, prior_tokens=history,
                                prompt_length=prompt_length,
                            )
                            cache_position += 1
                        else:
                            logits, _, cache = self(next_token, past_key_values=compute_cache,
                                                    use_cache=True, prior_tokens=history,
                                                    prompt_length=prompt_length)
                        if cache_dtype is not None:
                            cache = tuple((key.to(dtype=cache_dtype), value.to(dtype=cache_dtype))
                                          for key, value in cache)
                    else:
                        context = output[:, -self.config.block_size:]
                        logits, _ = self(context, prompt_length=prompt_length)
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
    if model.retained is not None:
        if model.retained.vocab.state() != tokenizer.state():
            raise ValueError("Retained tokenizer mismatch.")
        payload["retained_tail_version"] = TAIL_VERSION
    if model.word_pointer is not None:
        if model.word_pointer.vocab.state() != tokenizer.state():
            raise ValueError("Word pointer vocabulary mismatch.")
        if isinstance(model.word_pointer, PhasePointer):
            payload["word_pointer_version"] = PHASE_VERSION
        elif isinstance(model.word_pointer, ConversationPointer):
            payload["word_pointer_version"] = CONVERSATION_VERSION
        elif isinstance(model.word_pointer, InferencePointer):
            payload["word_pointer_version"] = INFERENCE_VERSION
        elif isinstance(model.word_pointer, RecoveryPointer):
            payload["word_pointer_version"] = RECOVERY_VERSION
        elif isinstance(model.word_pointer, FieldPointer):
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


def load_checkpoint(path: Path, device: torch.device | str) -> tuple[MedhaTransformer, ByteBPETokenizer]:
    """Load only safe checkpoint primitives and tensors; reject unknown versions."""
    state = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(state, dict) or state.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(f"Expected checkpoint version {CHECKPOINT_VERSION}.")
    if not isinstance(state.get("config"), dict) or not isinstance(state.get("model"), dict):
        raise ValueError("Checkpoint is missing model configuration or weights.")
    config = ModelConfig(**state["config"])
    model = MedhaTransformer(config).to(device)
    tokenizer = ByteBPETokenizer.from_state(state.get("tokenizer", {}))
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match the model configuration.")
    if "retained_tail_version" in state:
        version = state["retained_tail_version"]
        if type(version) is not int or version != TAIL_VERSION:
            raise ValueError("Unsupported retained tail checkpoint.")
        model.retained = RetainedTail(model.blocks, tokenizer).to(device)
    if "word_pointer_version" in state:
        version = state["word_pointer_version"]
        readouts = {
            POINTER_VERSION: WordPointer,
            SPAN_VERSION: SpanPointer,
            FIELD_VERSION: FieldPointer,
            RECOVERY_VERSION: RecoveryPointer,
            INFERENCE_VERSION: InferencePointer,
            CONVERSATION_VERSION: ConversationPointer,
            PHASE_VERSION: lambda vocab: PhasePointer(vocab, model.blocks),
        }
        if type(version) is not int or version not in readouts or tokenizer.version != 3:
            raise ValueError("Unsupported word pointer checkpoint.")
        model.word_pointer = readouts[version](tokenizer).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, tokenizer
